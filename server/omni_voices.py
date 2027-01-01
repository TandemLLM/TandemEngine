"""Model-agnostic TVOC v1 Voice Registry for `/v1/voices`, `/v1/audio/speech`, and `/v1/realtime`.

Binary format matches `TVOC` v1 (`TEngine/serve/voices.tdm`):
  - Header `[0..944)`:
    - `[0..4)`   magic `"TVOC"` (`0x434F5654`)
    - `[4..8)`   version `1` (u32 LE)
    - `[8..12)`  flags (`0` builtin, `1` custom) (u32 LE)
    - `[12..76)` id (NUL-terminated ASCII, `[A-Za-z0-9_-]{1,63}`)
    - `[76..140)` name (NUL-terminated UTF-8)
    - `[140..156)` language (NUL-terminated ASCII)
    - `[156..160)` spk_dim (`192`, u32 LE)
    - `[160..164)` n_ptoks (`<= 200`, u32 LE)
    - `[164..168)` n_pmel (`== n_ptoks * 2`, u32 LE)
    - `[168..172)` mel_dim (`80`, u32 LE)
    - `[172..176)` ref_audio_samples (`<= 128000`, u32 LE)
    - `[176..944)` spk_emb (`192` float32 LE = 768 bytes)
  - Body `[944..)`:
    - `n_ptoks` uint32 LE speech prompt tokens (`0..6560`)
    - `n_pmel * 80` float32 LE prompt mel (time-major `[n_pmel, 80]`)
    - `ref_audio_samples` int16 LE 16 kHz mono reference PCM
"""

from __future__ import annotations

import base64
import binascii
import io
import math
import os
import re
import struct
import threading
import wave
from dataclasses import dataclass

import numpy as np

TVOC_MAGIC = b"TVOC"
TVOC_VERSION = 1
TVOC_HEADER_BYTES = 944
VOICE_LIMIT = 64
SPK_DIM = 192
MEL_DIM = 80
MAX_PTOKS = 200
MAX_REF_SAMPLES = 128000  # 8 seconds @ 16 kHz

VOICE_ALIASES = ("alloy", "nova", "echo", "shimmer", "onyx", "fable", "coral", "sage")
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,63}$")


def default_speaker_embedding(index: int) -> np.ndarray:
    """Deterministic unit-norm 192-D speaker vector matching `hgm_default_speaker`."""
    prng = int(index) & 0xFFFFFFFFFFFFFFFF
    out = np.empty(SPK_DIM, dtype=np.float32)
    for i in range(SPK_DIM):
        prng = (prng * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        out[i] = 0.072168784 if ((prng >> 63) == 0) else -0.072168784
    return out


def _decode_ref_wav_pcm16_16k(b64_str: str) -> bytes:
    """Decode base64 RIFF/WAVE into mono 16 kHz PCM16 bytes (capped at 8 s = 128,000 samples)."""
    if not isinstance(b64_str, str) or not b64_str or len(b64_str) > 8_388_608:
        raise ValueError("invalid reference_audio length")
    s = b64_str.strip()
    if s.startswith("data:"):
        _, sep, s = s.partition(",")
        if not sep:
            raise ValueError("malformed reference_audio data URI")
    try:
        raw = base64.b64decode(s, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"invalid base64 reference_audio: {exc}") from exc
    if len(raw) < 44 or raw[:4] != b"RIFF":
        raise ValueError("reference_audio must be a valid RIFF/WAVE file")
    with wave.open(io.BytesIO(raw), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        if ch not in (1, 2) or sw != 2 or not (4000 <= sr <= 192000) or n_frames <= 0:
            raise ValueError("unsupported reference_audio WAV format")
        used = min(n_frames, sr * 8)
        pcm_raw = wf.readframes(used)
    arr = np.frombuffer(pcm_raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch == 2:
        arr = arr.reshape(-1, 2).mean(axis=1)
    if sr != 16000:
        n_out = max(1, (arr.size * 16000) // sr)
        pos = np.linspace(0.0, max(0, arr.size - 1), n_out, dtype=np.float64)
        i0 = np.floor(pos).astype(np.int64)
        i1 = np.minimum(i0 + 1, arr.size - 1)
        frac = (pos - i0).astype(np.float32)
        arr = arr[i0] * (1.0 - frac) + arr[i1] * frac
    arr = arr[:MAX_REF_SAMPLES]
    if arr.size == 0:
        raise ValueError("empty reference_audio")
    q = np.clip(np.rint(arr * 32768.0), -32768, 32767).astype("<i2")
    return q.tobytes()


def _autocorr_signature(pcm16_bytes: bytes) -> np.ndarray:
    """Deterministic unit-norm 192-lag autocorrelation speaker signature for ad-hoc references."""
    x = np.frombuffer(pcm16_bytes, dtype="<i2").astype(np.float64)
    n = x.size
    if n == 0:
        raise ValueError("empty audio for signature")
    sig = np.zeros(SPK_DIM, dtype=np.float64)
    for lag in range(min(SPK_DIM, n)):
        sig[lag] = float(np.dot(x[lag:], x[:n - lag]))
    norm = float(np.linalg.norm(sig))
    if norm <= 1e-12:
        raise ValueError("silent reference audio")
    return (sig / norm).astype(np.float32)


@dataclass
class VoiceSnapshot:
    id: str
    name: str
    language: str
    builtin: bool
    spk_emb: np.ndarray                     # [192] float32
    prompt_tokens: list[int]                # 0..200 ints in 0..6560
    prompt_mel_tc: np.ndarray | None        # [n_ptoks*2, 80] float32 or None
    ref_audio_pcm16: bytes | None           # 16 kHz mono PCM16 bytes or None

    @property
    def ref_audio_samples(self) -> int:
        return (len(self.ref_audio_pcm16) // 2) if self.ref_audio_pcm16 else 0

    def to_tvoc_bytes(self) -> bytes:
        nt = len(self.prompt_tokens)
        nm = nt * 2
        ns = self.ref_audio_samples
        buf = bytearray(TVOC_HEADER_BYTES)
        buf[0:4] = TVOC_MAGIC
        struct.pack_into("<II", buf, 4, TVOC_VERSION, 0 if self.builtin else 1)
        id_b = self.id.encode("ascii")[:63]
        name_b = self.name.encode("utf-8")[:63]
        lang_b = (self.language or "und").encode("ascii", errors="ignore")[:15]
        buf[12:12 + len(id_b)] = id_b
        buf[76:76 + len(name_b)] = name_b
        buf[140:140 + len(lang_b)] = lang_b
        struct.pack_into("<IIIII", buf, 156, SPK_DIM, nt, nm, MEL_DIM, ns)
        buf[176:944] = np.asarray(self.spk_emb, dtype="<f4").tobytes()
        parts = [bytes(buf)]
        if nt > 0:
            parts.append(np.asarray(self.prompt_tokens, dtype="<u4").tobytes())
            parts.append(np.asarray(self.prompt_mel_tc, dtype="<f4").reshape(nm, MEL_DIM).tobytes())
        if ns > 0 and self.ref_audio_pcm16 is not None:
            parts.append(self.ref_audio_pcm16)
        return b"".join(parts)

    @classmethod
    def from_tvoc_bytes(cls, data: bytes, *, force_builtin: bool = False) -> "VoiceSnapshot":
        if len(data) < TVOC_HEADER_BYTES or data[:4] != TVOC_MAGIC:
            raise ValueError("invalid TVOC magic")
        ver, flags = struct.unpack_from("<II", data, 4)
        if ver != TVOC_VERSION or flags > 1:
            raise ValueError("unsupported TVOC version or flags")
        vid = data[12:76].split(b"\x00", 1)[0].decode("ascii", errors="strict")
        vname = data[76:140].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        vlang = data[140:156].split(b"\x00", 1)[0].decode("ascii", errors="ignore") or "und"
        if not _ID_RE.match(vid) or not vname:
            raise ValueError("invalid TVOC voice id or name")
        sdim, nt, nm, mdim, ns = struct.unpack_from("<IIIII", data, 156)
        if sdim != SPK_DIM or mdim != MEL_DIM or nt > MAX_PTOKS or nm != nt * 2 or ns > MAX_REF_SAMPLES:
            raise ValueError("invalid TVOC dimensions")
        expected = TVOC_HEADER_BYTES + nt * 4 + nm * MEL_DIM * 4 + ns * 2
        if len(data) != expected:
            raise ValueError(f"TVOC size mismatch: {len(data)} != {expected}")
        spk = np.frombuffer(data, dtype="<f4", count=SPK_DIM, offset=176).copy()
        ss = float(np.dot(spk.astype(np.float64), spk.astype(np.float64)))
        if not (1e-20 < ss < 1e20) or not math.isfinite(ss):
            raise ValueError("invalid TVOC speaker embedding norm")
        off = TVOC_HEADER_BYTES
        ptoks: list[int] = []
        pmel = None
        if nt > 0:
            arr_t = np.frombuffer(data, dtype="<u4", count=nt, offset=off)
            if int(arr_t.max()) >= 6561:
                raise ValueError("TVOC prompt token out of range")
            ptoks = [int(x) for x in arr_t.tolist()]
            off += nt * 4
            pmel = np.frombuffer(data, dtype="<f4", count=nm * MEL_DIM, offset=off).reshape(nm, MEL_DIM).copy()
            if not np.all(np.isfinite(pmel)) or float(np.abs(pmel).max()) > 100.0:
                raise ValueError("TVOC prompt mel out of range")
            off += nm * MEL_DIM * 4
        ref_pcm = bytes(data[off:off + ns * 2]) if ns > 0 else None
        return cls(
            id=vid, name=vname, language=vlang,
            builtin=(True if force_builtin else (flags == 0)),
            spk_emb=spk, prompt_tokens=ptoks, prompt_mel_tc=pmel, ref_audio_pcm16=ref_pcm,
        )


class VoiceRegistry:
    """Thread-safe voice preset manager supporting TVOC v1 files, OpenAI aliases, and custom cloning."""

    def __init__(self, builtin_dir: str | None, *, custom_dir: str | None = None,
                 preferred: str | None = None):
        self._lock = threading.Lock()
        self.builtin_dir = builtin_dir
        self.custom_dir = custom_dir or builtin_dir
        self._voices: dict[str, VoiceSnapshot] = {}

        if builtin_dir and os.path.isdir(builtin_dir):
            self._scan(builtin_dir, force_builtin=(custom_dir is not None and os.path.realpath(custom_dir) != os.path.realpath(builtin_dir)))
        if custom_dir and os.path.isdir(custom_dir) and (
            not builtin_dir or os.path.realpath(custom_dir) != os.path.realpath(builtin_dir)
        ):
            self._scan(custom_dir, force_builtin=False)

        if not any(v.builtin for v in self._voices.values()):
            for i in range(5):
                vid = "default" if i == 0 else VOICE_ALIASES[i - 1]
                if vid in self._voices or len(self._voices) >= VOICE_LIMIT:
                    continue
                self._voices[vid] = VoiceSnapshot(
                    id=vid, name=vid, language="und", builtin=True,
                    spk_emb=default_speaker_embedding(i + 1),
                    prompt_tokens=[], prompt_mel_tc=None, ref_audio_pcm16=None,
                )

        if preferred and preferred != "default" and preferred in self._voices:
            self.default_id = preferred
        elif "en_default" in self._voices:
            self.default_id = "en_default"
        elif "default" in self._voices:
            self.default_id = "default"
        else:
            builtins = sorted(v.id for v in self._voices.values() if v.builtin)
            self.default_id = builtins[0] if builtins else sorted(self._voices)[0]

    def _scan(self, directory: str, *, force_builtin: bool) -> None:
        for fn in sorted(os.listdir(directory)):
            if not fn.endswith(".tvoice") or len(self._voices) >= VOICE_LIMIT:
                continue
            fp = os.path.join(directory, fn)
            try:
                with open(fp, "rb") as fh:
                    raw = fh.read()
                snap = VoiceSnapshot.from_tvoc_bytes(raw, force_builtin=force_builtin)
            except Exception:
                continue
            if snap.id not in self._voices:
                self._voices[snap.id] = snap

    def list_ids(self) -> list[str]:
        with self._lock:
            return sorted(self._voices.keys())

    def list_records(self) -> dict:
        with self._lock:
            out = []
            for vid in sorted(self._voices.keys()):
                v = self._voices[vid]
                has_prompt = len(v.prompt_tokens) > 0
                out.append({
                    "id": v.id,
                    "name": v.name,
                    "language": v.language,
                    "builtin": v.builtin,
                    "default": (v.id == self.default_id),
                    "has_spk_emb": True,
                    "has_prompt_mel": has_prompt,
                    "has_prompt_tokens": has_prompt,
                    "has_ref_audio": v.ref_audio_samples > 0,
                    "ref_duration_s": round(v.ref_audio_samples / 16000.0, 3),
                })
            return {
                "object": "list",
                "default_voice": self.default_id,
                "voices": out,
            }

    def snapshot(self, voice_id: str | None) -> VoiceSnapshot | None:
        with self._lock:
            if not voice_id or voice_id == "default":
                return self._voices.get(self.default_id)
            if voice_id in self._voices:
                return self._voices[voice_id]
            if voice_id in VOICE_ALIASES:
                idx = VOICE_ALIASES.index(voice_id)
                builtins = sorted(v.id for v in self._voices.values() if v.builtin)
                if builtins:
                    return self._voices[builtins[idx % len(builtins)]]
                return self._voices.get(self.default_id)
            return None

    def resolve_request(self, body: dict) -> VoiceSnapshot:
        """Resolve a speech request's `voice` + optional per-request `reference_audio` / `speaker_embedding`."""
        vid = body.get("voice")
        if vid is not None and not isinstance(vid, str):
            raise ValueError("voice must be a string")
        base = self.snapshot(vid)
        if base is None:
            raise ValueError(f"unknown voice: {vid!r}")
        ref_b64 = body.get("reference_audio")
        spk_list = body.get("speaker_embedding")
        if ref_b64 is None and spk_list is None:
            return base
        spk = base.spk_emb.copy()
        ptoks = list(base.prompt_tokens)
        pmel = None if base.prompt_mel_tc is None else base.prompt_mel_tc.copy()
        ref_pcm = base.ref_audio_pcm16
        if ref_b64 is not None:
            ref_pcm = _decode_ref_wav_pcm16_16k(ref_b64)
            ptoks = []
            pmel = None
            if spk_list is None:
                spk = _autocorr_signature(ref_pcm)
        if spk_list is not None:
            if not isinstance(spk_list, list) or len(spk_list) != SPK_DIM:
                raise ValueError(f"speaker_embedding must be a list of {SPK_DIM} floats")
            spk = np.asarray(spk_list, dtype=np.float32)
            if not np.all(np.isfinite(spk)) or float(np.linalg.norm(spk)) <= 1e-10:
                raise ValueError("invalid speaker_embedding values")
        return VoiceSnapshot(
            id=base.id, name=base.name, language=base.language, builtin=base.builtin,
            spk_emb=spk, prompt_tokens=ptoks, prompt_mel_tc=pmel, ref_audio_pcm16=ref_pcm,
        )

    def register(self, body: dict) -> tuple[int, dict]:
        """Register or replace a custom voice (`POST /v1/voices`). Returns `(http_status, json_body)`."""
        if not isinstance(body, dict):
            return 400, {"error": "invalid voice data"}
        vid = body.get("id")
        vname = body.get("name") or vid
        vlang = body.get("language") or "und"
        ref_b64 = body.get("reference_audio")
        if (not isinstance(vid, str) or not _ID_RE.match(vid) or vid == "default"
                or not isinstance(vname, str) or not vname or not isinstance(vlang, str)
                or not ref_b64):
            return 400, {"error": "invalid voice data"}
        try:
            ref_pcm = _decode_ref_wav_pcm16_16k(ref_b64)
            spk_list = body.get("speaker_embedding")
            if spk_list is not None:
                if not isinstance(spk_list, list) or len(spk_list) != SPK_DIM:
                    return 400, {"error": "invalid speaker_embedding"}
                spk = np.asarray(spk_list, dtype=np.float32)
            else:
                spk = _autocorr_signature(ref_pcm)
            ptoks_raw = body.get("prompt_tokens") or []
            pmel_raw = body.get("prompt_mel")
            ptoks: list[int] = []
            pmel = None
            if ptoks_raw:
                if not isinstance(ptoks_raw, list) or len(ptoks_raw) > MAX_PTOKS:
                    return 400, {"error": "invalid prompt_tokens"}
                ptoks = [int(x) for x in ptoks_raw]
                if any(x < 0 or x >= 6561 for x in ptoks):
                    return 400, {"error": "prompt_tokens out of range"}
                if pmel_raw is None:
                    return 400, {"error": "prompt_mel required with prompt_tokens"}
                pmel = np.asarray(pmel_raw, dtype=np.float32).reshape(len(ptoks) * 2, MEL_DIM)
            elif pmel_raw is not None:
                return 400, {"error": "prompt_tokens required with prompt_mel"}
            snap = VoiceSnapshot(
                id=vid, name=vname, language=vlang, builtin=False,
                spk_emb=spk, prompt_tokens=ptoks, prompt_mel_tc=pmel, ref_audio_pcm16=ref_pcm,
            )
            raw_bytes = snap.to_tvoc_bytes()
            VoiceSnapshot.from_tvoc_bytes(raw_bytes)
        except Exception:
            return 400, {"error": "invalid voice data"}

        with self._lock:
            old = self._voices.get(vid)
            if old is not None and old.builtin:
                return 409, {"error": "protected voice or file"}
            if old is None and len(self._voices) >= VOICE_LIMIT:
                return 503, {"error": "voice storage unavailable"}
            persisted = False
            if self.custom_dir:
                try:
                    os.makedirs(self.custom_dir, exist_ok=True)
                    dst = os.path.join(self.custom_dir, f"{vid}.tvoice")
                    tmp = dst + f".tmp.{os.getpid()}"
                    with open(tmp, "wb") as fh:
                        fh.write(raw_bytes)
                    os.replace(tmp, dst)
                    persisted = True
                except OSError:
                    persisted = False
            self._voices[vid] = snap
            return 200, {"id": vid, "persisted": persisted}

    def delete(self, voice_id: str) -> tuple[int, dict]:
        """Delete a custom voice (`DELETE /v1/voices/{id}`). Returns `(http_status, json_body)`."""
        if not isinstance(voice_id, str) or not _ID_RE.match(voice_id):
            return 400, {"error": "invalid voice id"}
        with self._lock:
            old = self._voices.get(voice_id)
            if old is None:
                return 404, {"error": "unknown voice"}
            if old.builtin:
                return 409, {"error": "protected voice or file"}
            if self.custom_dir:
                dst = os.path.join(self.custom_dir, f"{voice_id}.tvoice")
                if os.path.exists(dst):
                    try:
                        os.unlink(dst)
                    except OSError:
                        return 503, {"error": "voice storage unavailable"}
            del self._voices[voice_id]
            if self.default_id == voice_id:
                builtins = sorted(v.id for v in self._voices.values() if v.builtin)
                self.default_id = builtins[0] if builtins else (sorted(self._voices)[0] if self._voices else "default")
            return 200, {"deleted": True}
