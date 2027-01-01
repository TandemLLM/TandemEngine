"""Generic audio input extraction and audio output response helpers for Omni chat requests.

Runs on the HTTP handler thread before queuing for the engine: bad audio is a 400 naming the
field, never a queue slot. Model-agnostic: delegates clip construction to the active
`audio_encoder.make_clip(...)` when loaded.
"""

from __future__ import annotations

import base64
import binascii
import time
import uuid

MAX_AUDIO_BYTES = 20 << 20  # 20 MiB per clip
MAX_AUDIOS_PER_REQ = 8


class AudioRefusal(ValueError):
    """A 400 naming the offending audio field (same shape as `compat.Refusal`)."""

    def __init__(self, param: str, message: str):
        super().__init__(message)
        self.param = param

    def body(self) -> dict:
        return {
            "error": {
                "message": str(self),
                "type": "invalid_request_error",
                "param": self.param,
            }
        }


def _decode_b64_payload(raw_str: str, param: str) -> tuple[bytes, str]:
    """Decode a base64 string or `data:audio/<fmt>;base64,...` URI into `(bytes, fmt)`."""
    if not isinstance(raw_str, str) or not raw_str.strip():
        raise AudioRefusal(param, "audio data must be a non-empty base64 string or data URI")
    s = raw_str.strip()
    fmt = "wav"
    if s.startswith("data:"):
        head, sep, b64 = s.partition(",")
        if not sep or ";base64" not in head.lower():
            raise AudioRefusal(param, "audio data URI must use base64 encoding")
        mime = head[5:].split(";", 1)[0].strip().lower()
        if mime.startswith("audio/"):
            sub = mime[6:]
            if sub in ("wav", "x-wav", "wave"):
                fmt = "wav"
            elif sub in ("pcm", "l16", "raw"):
                fmt = "pcm"
            else:
                fmt = sub
        s = b64
    if len(s) > (MAX_AUDIO_BYTES * 4 // 3 + 16):
        raise AudioRefusal(param, f"audio payload exceeds {MAX_AUDIO_BYTES} bytes")
    try:
        data = base64.b64decode(s, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise AudioRefusal(param, f"invalid base64 audio payload: {exc}") from exc
    if not data:
        raise AudioRefusal(param, "decoded audio payload is empty")
    if len(data) > MAX_AUDIO_BYTES:
        raise AudioRefusal(param, f"audio payload exceeds {MAX_AUDIO_BYTES} bytes")
    return data, fmt


def _audio_parts(messages) -> list[tuple[str, bytes, str]]:
    """Extract `[(param, raw_bytes, fmt)]` for every audio content part in message order."""
    out: list[tuple[str, bytes, str]] = []
    if not isinstance(messages, list):
        return out
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for j, part in enumerate(content):
            if not isinstance(part, dict):
                continue
            kind = part.get("type")
            param = f"messages[{i}].content[{j}]"
            if kind == "input_audio" or "input_audio" in part:
                ia = part.get("input_audio")
                if not isinstance(ia, dict):
                    raise AudioRefusal(param + ".input_audio", "input_audio must be an object with data")
                data, detected = _decode_b64_payload(ia.get("data"), param + ".input_audio.data")
                fmt = str(ia.get("format") or detected or "wav").lower()
                out.append((param, data, fmt))
            elif kind == "audio_url" or "audio_url" in part:
                au = part.get("audio_url")
                url = au.get("url") if isinstance(au, dict) else au
                if not isinstance(url, str) or not url.startswith("data:"):
                    raise AudioRefusal(param + ".audio_url", "audio_url must be a base64 data URI")
                data, fmt = _decode_b64_payload(url, param + ".audio_url")
                out.append((param, data, fmt))
            elif kind == "audio" or "audio" in part:
                raw = part.get("audio")
                if isinstance(raw, dict):
                    data, detected = _decode_b64_payload(raw.get("data") or raw.get("url"), param + ".audio")
                    fmt = str(raw.get("format") or detected or "wav").lower()
                else:
                    data, fmt = _decode_b64_payload(raw, param + ".audio")
                out.append((param, data, fmt))
    return out


def collect(body: dict, audio_encoder) -> list:
    """Validate and decode all audio parts in `body['messages']`, or raise `AudioRefusal`."""
    parts = _audio_parts(body.get("messages"))
    if not parts:
        return []
    if audio_encoder is None:
        raise AudioRefusal(parts[0][0], "audio input is not supported by the loaded model")
    if len(parts) > MAX_AUDIOS_PER_REQ:
        raise AudioRefusal(parts[MAX_AUDIOS_PER_REQ][0], f"at most {MAX_AUDIOS_PER_REQ} audio clips per request")
    clips = []
    for param, raw_bytes, fmt in parts:
        if fmt not in ("wav", "wave", "x-wav", "pcm", "pcm16", "raw"):
            raise AudioRefusal(param, f"unsupported audio format {fmt!r} (expected 'wav' or 'pcm')")
        try:
            clip = audio_encoder.make_clip(raw_bytes, fmt=fmt, source="data")
        except Exception as exc:
            raise AudioRefusal(param, f"failed to decode audio: {exc}") from exc
        clips.append(clip)
    return clips


def build_chat_audio(wav_bytes: bytes, transcript: str, *, ttl_s: int = 3600) -> dict:
    """Format an OpenAI-compatible `message.audio` object from synthesized WAV bytes."""
    return {
        "id": f"audio_{uuid.uuid4().hex[:24]}",
        "data": base64.b64encode(wav_bytes).decode("ascii"),
        "transcript": transcript,
        "expires_at": int(time.time()) + int(ttl_s),
    }
