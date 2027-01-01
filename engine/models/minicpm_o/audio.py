"""MiniCPM-o 5.5 Whisper-Medium Audio Input Encoder, Slaney Log-Mel Extractor, and Streaming Unit Encoder.

Pure PyTorch (zero `trust_remote_code`) implementation matching `openbmb/MiniCPM-o-5_5` and
`TEngine/models/whisper_audio_enc.tdm`:
  - 16 kHz mono PCM16 WAV / raw PCM decoder + linear resampler
  - 80-bin Slaney log-mel spectrogram (`n_fft=400`, `hop=160`, periodic Hann window, clamped `max-8`, `(x+4)/4`)
  - 24-layer Whisper-Medium encoder (`d_model=1024`, `16` heads, `ffn=4096`, `Pre-LN eps=1e-5`, exact erf `gelu`,
    bias-free `k_proj`)
  - `audio_projection_layer` (`Linear(1024->2048) -> ReLU -> Linear(2048->2048)`) + `AvgPool1d(5, stride=5)`
  - Streaming 1-second chunk encoder (`WhisperAudioStream`) for `/v1/realtime` full-duplex units
"""

from __future__ import annotations

import hashlib
import io
import math
import threading
import wave
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from engine.models.minicpm_o.config import MiniCPMOAudioConfig

SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
MAX_CHUNK_SAMPLES = 480000  # 30 seconds @ 16 kHz


def _slaney_mel_filterbank(n_fft: int = N_FFT, n_mels: int = 80,
                           sr: int = SAMPLE_RATE) -> np.ndarray:
    """Whisper-exact Slaney mel filterbank `[n_mels, n_fft // 2 + 1]` float32."""
    n_freqs = n_fft // 2 + 1
    all_freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)

    def hz_to_mel(f: float) -> float:
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        if f >= min_log_hz:
            return min_log_mel + math.log(f / min_log_hz) / logstep
        return f / f_sp

    def mel_to_hz(m: np.ndarray) -> np.ndarray:
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        out = m * f_sp
        mask = m >= min_log_mel
        out[mask] = min_log_hz * np.exp(logstep * (m[mask] - min_log_mel))
        return out

    m_min = hz_to_mel(0.0)
    m_max = hz_to_mel(sr / 2.0)
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    f_pts = mel_to_hz(m_pts)
    f_diff = np.diff(f_pts)
    slopes = f_pts[None, :] - all_freqs[:, None]  # [n_freqs, n_mels + 2]
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    fb = np.maximum(0.0, np.minimum(down, up))
    enorm = 2.0 / (f_pts[2:n_mels + 2] - f_pts[:n_mels])
    fb *= enorm[None, :]
    return fb.T.astype(np.float32)


def resample_linear_1d(pcm: np.ndarray, sr_in: int, sr_out: int = SAMPLE_RATE) -> np.ndarray:
    if sr_in == sr_out or pcm.size == 0:
        return pcm.astype(np.float32, copy=False)
    n_out = max(1, int(round(pcm.size * (sr_out / float(sr_in)))))
    if n_out == 1:
        return pcm[:1].astype(np.float32)
    pos = np.linspace(0.0, pcm.size - 1, n_out, dtype=np.float64)
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, pcm.size - 1)
    frac = (pos - i0).astype(np.float32)
    return (pcm[i0] * (1.0 - frac) + pcm[i1] * frac).astype(np.float32)


def decode_wav_pcm16_16k(raw_bytes: bytes) -> np.ndarray:
    """Decode RIFF/WAVE PCM16/PCM24/PCM32 bytes into mono float32 [-1, 1] at 16 kHz."""
    with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if sw == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported WAV sample width: {sw} bytes")
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    return resample_linear_1d(data, sr, SAMPLE_RATE)


def whisper_log_mel(pcm: np.ndarray, mel_fb: torch.Tensor, *,
                    n_fft: int = N_FFT, hop: int = HOP_LENGTH,
                    pad_to_30s: bool = False) -> torch.Tensor:
    """Compute Whisper 80-bin log-mel spectrogram `[80, T_mel]` float32."""
    wav = torch.from_numpy(np.ascontiguousarray(pcm, dtype=np.float32))
    if pad_to_30s and wav.numel() < MAX_CHUNK_SAMPLES:
        wav = F.pad(wav, (0, MAX_CHUNK_SAMPLES - wav.numel()))
    win = torch.hann_window(n_fft, periodic=True, dtype=torch.float32)
    stft = torch.stft(wav, n_fft, hop_length=hop, window=win, center=True,
                      pad_mode="reflect", return_complex=True)
    magnitudes = stft[..., :-1].abs().pow(2)  # [n_freqs, T]
    mel = mel_fb.to(magnitudes.device) @ magnitudes
    log_spec = torch.clamp(mel, min=1e-10).log10()
    log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec


def audio_tokens_for_samples(n_samples: int, pool_step: int = 5) -> int:
    """Exact output token count produced by MiniCPM-o Whisper + AvgPool1d(pool_step) for `n_samples` @ 16kHz."""
    if n_samples <= 0:
        return 0
    total = 0
    rem = n_samples
    while rem > 0:
        chunk = min(rem, MAX_CHUNK_SAMPLES)
        t_mel = (chunk + HOP_LENGTH - 1) // HOP_LENGTH
        t_after_conv2 = (t_mel + 1) // 2
        total += max(1, t_after_conv2 // pool_step) if t_after_conv2 >= pool_step else 0
        rem -= chunk
    return total


@dataclass
class AudioClip:
    """One decoded 16 kHz mono audio clip ready for `MiniCPMOAudioEncoder`."""
    pcm_16k: np.ndarray
    tokens: int
    digest: bytes
    source: str = ""


def make_audio_clip(raw_bytes: bytes, *, pool_step: int = 5,
                    fmt: str = "wav", source: str = "data") -> AudioClip:
    if fmt.lower() in ("pcm", "pcm16", "raw"):
        if len(raw_bytes) % 2 != 0:
            raise ValueError("raw PCM16 audio must have even byte length")
        pcm = np.frombuffer(raw_bytes, dtype="<i2").astype(np.float32) / 32768.0
    else:
        pcm = decode_wav_pcm16_16k(raw_bytes)
    n_tok = audio_tokens_for_samples(int(pcm.size), pool_step=pool_step)
    if n_tok <= 0:
        raise ValueError("audio clip is too short to produce audio tokens")
    h = hashlib.blake2b(digest_size=16)
    h.update(b"audio16k:")
    h.update(pcm.tobytes())
    return AudioClip(pcm_16k=pcm, tokens=n_tok, digest=h.digest(), source=source)


class WhisperAudioStream:
    """Stateful streaming KV cache for 1-second (16,000-sample) `/v1/realtime` audio units."""

    def __init__(self, cfg: MiniCPMOAudioConfig, device: str, dtype: torch.dtype):
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.k_cache = torch.zeros(
            cfg.encoder_layers, cfg.encoder_attention_heads, cfg.max_source_positions,
            cfg.d_model // cfg.encoder_attention_heads, dtype=dtype, device=device,
        )
        self.v_cache = torch.zeros_like(self.k_cache)
        self.past = 0
        self.warm = False
        self.tail = np.zeros(1200, dtype=np.float32)

    def reset(self) -> None:
        self.past = 0
        self.warm = False
        self.tail.fill(0.0)


class MiniCPMOAudioEncoder:
    """24-layer Whisper-Medium encoder + ReLU projector + AvgPool1d(5) (`apm.*` + `audio_projection_layer.*`)."""

    def __init__(self, cfg: MiniCPMOAudioConfig, tensors: dict[str, torch.Tensor],
                 device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self._lock = threading.Lock()
        self.t = {k: v.to(device=device, dtype=dtype).contiguous() for k, v in tensors.items()}
        self._mel_fb = torch.from_numpy(_slaney_mel_filterbank(cfg.n_fft, cfg.num_mel_bins, cfg.sample_rate))
        self.head_dim = cfg.d_model // cfg.encoder_attention_heads

    @classmethod
    def from_index(cls, idx, device: str = "cuda",
                   dtype: torch.dtype = torch.bfloat16) -> "MiniCPMOAudioEncoder | None":
        if not idx.audio:
            return None
        from safetensors import safe_open
        by_file: dict[str, list[str]] = {}
        for k, info in idx.audio.items():
            by_file.setdefault(info.file, []).append(k)
        tensors: dict[str, torch.Tensor] = {}
        for fp, keys in sorted(by_file.items()):
            with safe_open(fp, framework="pt", device="cpu") as f:
                for k in keys:
                    tensors[k] = f.get_tensor(k)
        return cls(idx.cfg.audio_cfg, tensors, device=device, dtype=dtype)

    @property
    def nbytes(self) -> int:
        return sum(v.numel() * v.element_size() for v in self.t.values())

    def _encode_mel(self, mel: torch.Tensor, stream: WhisperAudioStream | None = None,
                    trim: int = 0) -> torch.Tensor:
        """Encode `[80, T_mel]` -> `[T_out, out_hidden_size]` in `self.dtype`."""
        c = self.cfg
        x = mel.unsqueeze(0).to(device=self.device, dtype=self.dtype)  # [1, 80, T_mel]
        x = F.gelu(F.conv1d(x, self.t["apm.conv1.weight"], self.t["apm.conv1.bias"], stride=1, padding=1))
        x = F.gelu(F.conv1d(x, self.t["apm.conv2.weight"], self.t["apm.conv2.bias"], stride=2, padding=1))
        x = x.transpose(1, 2).contiguous()  # [1, T_enc, D]
        if trim > 0 and x.shape[1] > trim:
            skip = 1 if trim == 2 else 0
            t_keep = x.shape[1] - trim
            x = x[:, skip:skip + t_keep, :].contiguous()
        t_enc = x.shape[1]
        past = stream.past if stream is not None else 0
        if past + t_enc > c.max_source_positions:
            past = 0
            if stream is not None:
                stream.past = 0
        pos = self.t["apm.embed_positions.weight"][past:past + t_enc]
        x = x + pos.unsqueeze(0)

        nh, hd = c.encoder_attention_heads, self.head_dim
        scale = hd ** -0.5
        for li in range(c.encoder_layers):
            p = f"apm.layers.{li}"
            h = F.layer_norm(x, (c.d_model,), self.t[f"{p}.self_attn_layer_norm.weight"],
                             self.t[f"{p}.self_attn_layer_norm.bias"], 1e-5)
            q = F.linear(h, self.t[f"{p}.self_attn.q_proj.weight"], self.t[f"{p}.self_attn.q_proj.bias"])
            k = F.linear(h, self.t[f"{p}.self_attn.k_proj.weight"], None)
            v = F.linear(h, self.t[f"{p}.self_attn.v_proj.weight"], self.t[f"{p}.self_attn.v_proj.bias"])
            q = q.view(1, t_enc, nh, hd).transpose(1, 2)
            k = k.view(1, t_enc, nh, hd).transpose(1, 2)
            v = v.view(1, t_enc, nh, hd).transpose(1, 2)
            if stream is not None:
                stream.k_cache[li, :, past:past + t_enc] = k[0]
                stream.v_cache[li, :, past:past + t_enc] = v[0]
                k_all = stream.k_cache[li, :, :past + t_enc].unsqueeze(0)
                v_all = stream.v_cache[li, :, :past + t_enc].unsqueeze(0)
            else:
                k_all, v_all = k, v
            attn = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False, scale=scale)
            attn = attn.transpose(1, 2).reshape(1, t_enc, c.d_model)
            x = x + F.linear(attn, self.t[f"{p}.self_attn.out_proj.weight"],
                             self.t[f"{p}.self_attn.out_proj.bias"])
            h2 = F.layer_norm(x, (c.d_model,), self.t[f"{p}.final_layer_norm.weight"],
                              self.t[f"{p}.final_layer_norm.bias"], 1e-5)
            ff = F.gelu(F.linear(h2, self.t[f"{p}.fc1.weight"], self.t[f"{p}.fc1.bias"]))
            ff = F.linear(ff, self.t[f"{p}.fc2.weight"], self.t[f"{p}.fc2.bias"])
            x = x + ff

        x = F.layer_norm(x, (c.d_model,), self.t["apm.layer_norm.weight"], self.t["apm.layer_norm.bias"], 1e-5)
        # ReLU multimodal projector + AvgPool1d(pool_step)
        x = F.relu(F.linear(x, self.t["audio_projection_layer.linear1.weight"],
                            self.t["audio_projection_layer.linear1.bias"]))
        x = F.linear(x, self.t["audio_projection_layer.linear2.weight"],
                     self.t["audio_projection_layer.linear2.bias"])
        # [1, T_enc, out_dim] -> [1, out_dim, T_enc] -> AvgPool1d(pool_step) -> [T_out, out_dim]
        pooled = F.avg_pool1d(x.transpose(1, 2), kernel_size=c.pool_step, stride=c.pool_step)
        return pooled[0].transpose(0, 1).contiguous()

    @torch.no_grad()
    def encode_pcm(self, pcm_16k: np.ndarray) -> torch.Tensor:
        with self._lock:
            chunks = []
            off = 0
            n = int(pcm_16k.size)
            while off < n:
                seg = pcm_16k[off:off + MAX_CHUNK_SAMPLES]
                t_mel = (int(seg.size) + HOP_LENGTH - 1) // HOP_LENGTH
                mel_full = whisper_log_mel(seg, self._mel_fb, pad_to_30s=True)
                mel = mel_full[:, :t_mel]
                chunks.append(self._encode_mel(mel))
                off += MAX_CHUNK_SAMPLES
            return torch.cat(chunks, dim=0) if chunks else torch.zeros(0, self.cfg.out_hidden_size,
                                                                       dtype=self.dtype, device=self.device)

    @torch.no_grad()
    def encode_clip(self, clip: AudioClip) -> torch.Tensor:
        return self.encode_pcm(clip.pcm_16k)

    def make_clip(self, raw_bytes: bytes, *, fmt: str = "wav", source: str = "data") -> AudioClip:
        return make_audio_clip(raw_bytes, pool_step=self.cfg.pool_step, fmt=fmt, source=source)

    def new_stream(self) -> WhisperAudioStream:
        return WhisperAudioStream(self.cfg, self.device, self.dtype)

    @torch.no_grad()
    def encode_stream_unit(self, stream: WhisperAudioStream, pcm_16k_1s: np.ndarray) -> torch.Tensor:
        """Encode one 1.0 s (16,000-sample) streaming audio unit into 10 LLM audio embeddings."""
        if pcm_16k_1s.size != 16000:
            raise ValueError(f"streaming audio unit requires 16000 samples, got {pcm_16k_1s.size}")
        with self._lock:
            overlap = 1200 if stream.warm else 560
            buf = np.empty(overlap + 16000, dtype=np.float32)
            if stream.warm:
                buf[:overlap] = stream.tail[:overlap]
            else:
                buf[:overlap] = 0.0
            buf[overlap:] = pcm_16k_1s
            frames = 104 if stream.warm else 102
            left = 2 if stream.warm else 0
            mel_full = whisper_log_mel(buf, self._mel_fb, pad_to_30s=False)
            window = mel_full[:, left:left + frames]
            if window.shape[1] < frames:
                window = F.pad(window, (0, frames - window.shape[1]))
            trim = 2 if stream.warm else 1
            out = self._encode_mel(window, stream=stream, trim=trim)
            stream.past += 50
            stream.warm = True
            stream.tail[:] = pcm_16k_1s[14800:16000]
            return out
