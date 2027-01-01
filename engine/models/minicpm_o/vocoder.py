"""MiniCPM-o 5.5 Conditional Flow-Matching + Causal Neural HiFT 24 kHz Vocoder.

Pure PyTorch (zero `trust_remote_code`) implementation matching `openbmb/MiniCPM-o-5_5`
(`assets/token2wav_causal_vocoder/vocoder_{flow,hift}.safetensors`) and
`TEngine/models/causal_vocoder.tdm`:
  1. `CausalMaskedDiffWithXvec` (Flow):
     - Speaker L2Norm + affine `(192 -> 80)`
     - `UpsampleConformerEncoderV2`: `input_embedding(6561, 512)` -> `embed` (`Linear+LN+*sqrt(512)`)
       -> `PreLookaheadLayer` (`Conv1d(k=4, right_pad=3)` -> `LeakyReLU(0.01)` -> `Conv1d(k=3, left_pad=2)` + res)
       -> 6 ESPnet RelPos attention blocks (Swish FFN)
       -> nearest 2x upsample + `up_layer.conv` (`k=5, left_pad=4`) -> `up_embed`
       -> 4 ESPnet RelPos attention blocks -> `after_norm` -> `encoder_proj(512 -> 80)`
     - `CausalConditionalCFM`: 10-step (WAV) / 5-step (streaming) cosine-scheduled Euler ODE with
       batched `B=2` classifier-free guidance (`cfg=0.7`) over a 16-layer causal-conv `DiT`
       (`adaLN-Zero`, QK-LayerNorm bidirectional attention, 2-conv Mish causal block, tanh-GELU MLP).
  2. `CausalHiFTGenerator` (HiFT):
     - 5-layer causal ELU F0 predictor (`80 -> 512 -> 1`, `abs`)
     - `SourceModuleHnNSF` (`SineGen2` causal=True, FP64 harmonic phase accumulation, 9 harmonics -> `tanh(Linear)`)
     - Centered reflect-padded 16-pt periodic Hann STFT (`hop=4`)
     - `conv_pre` (`k=5, right_pad=4`) -> 3 upsample stages (`[8, 5, 3]`, kernels `[16, 11, 7]`) with
       multi-scale source downsampling (`[15, 3, 1]`), `source_resblocks`, and 3 Snake dilated causal
       `resblocks` (`k in {3, 7, 11}`, `d in {1, 3, 5}`)
     - `conv_post` (`k=7, left_pad=6`) -> centered 16-pt periodic Hann overlap-add iSTFT clamped `[-0.99, 0.99]`.
  3. `VocoderStream`: stateful chunked 24 kHz PCM16 synthesis with 12-code (24-frame) tail conditioning,
     3-code speculative lookahead, 10 ms raised-cosine crossfade, duplex 30 ms junction dip, and FP64
     harmonic phase continuity across chunk boundaries.
"""

from __future__ import annotations

import io
import math
import os
import struct
import threading
import wave
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

SAMPLE_RATE = 24000
MEL_DIM = 80
SPK_DIM = 192
VOCAB_SIZE = 6561
UP_STRIDE = 2
HIFT_UP_RATES = (8, 5, 3)
HIFT_UP_KERNS = (16, 11, 7)
HIFT_DOWN_RATES = (15, 3, 1)
HIFT_RES_KERNS = (3, 7, 11)
HIFT_SRC_RES_KERNS = (7, 7, 11)
HIFT_DILATIONS = (1, 3, 5)
HIFT_N_FFT = 16
HIFT_HOP = 4
HIFT_HOP_TOTAL = 8 * 5 * 3 * 4  # 480 samples per 50 Hz mel frame = 20 ms
AUDIO_LIMIT = 0.99
CFG_RATE = 0.7
STREAM_STEPS = 5
WAV_STEPS = 10
MAX_STREAM_PROMPT_TOKS = 50


def _xorshift64star(state: int) -> int:
    x = state & 0xFFFFFFFFFFFFFFFF
    x ^= (x >> 12) & 0xFFFFFFFFFFFFFFFF
    x ^= (x << 25) & 0xFFFFFFFFFFFFFFFF
    x ^= (x >> 27) & 0xFFFFFFFFFFFFFFFF
    return x & 0xFFFFFFFFFFFFFFFF


def _box_muller_noise(t_mel: int, mdim: int, seed: int) -> tuple[np.ndarray, int]:
    """Deterministic Box-Muller Gaussian noise `[t_mel, mdim]` float32 matching `causal_vocoder.tdm`."""
    st = (seed or 0x517CC1B727220A95) & 0xFFFFFFFFFFFFFFFF
    n_el = t_mel * mdim
    out = np.empty(n_el, dtype=np.float32)
    two_pi = 2.0 * math.pi
    inv53 = 1.0 / 9007199254740992.0
    mult = 0x2545F4914F6CDD1D
    idx = 0
    while idx < n_el:
        st = _xorshift64star(st)
        u1 = (((st * mult) & 0xFFFFFFFFFFFFFFFF) >> 11) * inv53
        if u1 < 1e-12:
            u1 = 1e-12
        st = _xorshift64star(st)
        u2 = (((st * mult) & 0xFFFFFFFFFFFFFFFF) >> 11) * inv53
        r = math.sqrt(-2.0 * math.log(u1))
        out[idx] = float(r * math.cos(two_pi * u2))
        if idx + 1 < n_el:
            out[idx + 1] = float(r * math.sin(two_pi * u2))
        idx += 2
    return out.reshape(t_mel, mdim), st


def _espnet_rel_pos(t_len: int, d_model: int, device: torch.device) -> torch.Tensor:
    """ESPnet relative positional encoding `[2*t_len - 1, d_model]` float32."""
    half = d_model // 2
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float64) * (-math.log(10000.0) / d_model))
    pos_pos = torch.arange(t_len - 1, -1, -1, dtype=torch.float64)
    pos_neg = -torch.arange(1, t_len, dtype=torch.float64)
    pos = torch.cat((pos_pos, pos_neg), dim=0)  # [2*t_len - 1]
    ang = torch.outer(pos, div)  # [2*t_len - 1, half]
    pe = torch.empty(2 * t_len - 1, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(ang).float()
    pe[:, 1::2] = torch.cos(ang).float()
    return pe.to(device=device)


def _timestep_sinusoid(t_val: float, freq_dim: int, device: torch.device) -> torch.Tensor:
    """Sinusoidal timestep embedding `[1, freq_dim]` (`[cos, sin]` order, scaled by `t * 1000`)."""
    half = freq_dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float64) / half)
    args = (float(t_val) * 1000.0) * freqs
    emb = torch.cat((torch.cos(args), torch.sin(args)), dim=0).float()
    return emb.unsqueeze(0).to(device=device)


def _snake(x: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Snake activation: `x + (1 / (alpha + 1e-9)) * sin^2(alpha * x)` for `[B, C, T]`."""
    a = alpha.view(1, -1, 1)
    s = torch.sin(x * a)
    return x + (s * s) / (a + 1e-9)


def _causal_conv1d(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, *,
                   pad_left: int = 0, pad_right: int = 0, stride: int = 1,
                   dilation: int = 1) -> torch.Tensor:
    if pad_left > 0 or pad_right > 0:
        x = F.pad(x, (pad_left, pad_right))
    return F.conv1d(x, w, b, stride=stride, dilation=dilation)


def wav_to_pcm16(wav: np.ndarray) -> bytes:
    """Quantize float32 waveform `[-1, 1]` to signed little-endian PCM16 bytes."""
    clipped = np.clip(np.asarray(wav, dtype=np.float32), -1.0, 1.0)
    scaled = np.rint(clipped * 32767.0).astype("<i2")
    return scaled.tobytes()


def encode_wav_pcm16_24k(wav: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Encode mono float32 waveform into a standard 44-byte RIFF/WAVE PCM16 buffer."""
    pcm = wav_to_pcm16(wav)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm)
    return buf.getvalue()


@dataclass
class _ExcitationState:
    harmonic_phase: np.ndarray = field(default_factory=lambda: np.zeros(9, dtype=np.float64))
    rng: int = 0x243F6A8885A308D3

    def copy(self) -> "_ExcitationState":
        return _ExcitationState(self.harmonic_phase.copy(), int(self.rng))


class CausalVocoder:
    """Pure-PyTorch `CausalMaskedDiffWithXvec` + `CausalHiFTGenerator` 24 kHz vocoder."""

    def __init__(self, flow: dict[str, torch.Tensor], hift: dict[str, torch.Tensor],
                 device: str = "cuda"):
        self.device = torch.device(device)
        self._lock = threading.Lock()
        # Keep flow and HiFT weights in FP32 for exact harmonic/mel fidelity (total ~450 MB).
        self.f = {k: v.to(device=self.device, dtype=torch.float32).contiguous() for k, v in flow.items()}
        self.h = {k: v.to(device=self.device, dtype=torch.float32).contiguous() for k, v in hift.items()}

        # Infer block counts directly from safetensors keys.
        self.n_enc1 = self._count_layers(self.f, "encoder.encoders.")
        self.n_enc2 = self._count_layers(self.f, "encoder.up_encoders.")
        self.n_dit = self._count_layers(self.f, "decoder.estimator.blocks.")
        self.flow_dim = int(self.f["input_embedding.weight"].shape[1])
        self.flow_heads = int(self.f["encoder.encoders.0.self_attn.pos_bias_u"].shape[0])
        self.flow_hd = int(self.f["encoder.encoders.0.self_attn.pos_bias_u"].shape[1])
        self.dit_dim = int(self.f["decoder.estimator.in_proj.weight"].shape[0])
        self.dit_hd = int(self.f["decoder.estimator.blocks.0.attn.q_norm.weight"].shape[0])
        self.dit_heads = self.dit_dim // self.dit_hd
        self.freq_dim = int(self.f["decoder.estimator.t_embedder.mlp.0.weight"].shape[1])

        # Precompute 16-pt periodic Hann window and DFT/iDFT matrices on device.
        self._hann = torch.hann_window(HIFT_N_FFT, periodic=True, dtype=torch.float32, device=self.device)
        self._src_lin_w = self.h["m_source.l_linear.weight"].squeeze(0).detach().cpu().numpy().astype(np.float64)
        self._src_lin_b = float(self.h["m_source.l_linear.bias"].item())

    @staticmethod
    def _count_layers(d: dict[str, torch.Tensor], prefix: str) -> int:
        idxs = set()
        lp = len(prefix)
        for k in d:
            if k.startswith(prefix):
                rest = k[lp:].split(".", 1)[0]
                if rest.isdigit():
                    idxs.add(int(rest))
        return (max(idxs) + 1) if idxs else 0

    @classmethod
    def from_dir(cls, vocoder_dir: str | None, device: str = "cuda") -> "CausalVocoder | None":
        if not vocoder_dir:
            return None
        fp_flow = os.path.join(vocoder_dir, "vocoder_flow.safetensors")
        fp_hift = os.path.join(vocoder_dir, "vocoder_hift.safetensors")
        if not (os.path.isfile(fp_flow) and os.path.isfile(fp_hift)):
            return None
        from safetensors import safe_open
        flow: dict[str, torch.Tensor] = {}
        with safe_open(fp_flow, framework="pt", device="cpu") as f:
            for k in f.keys():
                flow[k] = f.get_tensor(k)
        hift: dict[str, torch.Tensor] = {}
        with safe_open(fp_hift, framework="pt", device="cpu") as f:
            for k in f.keys():
                hift[k] = f.get_tensor(k)
        return cls(flow, hift, device=device)

    @property
    def nbytes(self) -> int:
        return (sum(v.numel() * v.element_size() for v in self.f.values())
                + sum(v.numel() * v.element_size() for v in self.h.values()))

    # ------------------------------------------------------------------ Flow

    def _rel_pos_attn(self, x: torch.Tensor, pos_emb: torch.Tensor, prefix: str) -> torch.Tensor:
        """Bidirectional ESPnet relative-position multi-head attention on `[T, D]`."""
        T, D = x.shape
        nh, hd = self.flow_heads, self.flow_hd
        f = self.f
        q = F.linear(x, f[f"{prefix}.linear_q.weight"], f[f"{prefix}.linear_q.bias"]).view(T, nh, hd)
        k = F.linear(x, f[f"{prefix}.linear_k.weight"], f[f"{prefix}.linear_k.bias"]).view(T, nh, hd)
        v = F.linear(x, f[f"{prefix}.linear_v.weight"], f[f"{prefix}.linear_v.bias"]).view(T, nh, hd)
        p = F.linear(pos_emb, f[f"{prefix}.linear_pos.weight"]).view(2 * T - 1, nh, hd)
        bu = f[f"{prefix}.pos_bias_u"]  # [nh, hd]
        bv = f[f"{prefix}.pos_bias_v"]  # [nh, hd]

        # [nh, T, hd]
        q_u = (q + bu.unsqueeze(0)).transpose(0, 1)
        q_v = (q + bv.unsqueeze(0)).transpose(0, 1)
        k_t = k.transpose(0, 1)
        v_t = v.transpose(0, 1)
        p_t = p.transpose(0, 1)  # [nh, 2*T - 1, hd]

        ac = torch.matmul(q_u, k_t.transpose(-2, -1))  # [nh, T, T]
        bd_full = torch.matmul(q_v, p_t.transpose(-2, -1))  # [nh, T, 2*T - 1]
        # Match `p_idx = (T - 1 - tq) + tk` exactly.
        tq = torch.arange(T, device=x.device).unsqueeze(1)
        tk = torch.arange(T, device=x.device).unsqueeze(0)
        p_idx = ((T - 1) - tq + tk).unsqueeze(0).expand(nh, T, T)
        bd = torch.gather(bd_full, 2, p_idx)

        scores = (ac + bd) * (hd ** -0.5)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v_t).transpose(0, 1).reshape(T, D)
        return F.linear(out, f[f"{prefix}.linear_out.weight"], f[f"{prefix}.linear_out.bias"])

    def _run_enc_stack(self, x: torch.Tensor, prefix: str, n_layers: int) -> torch.Tensor:
        T, D = x.shape
        pos_emb = _espnet_rel_pos(T, D, x.device)
        f = self.f
        for i in range(n_layers):
            bp = f"{prefix}.{i}"
            h = F.layer_norm(x, (D,), f[f"{bp}.norm_mha.weight"], f[f"{bp}.norm_mha.bias"], 1e-12)
            x = x + self._rel_pos_attn(h, pos_emb, f"{bp}.self_attn")
            h = F.layer_norm(x, (D,), f[f"{bp}.norm_ff.weight"], f[f"{bp}.norm_ff.bias"], 1e-12)
            ff = F.silu(F.linear(h, f[f"{bp}.feed_forward.w_1.weight"], f[f"{bp}.feed_forward.w_1.bias"]))
            ff = F.linear(ff, f[f"{bp}.feed_forward.w_2.weight"], f[f"{bp}.feed_forward.w_2.bias"])
            x = x + ff
        return x

    def _encode_tokens_to_mu(self, tok_ids: list[int]) -> torch.Tensor:
        """`UpsampleConformerEncoderV2` + `encoder_proj`: `[T_tok]` -> `mu [2*T_tok, 80]`."""
        f = self.f
        D = self.flow_dim
        ids = torch.tensor(tok_ids, dtype=torch.long, device=self.device).clamp(0, VOCAB_SIZE - 1)
        x = f["input_embedding.weight"].index_select(0, ids)  # [T, 512]
        # embed: Linear + LN(1e-5) + * sqrt(D)
        x = F.linear(x, f["encoder.embed.out.0.weight"], f["encoder.embed.out.0.bias"])
        x = F.layer_norm(x, (D,), f["encoder.embed.out.1.weight"], f["encoder.embed.out.1.bias"], 1e-5)
        x = x * math.sqrt(D)
        # PreLookaheadLayer: Conv1d(k=4, right_pad=3) -> LeakyReLU(0.01) -> Conv1d(k=3, left_pad=2) + x
        xt = x.transpose(0, 1).unsqueeze(0)  # [1, D, T]
        c1 = _causal_conv1d(xt, f["encoder.pre_lookahead_layer.conv1.weight"],
                            f["encoder.pre_lookahead_layer.conv1.bias"], pad_right=3)
        c1 = F.leaky_relu(c1, negative_slope=0.01)
        c2 = _causal_conv1d(c1, f["encoder.pre_lookahead_layer.conv2.weight"],
                            f["encoder.pre_lookahead_layer.conv2.bias"], pad_left=2)
        x = x + c2[0].transpose(0, 1)
        # Stage 1 Conformer (6 blocks)
        x = self._run_enc_stack(x, "encoder.encoders", self.n_enc1)
        # 2x nearest upsample + up_layer.conv (k=5, left_pad=4)
        xt = x.transpose(0, 1).unsqueeze(0)
        up = F.interpolate(xt, scale_factor=UP_STRIDE, mode="nearest")
        up = _causal_conv1d(up, f["encoder.up_layer.conv.weight"],
                            f["encoder.up_layer.conv.bias"], pad_left=UP_STRIDE * 2)
        x = up[0].transpose(0, 1)  # [2*T, 512]
        # up_embed: Linear + LN(1e-5) + * sqrt(D)
        x = F.linear(x, f["encoder.up_embed.out.0.weight"], f["encoder.up_embed.out.0.bias"])
        x = F.layer_norm(x, (D,), f["encoder.up_embed.out.1.weight"], f["encoder.up_embed.out.1.bias"], 1e-5)
        x = x * math.sqrt(D)
        # Stage 2 Conformer (4 blocks) + after_norm + encoder_proj
        x = self._run_enc_stack(x, "encoder.up_encoders", self.n_enc2)
        x = F.layer_norm(x, (D,), f["encoder.after_norm.weight"], f["encoder.after_norm.bias"], 1e-5)
        return F.linear(x, f["encoder_proj.weight"], f["encoder_proj.bias"])

    def _dit_forward_b2(self, x_in: torch.Tensor, t_silu: torch.Tensor) -> torch.Tensor:
        """Batched `B=2` 16-layer causal-conv `DiT`: `[2, T, 320]` -> `[2, T, 80]`."""
        f = self.f
        B, T, _ = x_in.shape
        D, nh, hd = self.dit_dim, self.dit_heads, self.dit_hd
        scale = hd ** -0.5

        x = F.linear(x_in, f["decoder.estimator.in_proj.weight"], f["decoder.estimator.in_proj.bias"])
        for bi in range(self.n_dit):
            bp = f"decoder.estimator.blocks.{bi}"
            ada = F.linear(t_silu, f[f"{bp}.adaLN_modulation.1.weight"], f[f"{bp}.adaLN_modulation.1.bias"])
            sh_msa, sc_msa, gt_msa, sh_mlp, sc_mlp, gt_mlp, sh_cnv, sc_cnv, gt_cnv = ada.chunk(9, dim=-1)

            # 1. Attention branch (bidirectional SDPA with QK LayerNorm)
            xn = F.layer_norm(x, (D,), None, None, 1e-6) * (1.0 + sc_msa.unsqueeze(1)) + sh_msa.unsqueeze(1)
            q = F.linear(xn, f[f"{bp}.attn.to_q.weight"], f[f"{bp}.attn.to_q.bias"]).view(B, T, nh, hd)
            k = F.linear(xn, f[f"{bp}.attn.to_k.weight"], f[f"{bp}.attn.to_k.bias"]).view(B, T, nh, hd)
            v = F.linear(xn, f[f"{bp}.attn.to_v.weight"], f[f"{bp}.attn.to_v.bias"]).view(B, T, nh, hd)
            q = F.layer_norm(q, (hd,), f[f"{bp}.attn.q_norm.weight"], f[f"{bp}.attn.q_norm.bias"], 1e-5).transpose(1, 2)
            k = F.layer_norm(k, (hd,), f[f"{bp}.attn.k_norm.weight"], f[f"{bp}.attn.k_norm.bias"], 1e-5).transpose(1, 2)
            v = v.transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=scale)
            a = a.transpose(1, 2).reshape(B, T, D)
            a = F.linear(a, f[f"{bp}.attn.proj.weight"], f[f"{bp}.attn.proj.bias"])
            x = x + gt_msa.unsqueeze(1) * a

            # 2. CausalConvBlock branch (k=3 left-pad 2 -> LN(1e-5) -> Mish -> k=3 left-pad 2)
            xn = F.layer_norm(x, (D,), None, None, 1e-6) * (1.0 + sc_cnv.unsqueeze(1)) + sh_cnv.unsqueeze(1)
            xc = _causal_conv1d(xn.transpose(1, 2), f[f"{bp}.conv.block.1.weight"],
                                f[f"{bp}.conv.block.1.bias"], pad_left=2).transpose(1, 2)
            xc = F.layer_norm(xc, (D,), f[f"{bp}.conv.block.3.weight"], f[f"{bp}.conv.block.3.bias"], 1e-5)
            xc = F.mish(xc)
            xc = _causal_conv1d(xc.transpose(1, 2), f[f"{bp}.conv.block.6.weight"],
                                f[f"{bp}.conv.block.6.bias"], pad_left=2).transpose(1, 2)
            x = x + gt_cnv.unsqueeze(1) * xc

            # 3. MLP branch (tanh-GELU)
            xn = F.layer_norm(x, (D,), None, None, 1e-6) * (1.0 + sc_mlp.unsqueeze(1)) + sh_mlp.unsqueeze(1)
            m = F.gelu(F.linear(xn, f[f"{bp}.mlp.fc1.weight"], f[f"{bp}.mlp.fc1.bias"]), approximate="tanh")
            m = F.linear(m, f[f"{bp}.mlp.fc2.weight"], f[f"{bp}.mlp.fc2.bias"])
            x = x + gt_mlp.unsqueeze(1) * m

        # FinalLayer
        fada = F.linear(t_silu, f["decoder.estimator.final_layer.adaLN_modulation.1.weight"],
                        f["decoder.estimator.final_layer.adaLN_modulation.1.bias"])
        f_sh, f_sc = fada.chunk(2, dim=-1)
        xn = F.layer_norm(x, (D,), None, None, 1e-6) * (1.0 + f_sc.unsqueeze(1)) + f_sh.unsqueeze(1)
        return F.linear(xn, f["decoder.estimator.final_layer.linear.weight"],
                        f["decoder.estimator.final_layer.linear.bias"])

    @torch.no_grad()
    def flow_mel(self, codes: list[int], *, spk_emb: np.ndarray | None = None,
                 prompt_tokens: list[int] | None = None,
                 prompt_mel_tc: np.ndarray | None = None,
                 n_steps: int = WAV_STEPS, seed: int = 0x517CC1B727220A95,
                 noise_ct: np.ndarray | None = None,
                 cancel_event: threading.Event | None = None) -> torch.Tensor | None:
        """Synthesize 50 Hz mel `[80, 2 * len(codes)]` (channel-major fp32 on device)."""
        if not codes:
            return torch.zeros(MEL_DIM, 0, dtype=torch.float32, device=self.device)
        ptoks = list(prompt_tokens or ())
        n_ptoks = len(ptoks)
        n_pmel = n_ptoks * UP_STRIDE
        all_toks = ptoks + list(codes)
        t_mel = len(all_toks) * UP_STRIDE

        # Speaker embedding L2Norm + affine -> [80]
        if spk_emb is not None and spk_emb.size >= SPK_DIM:
            s = torch.from_numpy(np.asarray(spk_emb[:SPK_DIM], dtype=np.float32)).to(self.device)
            s = s / s.norm(p=2).clamp(min=1e-12)
        else:
            s = torch.zeros(SPK_DIM, dtype=torch.float32, device=self.device)
        spk_80 = F.linear(s, self.f["spk_embed_affine_layer.weight"], self.f["spk_embed_affine_layer.bias"])

        mu = self._encode_tokens_to_mu(all_toks)  # [t_mel, 80]

        if noise_ct is not None:
            x = torch.from_numpy(np.ascontiguousarray(noise_ct.T, dtype=np.float32)).to(self.device)
        else:
            z_np, _ = _box_muller_noise(t_mel, MEL_DIM, seed)
            x = torch.from_numpy(z_np).to(self.device)

        cond_mel = torch.zeros(t_mel, MEL_DIM, dtype=torch.float32, device=self.device)
        if n_pmel > 0 and prompt_mel_tc is not None:
            pm = torch.from_numpy(np.ascontiguousarray(prompt_mel_tc[:n_pmel], dtype=np.float32)).to(self.device)
            cond_mel[:pm.shape[0]] = pm

        spk_tile = spk_80.unsqueeze(0).expand(t_mel, MEL_DIM)
        zeros_3 = torch.zeros(t_mel, MEL_DIM * 3, dtype=torch.float32, device=self.device)
        cond_tail = torch.cat((mu, spk_tile, cond_mel), dim=-1)  # [t_mel, 240]

        half_pi = 0.5 * math.pi
        for step in range(n_steps):
            if cancel_event is not None and cancel_event.is_set():
                return None
            t0 = 1.0 - math.cos((step / float(n_steps)) * half_pi)
            t1 = 1.0 - math.cos(((step + 1) / float(n_steps)) * half_pi)
            dt = float(t1 - t0)
            tf = _timestep_sinusoid(t0, self.freq_dim, self.device)
            te = F.silu(F.linear(tf, self.f["decoder.estimator.t_embedder.mlp.0.weight"],
                                 self.f["decoder.estimator.t_embedder.mlp.0.bias"]))
            te = F.silu(F.linear(te, self.f["decoder.estimator.t_embedder.mlp.2.weight"],
                                 self.f["decoder.estimator.t_embedder.mlp.2.bias"]))
            x_in = torch.stack((torch.cat((x, cond_tail), dim=-1),
                                torch.cat((x, zeros_3), dim=-1)), dim=0)  # [2, t_mel, 320]
            v = self._dit_forward_b2(x_in, te)  # [2, t_mel, 80]
            v_cfg = (1.0 + CFG_RATE) * v[0] - CFG_RATE * v[1]
            x = x + dt * v_cfg

        return x[n_pmel:].transpose(0, 1).contiguous()  # [80, t_gen]

    # ------------------------------------------------------------------ HiFT

    def _f0_predict(self, mel_bct: torch.Tensor) -> np.ndarray:
        """5-layer causal ELU F0 predictor: `[1, 80, T]` -> `abs(f0) [T]` float64."""
        h = self.h
        x = F.elu(_causal_conv1d(mel_bct, h["f0_predictor.condnet.0.weight"],
                                 h["f0_predictor.condnet.0.bias"], pad_right=3))
        for idx in (2, 4, 6, 8):
            x = F.elu(_causal_conv1d(x, h[f"f0_predictor.condnet.{idx}.weight"],
                                     h[f"f0_predictor.condnet.{idx}.bias"], pad_left=2))
        out = F.linear(x[0].transpose(0, 1), h["f0_predictor.classifier.weight"],
                       h["f0_predictor.classifier.bias"]).squeeze(-1)
        return out.abs().detach().cpu().numpy().astype(np.float64)

    def _sinegen_source(self, f0: np.ndarray, *, zero_noise: bool = False,
                        exc_pair: list[_ExcitationState] | None = None,
                        prefix: int = 0, committed: int = 0) -> torch.Tensor:
        """FP64 causal `SineGen2` + `m_source.l_linear` + `tanh` -> `[1, n_samp]` float32 on device."""
        t_mel = int(f0.shape[0])
        n_samp = t_mel * HIFT_HOP_TOTAL
        n_harm = 9
        sr_d = float(SAMPLE_RATE)
        two_pi = 2.0 * math.pi
        hop_d = float(HIFT_HOP_TOTAL)

        src_state = _ExcitationState()
        base_dots = np.empty(t_mel, dtype=np.float32)
        noise_amps = np.empty(t_mel, dtype=np.float32)
        harm_k = np.arange(1, n_harm + 1, dtype=np.float64)

        for t in range(t_mel):
            if exc_pair is not None:
                if prefix != 0 and t == 0:
                    src_state = exc_pair[0].copy()
                if prefix != 0 and t == prefix:
                    src_state = exc_pair[1].copy()
                if committed >= 24 and t == committed - 24:
                    exc_pair[0] = src_state.copy()
                if t == committed:
                    exc_pair[1] = src_state.copy()
            f0_v = float(f0[t])
            uv = 1.0 if f0_v > 10.0 else 0.0
            noise_amp = uv * 0.003 + (1.0 - uv) * (0.1 / 3.0)
            fk = (f0_v * harm_k) / sr_d
            rad = fk - np.floor(fk)
            src_state.harmonic_phase += rad
            ph = (src_state.harmonic_phase * two_pi) * hop_d
            sv = np.sin(ph) * 0.1 * uv
            base_dots[t] = float(self._src_lin_b + float(np.dot(sv, self._src_lin_w)))
            noise_amps[t] = 0.0 if zero_noise else float(noise_amp)

        # Broadcast base_dot across hop_total samples per mel frame + optional uniform noise on GPU.
        base_t = torch.from_numpy(base_dots).to(self.device).repeat_interleave(HIFT_HOP_TOTAL)
        if not zero_noise:
            na_t = torch.from_numpy(noise_amps).to(self.device).repeat_interleave(HIFT_HOP_TOTAL)
            w_t = self.h["m_source.l_linear.weight"].squeeze(0)  # [9]
            # Vectorized harmonic uniform [0, 1) noise dot l_linear.weight matching SineGen2.
            u = torch.rand(n_samp, n_harm, device=self.device, dtype=torch.float32)
            base_t = base_t + na_t * (u @ w_t)
        return torch.tanh(base_t).unsqueeze(0)  # [1, n_samp]

    def _run_resblock(self, x: torch.Tensor, prefix: str, k_sz: int) -> torch.Tensor:
        h = self.h
        for u, dil in enumerate(HIFT_DILATIONS):
            y = _snake(x, h[f"{prefix}.activations1.{u}.alpha"])
            y = _causal_conv1d(y, h[f"{prefix}.convs1.{u}.weight"],
                               h[f"{prefix}.convs1.{u}.bias"],
                               pad_left=(k_sz - 1) * dil, dilation=dil)
            y = _snake(y, h[f"{prefix}.activations2.{u}.alpha"])
            y = _causal_conv1d(y, h[f"{prefix}.convs2.{u}.weight"],
                               h[f"{prefix}.convs2.{u}.bias"], pad_left=k_sz - 1)
            x = x + y
        return x

    @torch.no_grad()
    def hift_wav(self, mel_ct: torch.Tensor, *, zero_noise: bool = False,
                 exc_pair: list[_ExcitationState] | None = None,
                 prefix: int = 0, committed: int = 0,
                 cancel_event: threading.Event | None = None) -> np.ndarray | None:
        """Synthesize 24 kHz float32 waveform `[t_mel * 480]` from `[80, t_mel]` mel on device."""
        h = self.h
        mel_bct = mel_ct.unsqueeze(0).to(device=self.device, dtype=torch.float32)  # [1, 80, T]
        t_mel = int(mel_bct.shape[2])
        if t_mel == 0:
            return np.zeros(0, dtype=np.float32)
        n_samp = t_mel * HIFT_HOP_TOTAL

        f0 = self._f0_predict(mel_bct)
        if cancel_event is not None and cancel_event.is_set():
            return None
        src = self._sinegen_source(f0, zero_noise=zero_noise, exc_pair=exc_pair,
                                   prefix=prefix, committed=committed)
        # Centered reflect-padded 16-pt periodic Hann STFT -> [1, 18, n_frames]
        stft_c = torch.stft(src, HIFT_N_FFT, hop_length=HIFT_HOP, window=self._hann,
                            center=True, pad_mode="reflect", return_complex=True)
        stft_feat = torch.cat((stft_c.real, stft_c.imag), dim=1)  # [1, 18, n_frames]

        x = _causal_conv1d(mel_bct, h["conv_pre.weight"], h["conv_pre.bias"], pad_right=4)
        for st in range(3):
            if cancel_event is not None and cancel_event.is_set():
                return None
            u_rate = HIFT_UP_RATES[st]
            u_kern = HIFT_UP_KERNS[st]
            x = F.leaky_relu(x, negative_slope=0.1)
            x = F.interpolate(x, scale_factor=u_rate, mode="nearest")
            x = _causal_conv1d(x, h[f"ups.{st}.weight"], h[f"ups.{st}.bias"], pad_left=u_kern - 1)
            if st == 2:
                x = F.pad(x, (1, 0), mode="reflect")
            dr = HIFT_DOWN_RATES[st]
            sd_pad = (dr - 1) if dr > 1 else 0
            si = _causal_conv1d(stft_feat, h[f"source_downs.{st}.weight"],
                                h[f"source_downs.{st}.bias"], pad_left=sd_pad, stride=dr)
            si = self._run_resblock(si, f"source_resblocks.{st}", HIFT_SRC_RES_KERNS[st])
            x = x + si
            xs = None
            for j in range(3):
                rb = self._run_resblock(x, f"resblocks.{st * 3 + j}", HIFT_RES_KERNS[j])
                xs = rb if xs is None else (xs + rb)
            x = xs * (1.0 / 3.0)

        x = F.leaky_relu(x, negative_slope=0.01)
        post = _causal_conv1d(x, h["conv_post.weight"], h["conv_post.bias"], pad_left=6)  # [1, 18, n_frames]
        n_bins = HIFT_N_FFT // 2 + 1
        mag = torch.exp(post[:, :n_bins, :]).clamp(max=100.0)
        phase = torch.sin(post[:, n_bins:, :])
        spec = torch.complex(mag * torch.cos(phase), mag * torch.sin(phase))
        wav = torch.istft(spec, HIFT_N_FFT, hop_length=HIFT_HOP, window=self._hann,
                          center=True, length=n_samp)
        wav = wav[0].clamp(-AUDIO_LIMIT, AUDIO_LIMIT)
        return wav.detach().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def synthesize_wav(self, codes: list[int], *, spk_emb: np.ndarray | None = None,
                       prompt_tokens: list[int] | None = None,
                       prompt_mel_tc: np.ndarray | None = None,
                       n_steps: int = WAV_STEPS, seed: int = 0x517CC1B727220A95,
                       cancel_event: threading.Event | None = None) -> bytes | None:
        """Synthesize complete 24 kHz PCM16 RIFF/WAVE bytes from 25 Hz speech codes."""
        with self._lock:
            mel = self.flow_mel(
                codes, spk_emb=spk_emb, prompt_tokens=prompt_tokens,
                prompt_mel_tc=prompt_mel_tc, n_steps=n_steps, seed=seed,
                cancel_event=cancel_event,
            )
            if mel is None:
                return None
            wav = self.hift_wav(mel, cancel_event=cancel_event)
            if wav is None:
                return None
            return encode_wav_pcm16_24k(wav, SAMPLE_RATE)

    @torch.no_grad()
    def synthesize_pcm(self, codes: list[int], *, spk_emb: np.ndarray | None = None,
                       prompt_tokens: list[int] | None = None,
                       prompt_mel_tc: np.ndarray | None = None,
                       n_steps: int = WAV_STEPS, seed: int = 0x517CC1B727220A95,
                       cancel_event: threading.Event | None = None) -> bytes | None:
        """Synthesize raw 24 kHz mono PCM16 bytes."""
        with self._lock:
            mel = self.flow_mel(
                codes, spk_emb=spk_emb, prompt_tokens=prompt_tokens,
                prompt_mel_tc=prompt_mel_tc, n_steps=n_steps, seed=seed,
                cancel_event=cancel_event,
            )
            if mel is None:
                return None
            wav = self.hift_wav(mel, cancel_event=cancel_event)
            if wav is None:
                return None
            return wav_to_pcm16(wav)


class VocoderStream:
    """Stateful streaming 24 kHz PCM16 synthesizer matching `CvocStream` in `causal_vocoder.tdm`."""

    def __init__(self, vocoder: CausalVocoder, *, spk_emb: np.ndarray | None = None,
                 prompt_tokens: list[int] | None = None,
                 prompt_mel_tc: np.ndarray | None = None,
                 duplex_prefix: bool = False,
                 cancel_event: threading.Event | None = None):
        self.voc = vocoder
        self.spk_emb = spk_emb
        self.prompt_tokens = list(prompt_tokens or ())[:MAX_STREAM_PROMPT_TOKS]
        self.prompt_mel_tc = (
            None if prompt_mel_tc is None else np.asarray(prompt_mel_tc[:len(self.prompt_tokens) * 2], dtype=np.float32)
        )
        self.duplex_prefix = bool(duplex_prefix)
        self.cancel_event = cancel_event
        self.tail_codes: list[int] = []
        self.tail_mel_tc: np.ndarray | None = None
        self.overlap = np.zeros(HIFT_HOP_TOTAL // 2, dtype=np.float32)  # 240 samples = 10 ms
        self.exc_pair = [_ExcitationState(), _ExcitationState()]
        self.flow_seed = 0x517CC1B727220A95

    @torch.no_grad()
    def synthesize_chunk(self, codes: list[int], count: int, right: int = 0) -> bytes | None:
        """Synthesize `count` committed codes with `right` speculative lookahead codes (`0` or `3`)."""
        if self.cancel_event is not None and self.cancel_event.is_set():
            return None
        if count <= 0:
            return b""
        win_codes = list(codes[:count + right])
        prefix_n = len(self.tail_codes)
        prefix_mel = prefix_n * UP_STRIDE

        if prefix_n > 0:
            pt, pm = self.tail_codes, self.tail_mel_tc
        else:
            pt, pm = self.prompt_tokens, self.prompt_mel_tc

        with self.voc._lock:
            mel = self.voc.flow_mel(
                win_codes, spk_emb=self.spk_emb, prompt_tokens=pt, prompt_mel_tc=pm,
                n_steps=STREAM_STEPS, seed=self.flow_seed, cancel_event=self.cancel_event,
            )
            if mel is None:
                return None
            if self.duplex_prefix and prefix_n == 0 and mel.shape[1] >= 2:
                mel[:, :2] = -11.512925  # log(1e-5) silence floor
            if prefix_n > 0 and self.tail_mel_tc is not None:
                pm_ct = torch.from_numpy(self.tail_mel_tc.T.copy()).to(mel.device)
                joined = torch.cat((pm_ct, mel), dim=1)
            else:
                joined = mel
            wav_full = self.voc.hift_wav(
                joined, exc_pair=self.exc_pair, prefix=prefix_mel,
                committed=prefix_mel + count * UP_STRIDE, cancel_event=self.cancel_event,
            )
            if wav_full is None:
                return None

        wav_cur = wav_full[prefix_mel * HIFT_HOP_TOTAL:].copy()
        samples = count * UP_STRIDE * HIFT_HOP_TOTAL
        fade = HIFT_HOP_TOTAL // 2  # 240 samples

        if self.duplex_prefix and prefix_n == 0:
            # 30 ms raised-cosine dip at frame 6 (duplex silence prefix junction).
            center = 6 * HIFT_HOP_TOTAL
            idx = np.arange(min(samples, wav_cur.size), dtype=np.int64)
            dist = np.abs(idx - center)
            mask = dist <= 720
            w = 0.5 - 0.5 * np.cos(math.pi * dist[mask] / 720.0)
            wav_cur[idx[mask]] *= w.astype(np.float32)

        if prefix_n > 0 and wav_cur.size >= fade:
            w = (0.5 - 0.5 * np.cos(math.pi * np.arange(fade, dtype=np.float64) / float(fade - 1))).astype(np.float32)
            wav_cur[:fade] = self.overlap * (1.0 - w) + wav_cur[:fade] * w

        if right > 0:
            if wav_cur.size >= samples + fade:
                self.overlap[:] = wav_cur[samples:samples + fade]
            else:
                self.overlap.fill(0.0)
            keep = min(count, 12)
            self.tail_codes = list(win_codes[count - keep:count])
            mel_np = mel.detach().cpu().numpy()  # [80, (count+right)*2]
            t0 = (count - keep) * UP_STRIDE
            t1 = count * UP_STRIDE
            self.tail_mel_tc = np.ascontiguousarray(mel_np[:, t0:t1].T, dtype=np.float32)
            # Advance Box-Muller seed to align noise with retained mel tail.
            skip = (len(pt) + count - keep) * UP_STRIDE * MEL_DIM
            st = self.flow_seed
            for _ in range(skip):
                st = _xorshift64star(st)
            self.flow_seed = st

        return wav_to_pcm16(wav_cur[:samples])
