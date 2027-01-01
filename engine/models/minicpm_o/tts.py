"""MiniCPM-o 5.5 20-Layer Llama Causal Speech-Code TTS Decoder (`tts.*`).

Pure PyTorch (zero `trust_remote_code`) implementation matching `openbmb/MiniCPM-o-5_5` and
`TEngine/models/omni_tts.tdm`:
  - 20-layer Llama backbone (`hidden_size=768`, `intermediate_size=3072`, `12Q/12KV`, `hd=64`, RoPE `theta=10000`)
  - Folded `weight_norm` output projection `head_code.0` (`6562` codes, `EOS = 6561`)
  - Semantic conditioning: `emb_text(text_ids) + norm(projector_semantic(llm_hidden))` + `emb_text(text_eos)` + `emb_text(audio_bos)`
  - Optional explicit speaker conditioning (`projector_spk` + `projector_spk_norm`)
  - KV-cached incremental decoding for both simplex (`/v1/audio/speech`, chat `modalities=["text","audio"]`)
    and stateful duplex chunks (`/v1/realtime`).
"""

from __future__ import annotations

import threading
from typing import Callable

import torch
import torch.nn.functional as F

from engine.models.minicpm_o.config import MiniCPMOTTSConfig


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (y * w.float()).to(x.dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [1, 1, T, D]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    return (x.float() * cos + rot.float() * sin).to(x.dtype)


class TTSKVCache:
    """Reusable per-session KV cache for `MiniCPMOTTSDecoder`."""

    def __init__(self, cfg: MiniCPMOTTSConfig, device: str, dtype: torch.dtype):
        self.cfg = cfg
        self.k = torch.zeros(
            cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.max_position_embeddings,
            cfg.head_dim, dtype=dtype, device=device,
        )
        self.v = torch.zeros_like(self.k)
        self.pos = 0

    def reset(self) -> None:
        self.pos = 0


class MiniCPMOTTSDecoder:
    """20-layer Llama causal speech-code decoder (`tts.*`)."""

    def __init__(self, cfg: MiniCPMOTTSConfig, tensors: dict[str, torch.Tensor],
                 device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self._lock = threading.Lock()
        self.t = {k: v.to(device=device, dtype=dtype).contiguous() for k, v in tensors.items()}

        # Fold weight_norm on tts.head_code.0 (original0 [V, 1], original1 [V, H]).
        if "tts.head_code.0.parametrizations.weight.original0" in self.t:
            g = self.t["tts.head_code.0.parametrizations.weight.original0"].float()
            v = self.t["tts.head_code.0.parametrizations.weight.original1"].float()
            w = g * (v / v.norm(dim=1, keepdim=True).clamp(min=1e-12))
            self._head_w = w.to(dtype).contiguous()
        elif "tts.head_code.0.weight" in self.t:
            self._head_w = self.t["tts.head_code.0.weight"]
        else:
            raise ValueError("missing tts.head_code.0 weights")

        self._emb_text = self.t["tts.emb_text.weight"]
        self._emb_code = self.t["tts.emb_code.0.weight"]

        # Precompute 1D RoPE tables in FP64 -> FP32 for exact phase up to max_position_embeddings.
        hd = cfg.head_dim
        inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
        pos = torch.arange(cfg.max_position_embeddings, dtype=torch.float64)
        ang = torch.outer(pos, inv)
        emb = torch.cat((ang, ang), dim=-1)
        self._cos = emb.cos().to(device=device, dtype=torch.float32)
        self._sin = emb.sin().to(device=device, dtype=torch.float32)

    @classmethod
    def from_index(cls, idx, device: str = "cuda",
                   dtype: torch.dtype = torch.bfloat16) -> "MiniCPMOTTSDecoder | None":
        if not idx.tts:
            return None
        from safetensors import safe_open
        by_file: dict[str, list[str]] = {}
        for k, info in idx.tts.items():
            by_file.setdefault(info.file, []).append(k)
        tensors: dict[str, torch.Tensor] = {}
        for fp, keys in sorted(by_file.items()):
            with safe_open(fp, framework="pt", device="cpu") as f:
                for k in keys:
                    tensors[k] = f.get_tensor(k)
        return cls(idx.cfg.tts_cfg, tensors, device=device, dtype=dtype)

    @property
    def nbytes(self) -> int:
        return sum(v.numel() * v.element_size() for v in self.t.values())

    def new_kv(self) -> TTSKVCache:
        return TTSKVCache(self.cfg, self.device, self.dtype)

    def build_cond_embeds(self, text_ids: list[int],
                          llm_hidden: torch.Tensor | None = None,
                          include_eos: bool = True,
                          include_bos: bool = True,
                          spk_hidden: torch.Tensor | None = None) -> torch.Tensor:
        """Build conditioning rows `[N_spk + N_cond, 768]` matching `otts_build_cond_embeds_spk`."""
        c = self.cfg
        ids = [i for i in text_ids if 0 <= i < c.num_text_tokens]
        suffix = []
        if include_eos:
            suffix.append(c.text_eos_token_id)
        if include_bos:
            suffix.append(c.audio_bos_token_id)
        all_ids = torch.tensor(ids + suffix, dtype=torch.long, device=self.device)
        emb = self._emb_text.index_select(0, all_ids).clone()
        if llm_hidden is not None and len(ids) > 0 and "tts.projector_semantic.linear1.weight" in self.t:
            h = llm_hidden[:len(ids)].to(device=self.device, dtype=self.dtype)
            h = F.relu(F.linear(h, self.t["tts.projector_semantic.linear1.weight"],
                                self.t["tts.projector_semantic.linear1.bias"]))
            h = F.linear(h, self.t["tts.projector_semantic.linear2.weight"],
                         self.t["tts.projector_semantic.linear2.bias"])
            if c.normalize_projected_hidden:
                if c.normalize_projected_hidden_type == "l2_norm":
                    h = F.normalize(h.float(), p=2, dim=-1, eps=1e-12).to(self.dtype)
                elif "tts.projector_semantic_norm.weight" in self.t:
                    h = F.layer_norm(h, (c.hidden_size,),
                                     self.t["tts.projector_semantic_norm.weight"],
                                     self.t["tts.projector_semantic_norm.bias"], 1e-4)
            emb[:len(ids)] = emb[:len(ids)] + h
        if spk_hidden is not None and spk_hidden.shape[0] > 0 and "tts.projector_spk.linear1.weight" in self.t:
            s = spk_hidden.to(device=self.device, dtype=self.dtype)
            s = F.relu(F.linear(s, self.t["tts.projector_spk.linear1.weight"],
                                self.t["tts.projector_spk.linear1.bias"]))
            s = F.linear(s, self.t["tts.projector_spk.linear2.weight"],
                         self.t["tts.projector_spk.linear2.bias"])
            if c.normalize_projected_hidden:
                if c.normalize_projected_hidden_type == "l2_norm":
                    s = F.normalize(s.float(), p=2, dim=-1, eps=1e-12).to(self.dtype)
                elif "tts.projector_spk_norm.weight" in self.t:
                    s = F.layer_norm(s, (c.hidden_size,),
                                     self.t["tts.projector_spk_norm.weight"],
                                     self.t["tts.projector_spk_norm.bias"], 1e-4)
            emb = torch.cat((s, emb), dim=0)
        return emb

    def _forward_rows(self, x: torch.Tensor, kv: TTSKVCache) -> torch.Tensor:
        """Run `[T, 768]` through the 20-layer Llama backbone, advancing `kv.pos`, returning last logits `[V]` fp32."""
        c = self.cfg
        T = x.shape[0]
        pos0 = kv.pos
        if pos0 + T > c.max_position_embeddings:
            raise RuntimeError(f"TTS KV overflow ({pos0 + T} > {c.max_position_embeddings})")
        nh, nkv, hd = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        cos = self._cos[pos0:pos0 + T].view(1, 1, T, hd)
        sin = self._sin[pos0:pos0 + T].view(1, 1, T, hd)
        scale = hd ** -0.5

        h = x.unsqueeze(0)  # [1, T, H]
        for li in range(c.num_hidden_layers):
            p = f"tts.model.layers.{li}"
            xn = _rms_norm(h, self.t[f"{p}.input_layernorm.weight"], c.rms_norm_eps)
            q = F.linear(xn, self.t[f"{p}.self_attn.q_proj.weight"]).view(1, T, nh, hd).transpose(1, 2)
            k = F.linear(xn, self.t[f"{p}.self_attn.k_proj.weight"]).view(1, T, nkv, hd).transpose(1, 2)
            v = F.linear(xn, self.t[f"{p}.self_attn.v_proj.weight"]).view(1, T, nkv, hd).transpose(1, 2)
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)
            kv.k[li, :, pos0:pos0 + T] = k[0]
            kv.v[li, :, pos0:pos0 + T] = v[0]
            k_all = kv.k[li, :, :pos0 + T].unsqueeze(0)
            v_all = kv.v[li, :, :pos0 + T].unsqueeze(0)
            if T == 1:
                o = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False, scale=scale)
            elif pos0 == 0:
                o = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True, scale=scale)
            else:
                from torch.nn.attention.bias import causal_lower_right
                o = F.scaled_dot_product_attention(q, k_all, v_all,
                                                   attn_mask=causal_lower_right(T, pos0 + T), scale=scale)
            o = o.transpose(1, 2).reshape(1, T, c.hidden_size)
            h = h + F.linear(o, self.t[f"{p}.self_attn.o_proj.weight"])
            xn2 = _rms_norm(h, self.t[f"{p}.post_attention_layernorm.weight"], c.rms_norm_eps)
            gate = F.linear(xn2, self.t[f"{p}.mlp.gate_proj.weight"])
            up = F.linear(xn2, self.t[f"{p}.mlp.up_proj.weight"])
            mlp = F.linear(F.silu(gate) * up, self.t[f"{p}.mlp.down_proj.weight"])
            h = h + mlp

        kv.pos = pos0 + T
        last = _rms_norm(h[0, -1:], self.t["tts.model.norm.weight"], c.rms_norm_eps)
        return F.linear(last, self._head_w).float()[0]

    @staticmethod
    def _sample_code(logits: torch.Tensor, prev_codes: list[int], eos_code: int, *,
                     mask_eos: bool = False, temperature: float = 0.8, top_p: float = 0.9,
                     top_k: int = 50, rep_pen: float = 1.05, greedy: bool = False,
                     gen: torch.Generator | None = None) -> int:
        lg = logits.clone()
        if mask_eos:
            lg[eos_code] = -float("inf")
        if rep_pen != 1.0 and prev_codes:
            win = set(prev_codes[-16:])
            for c_id in win:
                v = float(lg[c_id])
                lg[c_id] = v / rep_pen if v > 0 else v * rep_pen
        if greedy or temperature <= 1e-6:
            return int(torch.argmax(lg).item())
        # Stop immediately if EOS is top-1 argmax after minimum speech (matches TEngine e6116bb).
        if not mask_eos and int(torch.argmax(lg).item()) == eos_code:
            return eos_code
        lg = lg / float(temperature)
        if 0 < top_k < lg.numel():
            vals, _ = torch.topk(lg, top_k)
            lg = torch.where(lg < vals[-1], torch.full_like(lg, -float("inf")), lg)
        probs = torch.softmax(lg, dim=-1)
        if 0.0 < top_p < 1.0:
            s_probs, s_idx = torch.sort(probs, descending=True)
            csum = torch.cumsum(s_probs, dim=-1)
            keep = csum <= top_p
            keep[:min(3, keep.numel())] = True
            probs = torch.zeros_like(probs)
            probs.scatter_(0, s_idx[keep], s_probs[keep])
            probs = probs / probs.sum().clamp(min=1e-12)
        return int(torch.multinomial(probs, 1, generator=gen).item())

    @torch.no_grad()
    def generate_codes(self, text_ids: list[int], llm_hidden: torch.Tensor | None = None, *,
                       max_new_tokens: int = 500, min_new_tokens: int = 10,
                       temperature: float = 0.8, top_p: float = 0.9, top_k: int = 50,
                       rep_pen: float = 1.05, greedy: bool = False, seed: int | None = None,
                       kv: TTSKVCache | None = None,
                       cancel_event: threading.Event | None = None,
                       on_chunk: Callable[[list[int], bool], None] | None = None,
                       chunk_size: int = 25) -> list[int]:
        """Generate 25 Hz speech codes (`0..6560`, stopping on `EOS = 6561`)."""
        c = self.cfg
        eos = c.eos_code
        with self._lock:
            own_kv = kv is None
            if own_kv:
                kv = self.new_kv()
            cond = self.build_cond_embeds(text_ids, llm_hidden, include_eos=True, include_bos=True)
            gen = None
            if seed is not None:
                gen = torch.Generator(device=self.device)
                gen.manual_seed(int(seed))
            logits = self._forward_rows(cond, kv)
            codes: list[int] = []
            emitted = 0
            for step in range(max_new_tokens):
                if cancel_event is not None and cancel_event.is_set():
                    break
                cid = self._sample_code(
                    logits, codes, eos, mask_eos=(step < min_new_tokens),
                    temperature=temperature, top_p=top_p, top_k=top_k,
                    rep_pen=rep_pen, greedy=greedy, gen=gen,
                )
                if cid == eos:
                    break
                codes.append(cid)
                # Guard against degenerate single-code loops after long speech.
                if len(codes) >= 32 and len(set(codes[-24:])) == 1:
                    break
                if on_chunk is not None and (len(codes) - emitted) >= chunk_size:
                    on_chunk(codes[emitted:], False)
                    emitted = len(codes)
                if kv.pos + 1 >= c.max_position_embeddings:
                    break
                emb = self._emb_code[cid:cid + 1]
                logits = self._forward_rows(emb, kv)
            if on_chunk is not None and len(codes) > emitted:
                on_chunk(codes[emitted:], True)
            elif on_chunk is not None:
                on_chunk([], True)
            return codes

    @torch.no_grad()
    def duplex_chunk(self, kv: TTSKVCache, text_ids: list[int],
                     llm_hidden: torch.Tensor | None, final_chunk: bool, *,
                     cancel_event: threading.Event | None = None,
                     seed: int | None = None) -> list[int]:
        """Generate up to 25 speech codes for one 1-second duplex unit matching `otts_duplex_chunk`."""
        c = self.cfg
        eos = c.eos_code
        with self._lock:
            cond = self.build_cond_embeds(
                text_ids, llm_hidden, include_eos=final_chunk, include_bos=True,
            )
            if kv.pos + cond.shape[0] + 26 > c.max_position_embeddings:
                return []
            gen = None
            if seed is not None:
                gen = torch.Generator(device=self.device)
                gen.manual_seed(int(seed))
            min_codes = 26 if (kv.pos > 0 and not final_chunk) else 0
            logits = self._forward_rows(cond, kv)
            codes: list[int] = []
            for draw in range(26):
                if cancel_event is not None and cancel_event.is_set():
                    break
                cid = self._sample_code(
                    logits, codes, eos, mask_eos=(draw < min_codes),
                    temperature=0.8, top_p=0.95, top_k=0, rep_pen=1.05, greedy=False, gen=gen,
                )
                if cid == eos:
                    break
                if draw == 25:
                    # 26th draw is never fed back or emitted (matches otts_duplex_chunk).
                    break
                codes.append(cid)
                emb = self._emb_code[cid:cid + 1]
                logits = self._forward_rows(emb, kv)
            return codes
