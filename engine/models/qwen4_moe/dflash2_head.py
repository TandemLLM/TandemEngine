"""Causal DFlash2 block-diffusion drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`) for `MTPTreeDrafter`.

Supports:
  - 5-layer causal sliding-window (`window=2048`, `is_causal=True`) GQA block diffusion
    (`block_size=8`, 7 proposals/round, 16Q/2KV `head_dim=128`, `rope_theta=1e7`, plain RMSNorm)
  - Grouped 2-tap dynamic convolutions (`conv_kernel_size=2`, `conv_group_size=16`) wrapping
    both attention and MLP sublayers
  - Rank-256 top-16 bilinear candidate selector (`candidate_selector.{hidden_projection,
    predecessor_codebook, successor_codebook}`) over target `lm_head`
  - Target taps (`target_layer_ids=[19, 23, 27, 31, 35]`) contracted from 4-stream HC via
    `hc_contract(h, 4)` into `TapSink(ring=True)` — zero prefill overhead
  - Zero-copy Triton causal/non-causal GQA attention kernel (`_qwen4_dflash2_gqa_attn_kernel`)
    plus exact PyTorch CPU fallback
  - Single-lane CUDA graph capture and multi-lane packed drafting (`draft_meet.MEET`)
"""

from __future__ import annotations

import json
import os

import torch
import torch.nn.functional as F

from engine.drafters.dflash2 import (
    DFlash2Config,
    _Conv,
    _apply_rope,
    _rms,
    _rope_tables,
    _rotate_half,
    load_weights,
)
from engine.methods import draft_meet
from engine.methods.ops.tap import TapSink
from engine.settings import SETTINGS as _S

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception:  # noqa: BLE001
    _HAVE_TRITON = False

_RING_TAP_CAP = 8448
_PACK_GRAPHS = 24
_SHARED_DFLASH2: dict = {}


if _HAVE_TRITON:

    @triton.jit
    def _qwen4_dflash2_gqa_attn_kernel(
        Q, CK, CV, SLOTS, BK, BV, OK, OUT,
        s_qb, s_qg, s_qr, s_qt,
        s_ck_slot, s_ckg, s_ckw,
        s_cv_slot, s_cvg, s_cvw,
        s_bkb, s_bkg, s_bkt,
        s_bvb, s_bvg, s_bvt,
        s_okb, s_okt,
        s_ob, s_ot, s_oh,
        SCALE_LOG2,
        W: tl.constexpr, BLK: tl.constexpr, REP: tl.constexpr,
        D: tl.constexpr, BN: tl.constexpr, BBLK: tl.constexpr, CAUSAL: tl.constexpr,
    ):
        """Zero-copy causal/non-causal GQA attention for DFlash2 over sliding context ring + draft block."""
        b = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        slot_id = tl.load(SLOTS + b).to(tl.int64)

        BM: tl.constexpr = REP * BLK
        offs_m = tl.arange(0, BM)
        rep_idx = offs_m // BLK
        blk_idx = offs_m % BLK
        d_offs = tl.arange(0, D)

        q_ptrs = (
            Q + b * s_qb + g * s_qg
            + rep_idx[:, None] * s_qr + blk_idx[:, None] * s_qt
            + d_offs[None, :]
        )
        q_tile = tl.load(q_ptrs)

        m_i = tl.full([BM], -1e38, dtype=tl.float32)
        l_i = tl.zeros([BM], dtype=tl.float32)
        acc = tl.zeros([BM, D], dtype=tl.float32)

        ck_base = CK + slot_id * s_ck_slot + g * s_ckg
        cv_base = CV + slot_id * s_cv_slot + g * s_cvg
        ok_base = OK + b * s_okb

        offs_n0 = tl.arange(0, BN)
        for j0 in range(0, W, BN):
            offs_n = j0 + offs_n0
            ok_blk = tl.load(ok_base + blk_idx[:, None] * s_okt + offs_n[None, :], mask=offs_n[None, :] < W, other=0)
            if tl.max(ok_blk) != 0:
                valid = (ok_blk != 0) & (offs_n[None, :] < W)
                k_tile = tl.load(
                    ck_base + offs_n[None, :] * s_ckw + d_offs[:, None],
                    mask=offs_n[None, :] < W, other=0.0,
                )
                scores = tl.dot(q_tile, k_tile).to(tl.float32) * SCALE_LOG2
                scores = tl.where(valid, scores, float("-inf"))

                m_tile = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, m_tile)
                safe_m = tl.where(m_new > -1e30, m_new, 0.0)
                alpha = tl.where(m_i > -1e30, tl.exp2(m_i - safe_m), 0.0)
                p = tl.where(valid, tl.exp2(scores - safe_m[:, None]), 0.0)

                v_tile = tl.load(
                    cv_base + offs_n[:, None] * s_cvw + d_offs[None, :],
                    mask=offs_n[:, None] < W, other=0.0,
                )
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile).to(tl.float32)
                m_i = tl.where(m_new > -1e30, m_new, -1e38)

        # Block-internal tile: causal (`offs_b <= blk_idx`) when `CAUSAL=True`, else full block.
        offs_b = tl.arange(0, BBLK)
        in_blk = offs_b < BLK
        if CAUSAL:
            valid_b = in_blk[None, :] & (offs_b[None, :] <= blk_idx[:, None])
        else:
            valid_b = in_blk[None, :] & (blk_idx[:, None] >= 0)
        bk_tile = tl.load(
            BK + b * s_bkb + g * s_bkg + offs_b[None, :] * s_bkt + d_offs[:, None],
            mask=in_blk[None, :], other=0.0,
        )
        b_scores = tl.dot(q_tile, bk_tile).to(tl.float32) * SCALE_LOG2
        b_scores = tl.where(valid_b, b_scores, float("-inf"))
        m_tile = tl.max(b_scores, axis=1)
        m_new = tl.maximum(m_i, m_tile)
        alpha = tl.where(m_i > -1e30, tl.exp2(m_i - m_new), 0.0)
        p = tl.where(valid_b, tl.exp2(b_scores - m_new[:, None]), 0.0)
        bv_tile = tl.load(
            BV + b * s_bvb + g * s_bvg + offs_b[:, None] * s_bvt + d_offs[None, :],
            mask=in_blk[:, None], other=0.0,
        )
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(bv_tile.dtype), bv_tile).to(tl.float32)

        out_tile = (acc / l_i[:, None]).to(tl.bfloat16)
        h_idx = g * REP + rep_idx
        tl.store(
            OUT + b * s_ob + blk_idx[:, None] * s_ot + h_idx[:, None] * s_oh + d_offs[None, :],
            out_tile,
        )


def dflash2_gqa_attn(
    q: torch.Tensor,
    ck: torch.Tensor,
    cv: torch.Tensor,
    bk: torch.Tensor,
    bv: torch.Tensor,
    ctx_ok: torch.Tensor,
    *,
    is_causal: bool = True,
    slots: torch.Tensor | None = None,
) -> torch.Tensor:
    """Causal or non-causal DFlash2 GQA attention over context ring `[S_cap, nkv, W, D]` + block `[B, nkv, blk, D]`.

    `q`: `[B, nh, blk, D]`, `ctx_ok`: `[B, blk, W]` bool -> returns `[B * blk, nh * D]` in `q.dtype`.
    """
    B, nh, blk, D = q.shape
    nkv = ck.shape[1]
    W = ck.shape[2]
    rep = nh // nkv
    if _HAVE_TRITON and q.is_cuda and q.dtype == torch.bfloat16 and rep * blk >= 16 and D in (64, 128):
        if slots is None:
            slots = torch.arange(B, dtype=torch.int64, device=q.device)
        q5 = q.view(B, nkv, rep, blk, D)
        ok_u8 = ctx_ok.to(torch.uint8)
        out = torch.empty((B, blk, nh, D), dtype=torch.bfloat16, device=q.device)
        scale_log2 = (D ** -0.5) * 1.4426950408889634
        _qwen4_dflash2_gqa_attn_kernel[(B, nkv)](
            q5, ck, cv, slots, bk, bv, ok_u8, out,
            q5.stride(0), q5.stride(1), q5.stride(2), q5.stride(3),
            ck.stride(0), ck.stride(1), ck.stride(2),
            cv.stride(0), cv.stride(1), cv.stride(2),
            bk.stride(0), bk.stride(1), bk.stride(2),
            bv.stride(0), bv.stride(1), bv.stride(2),
            ok_u8.stride(0), ok_u8.stride(1),
            out.stride(0), out.stride(1), out.stride(2),
            scale_log2,
            W=W, BLK=blk, REP=rep, D=D, BN=64, BBLK=max(16, triton.next_power_of_2(blk)),
            CAUSAL=bool(is_causal),
            num_warps=4, num_stages=2,
        )
        return out.reshape(B * blk, nh * D)

    ck_b = ck if slots is None else ck.index_select(0, slots)
    cv_b = cv if slots is None else cv.index_select(0, slots)
    if is_causal:
        blk_mask = torch.tril(torch.ones((blk, blk), dtype=torch.bool, device=q.device)).unsqueeze(0).expand(B, -1, -1)
    else:
        blk_mask = torch.ones((B, blk, blk), dtype=torch.bool, device=q.device)
    m4 = torch.cat([ctx_ok, blk_mask], dim=2).unsqueeze(1)  # [B, 1, blk, W + blk]
    k_all = torch.cat([ck_b.to(q.dtype), bk.to(q.dtype)], dim=2)
    v_all = torch.cat([cv_b.to(q.dtype), bv.to(q.dtype)], dim=2)
    o = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=m4, enable_gqa=True)
    return o.transpose(1, 2).reshape(B * blk, nh * D)


class Qwen4DFlash2Config:
    """Validated DFlash2 configuration for Qwen4-35B-A3B (`is_causal=True`, sliding window, rank-256 selector)."""

    def __init__(self, raw: dict):
        c = DFlash2Config(raw)
        if not c.sliding_window:
            raise ValueError("Qwen4 DFlash2 requires sliding_window > 0")
        if not c.selector_rank or not c.selector_top_k:
            raise ValueError("Qwen4 DFlash2 requires candidate_selector (selector_rank & selector_top_k)")
        dc = raw.get("dflash_config") or {}
        self.hidden_size = int(c.hidden_size)
        self.num_hidden_layers = int(c.num_hidden_layers)
        self.num_attention_heads = int(c.num_attention_heads)
        self.num_key_value_heads = int(c.num_key_value_heads)
        self.head_dim = int(c.head_dim)
        self.intermediate_size = int(c.intermediate_size)
        self.rms_norm_eps = float(c.rms_norm_eps)
        self.rope_theta = float(c.rope_theta)
        self.vocab_size = int(c.vocab_size)
        self.block_size = int(c.block_size)
        self.mask_token_id = int(c.mask_token_id)
        self.target_layer_ids = [int(x) for x in c.target_layer_ids]
        self.conv_kernel_size = int(c.conv_kernel_size or 0)
        self.conv_group_size = int(c.conv_group_size or 0)
        self.selector_rank = int(c.selector_rank)
        self.selector_top_k = int(c.selector_top_k)
        self.window = int(c.sliding_window)
        self.is_causal = bool(raw.get("is_causal", True))
        self.output_multiplier = float(dc.get("output_multiplier", 1.0) or 1.0)
        softcap = dc.get("final_logit_softcapping", raw.get("final_logit_softcapping"))
        self.final_logit_softcapping = float(softcap) if softcap is not None else 0.0

    @property
    def slots(self) -> int:
        return self.block_size - 1

    @property
    def num_groups(self) -> int:
        return self.hidden_size // self.conv_group_size if self.conv_group_size else 0


class _FP8DraftLinear:
    """Optional SM121a per-channel FP8 linear wrapper for DFlash2 draft projections."""

    def __init__(self, w: torch.Tensor, silu_inter: bool = False):
        self.N, self.K = int(w.shape[0]), int(w.shape[1])
        self.silu_inter = bool(silu_inter)
        wf = w.float()
        self.scale = (wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 448.0).contiguous()
        q = (wf / self.scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        self.w_u8 = q.view(torch.uint8)
        self.w_fp8_t = q.t()
        self.scale_1d = self.scale.view(-1).contiguous()
        self.scale_t = self.scale.view(1, -1).contiguous()

    def call_prequant(self, x_fp8: torch.Tensor, s_fp8: torch.Tensor, silu_inter: bool | None = None) -> torch.Tensor:
        from engine.models.qwen4_moe import kernels as KQ
        si = self.silu_inter if silu_inter is None else bool(silu_inter)
        return KQ.fp8_mma_prequant(x_fp8, s_fp8, self.w_u8, self.scale_1d, f32=False, silu_inter=si)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x2 = x.reshape(-1, self.K).contiguous()
        out_n = (self.N // 2) if self.silu_inter else self.N
        if x2.is_cuda and x2.dtype == torch.bfloat16 and x2.shape[0] <= 64 and (self.K % 64) == 0:
            from engine.models.qwen4_moe import kernels as KQ
            if KQ.is_sm12x_cuda(x2.device):
                y = KQ.fp8_mma_linear_fast(x2, self.w_u8, self.scale_1d, f32=False, silu_inter=self.silu_inter, slot=1)
                return y.view(*x.shape[:-1], out_n)
            from tools.k_sm121_mma import fp8_mma_linear_rows_cuda
            y = fp8_mma_linear_rows_cuda(x2, self.w_u8, self.scale_1d, f32=False)
            if self.silu_inter:
                y = F.silu(y[:, 0::2]) * y[:, 1::2]
        elif x2.is_cuda and x2.dtype == torch.bfloat16:
            from tools.k_sm121_mma import quant_fp8_rows_cuda
            xf, sx = quant_fp8_rows_cuda(x2)
            y = torch._scaled_mm(xf, self.w_fp8_t, scale_a=sx, scale_b=self.scale_t, out_dtype=torch.bfloat16)
            if self.silu_inter:
                y = F.silu(y[:, 0::2]) * y[:, 1::2]
        else:
            wb = (self.w_u8.view(torch.float8_e4m3fn).float() * self.scale).to(x2.dtype)
            y = F.linear(x2, wb)
            if self.silu_inter:
                y = F.silu(y[:, 0::2]) * y[:, 1::2]
        return y.view(*x.shape[:-1], out_n)


class _NVFP4DraftLinear:
    """Block-16 NVFP4 linear for fast SM121a DFlash2 steps (`nvfp4_linear_ldg`, tiled > 64)."""

    def __init__(self, w: torch.Tensor):
        from tools.k_sm121_mma import quant_nvfp4_rows_cuda
        wc = w.contiguous().to(torch.bfloat16)
        self.N, self.K = int(wc.shape[0]), int(wc.shape[1])
        self.w_q, self.w_sf, self.w_rs = quant_nvfp4_rows_cuda(wc)
        self._fp8_fb: _FP8DraftLinear | None = _FP8DraftLinear(wc) if self.N <= 20000 else None

    def __call__(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        x2 = x.reshape(-1, self.K).contiguous().to(torch.bfloat16)
        M = int(x2.shape[0])
        if x2.is_cuda and M <= 64 and (self.K % 128) == 0:
            from engine.models.qwen4_moe import kernels as KQ
            if KQ.is_sm12x_cuda(x2.device):
                y = KQ.nvfp4_linear_ldg(x2, self.w_q, self.w_sf, self.w_rs, out=out)
                return y if out is not None else y.view(*x.shape[:-1], self.N)
            from tools.k_sm121_mma import nvfp4_linear_mma_rows_cuda
            y = nvfp4_linear_mma_rows_cuda(x2, self.w_q, self.w_sf, self.w_rs, out=out)
            return y if out is not None else y.view(*x.shape[:-1], self.N)
        if self._fp8_fb is not None:
            return self._fp8_fb(x)
        from engine.models.qwen4_moe import kernels as KQ
        parts = [KQ.nvfp4_linear_ldg(x2[i:i + 64], self.w_q, self.w_sf, self.w_rs) for i in range(0, M, 64)]
        return torch.cat(parts, dim=0).view(*x.shape[:-1], self.N)


def _make_draft_lin(w: torch.Tensor, mode: str, silu_inter: bool = False):
    if not w.is_cuda or w.dtype != torch.bfloat16 or mode == "bf16":
        wc = w.contiguous()
        if silu_inter:
            return lambda x, _w=wc: (lambda y: F.silu(y[..., 0::2]) * y[..., 1::2])(F.linear(x, _w))
        return lambda x, _w=wc: F.linear(x, _w)
    if mode == "nvfp4" and (not silu_inter) and (w.shape[1] % 128) == 0 and (w.shape[0] % 8) == 0:
        from tools.k_sm121_mma import is_sm12x_cuda
        if is_sm12x_cuda(w.device):
            return _NVFP4DraftLinear(w)
    if mode in ("fp8", "nvfp4") and (w.shape[1] % 64) == 0 and (w.shape[0] % 8) == 0:
        from tools.k_sm121_mma import is_sm12x_cuda
        if is_sm12x_cuda(w.device):
            return _FP8DraftLinear(w, silu_inter=silu_inter)
    wc = w.contiguous()
    return lambda x, _w=wc: F.linear(x, _w)


class Qwen4DFlash2Model:
    """Shared weights & forward math for `RadixArk/Qwen4-35B-A3B-Dflash2` (causal block diffusion + rank-256 selector)."""

    def __init__(
        self,
        cfg: Qwen4DFlash2Config,
        W: dict,
        embed: torch.Tensor,
        head_fn,
        *,
        proj_mode: str = "bf16",
    ):
        self.cfg = cfg
        self.W = W
        self.embed = embed
        self.head_fn = head_fn
        self.device = embed.device
        self.dtype = embed.dtype
        c = cfg

        self.sm12x = False
        if self.device.type == "cuda" and self.dtype == torch.bfloat16:
            from engine.models.qwen4_moe import kernels as KQ
            self.sm12x = KQ.is_sm12x_cuda(self.device)
        self._fast_layers = (
            self.sm12x
            and proj_mode == "fp8"
            and c.hidden_size == 2048
            and c.head_dim == 128
            and c.num_attention_heads == 16
            and c.num_key_value_heads == 2
            and c.conv_kernel_size == 2
            and c.conv_group_size == 16
        )

        def _wrap(w: torch.Tensor, silu_inter: bool = False):
            return _make_draft_lin(w, proj_mode, silu_inter=silu_inter)

        self.convs = []
        self.projs = []
        self.conv_fast = []
        for i in range(c.num_hidden_layers):
            p = f"layers.{i}"
            self.convs.append(
                None
                if not c.conv_kernel_size
                else (
                    _Conv(
                        W[f"{p}.attention_conv.base_kernel"],
                        W[f"{p}.attention_conv.kernel_projection.weight"],
                        c.conv_kernel_size,
                        c.num_groups,
                        c.conv_group_size,
                    ),
                    _Conv(
                        W[f"{p}.mlp_conv.base_kernel"],
                        W[f"{p}.mlp_conv.kernel_projection.weight"],
                        c.conv_kernel_size,
                        c.num_groups,
                        c.conv_group_size,
                    ),
                )
            )
            if self._fast_layers:
                self.conv_fast.append((
                    W[f"{p}.attention_conv.base_kernel"][0].contiguous(),
                    W[f"{p}.attention_conv.base_kernel"][1].contiguous(),
                    W[f"{p}.attention_conv.kernel_projection.weight"].contiguous(),
                    W[f"{p}.mlp_conv.base_kernel"][0].contiguous(),
                    W[f"{p}.mlp_conv.base_kernel"][1].contiguous(),
                    W[f"{p}.mlp_conv.kernel_projection.weight"].contiguous(),
                ))
            qkv_w = torch.cat([
                W[f"{p}.self_attn.q_proj.weight"],
                W[f"{p}.self_attn.k_proj.weight"],
                W[f"{p}.self_attn.v_proj.weight"],
            ], dim=0).contiguous()
            gw = W[f"{p}.mlp.gate_proj.weight"]
            uw = W[f"{p}.mlp.up_proj.weight"]
            if self._fast_layers:
                gu_w = torch.stack((gw, uw), dim=1).reshape(2 * gw.shape[0], gw.shape[1]).contiguous()
                gu_proj = _wrap(gu_w, silu_inter=True)
            else:
                gu_w = torch.cat([gw, uw], dim=0).contiguous()
                gu_proj = _wrap(gu_w)
            self.projs.append({
                "qkv": _wrap(qkv_w),
                "o": _wrap(W[f"{p}.self_attn.o_proj.weight"]),
                "gate_up": gu_proj,
                "down": _wrap(W[f"{p}.mlp.down_proj.weight"]),
            })

        kv_cat = torch.cat(
            [W[f"layers.{i}.self_attn.{x}_proj.weight"] for i in range(c.num_hidden_layers) for x in "kv"], dim=0
        ).contiguous()
        self.fc_lin = _wrap(W["fc.weight"])
        self.kv_lin = _wrap(kv_cat)
        self.knorm_w = torch.stack(
            [W[f"layers.{i}.self_attn.k_norm.weight"] for i in range(c.num_hidden_layers)], dim=0
        ).contiguous()
        self.sel_proj_w = W["candidate_selector.hidden_projection.weight"].contiguous()
        self.sel_pred = W["candidate_selector.predecessor_codebook"].contiguous()
        self.sel_succ = W["candidate_selector.successor_codebook"].contiguous()

        self._q_dim = c.num_attention_heads * c.head_dim
        self._kv_dim = c.num_key_value_heads * c.head_dim
        self._inter = c.intermediate_size
        self._kv_slab_cap = 16
        self._k_slab: torch.Tensor | None = None
        self._v_slab: torch.Tensor | None = None
        self._kv_next_slot = 0

    def alloc_kv_slot(self) -> tuple[int | None, torch.Tensor, torch.Tensor]:
        c = self.cfg
        if self.device.type == "cuda" and self._kv_next_slot < self._kv_slab_cap:
            if self._k_slab is None:
                self._k_slab = torch.zeros(
                    (c.num_hidden_layers, self._kv_slab_cap, c.num_key_value_heads, c.window, c.head_dim),
                    dtype=self.dtype, device=self.device,
                )
                self._v_slab = torch.zeros_like(self._k_slab)
            slot = self._kv_next_slot
            self._kv_next_slot += 1
            return slot, self._k_slab[:, slot], self._v_slab[:, slot]
        k = torch.zeros((c.num_hidden_layers, c.num_key_value_heads, c.window, c.head_dim), dtype=self.dtype, device=self.device)
        return None, k, torch.zeros_like(k)

    def context(self, taps: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project target taps `[n, num_taps, H]` -> `(g, K [L, nkv, n, D], V [L, nkv, n, D])`."""
        c, W = self.cfg, self.W
        n, L, eps = int(taps.shape[0]), c.num_hidden_layers, c.rms_norm_eps
        g = _rms(self.fc_lin(taps.reshape(n, -1)), W["hidden_norm.weight"], eps)
        kv = self.kv_lin(g).view(n, L, 2, c.num_key_value_heads, c.head_dim)
        k_raw = kv[:, :, 0].transpose(0, 1)  # [L, n, nkv, D]
        k_f = k_raw.float()
        keys = (k_f * torch.rsqrt(k_f.pow(2).mean(dim=-1, keepdim=True) + eps)).to(k_raw.dtype) * self.knorm_w[:, None, None, :]
        cos, sin = _rope_tables(positions, c.head_dim, c.rope_theta, g.dtype)
        keys = _apply_rope(keys.transpose(1, 2), cos, sin)
        return g, keys, kv[:, :, 1].permute(1, 2, 0, 3)

    def _run_layer(
        self,
        i: int,
        h: torch.Tensor,
        B: int,
        blk: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        ck: torch.Tensor,
        cv: torch.Tensor,
        ctx_ok: torch.Tensor,
        slots: torch.Tensor | None,
    ) -> torch.Tensor:
        c, W = self.cfg, self.W
        p = f"layers.{i}"
        pr = self.projs[i]
        eps = c.rms_norm_eps
        conv = self.convs[i]

        x = _rms(h, W[f"{p}.input_layernorm.weight"], eps)
        bpos = torch.arange(blk, device=h.device, dtype=torch.long).repeat(B) if conv is not None else None
        ak = None
        if conv is not None:
            x, ak = conv[0].prepare(x, bpos)
        qkv = pr["qkv"](x)
        q_raw, k_raw, v_raw = qkv.split((self._q_dim, self._kv_dim, self._kv_dim), dim=-1)
        q = _rms(q_raw.view(B, blk, c.num_attention_heads, c.head_dim), W[f"{p}.self_attn.q_norm.weight"], eps).transpose(1, 2)
        bk = _rms(k_raw.view(B, blk, c.num_key_value_heads, c.head_dim), W[f"{p}.self_attn.k_norm.weight"], eps).transpose(1, 2)
        bv = v_raw.view(B, blk, c.num_key_value_heads, c.head_dim).transpose(1, 2)
        q = q * cos + _rotate_half(q) * sin
        bk = bk * cos + _rotate_half(bk) * sin

        attn_out = dflash2_gqa_attn(q, ck, cv, bk, bv, ctx_ok, is_causal=c.is_causal, slots=slots)
        attn_out = pr["o"](attn_out)
        if ak is not None:
            attn_out = conv[0].finish(attn_out, ak, bpos)
        h = h + attn_out

        xm = _rms(h, W[f"{p}.post_attention_layernorm.weight"], eps)
        mk = None
        if conv is not None:
            xm, mk = conv[1].prepare(xm, bpos)
        gu = pr["gate_up"](xm)
        g_m, u_m = gu.split((self._inter, self._inter), dim=-1)
        mlp_out = pr["down"](F.silu(g_m) * u_m)
        if mk is not None:
            mlp_out = conv[1].finish(mlp_out, mk, bpos)
        return h + mlp_out

    def _transform_unary(self, logits: torch.Tensor) -> torch.Tensor:
        vals = logits.float()
        if self.cfg.output_multiplier != 1.0:
            vals = vals * self.cfg.output_multiplier
        if self.cfg.final_logit_softcapping > 0.0:
            sc = self.cfg.final_logit_softcapping
            vals = torch.tanh(vals / sc) * sc
        return vals

    def _select_greedy(self, anchors: torch.Tensor, hidden_slots: torch.Tensor) -> torch.Tensor:
        """Rank-256 top-16 candidate selector: `anchors [B]`, `hidden_slots [B, S, H]` -> `[B, S, 4]` fp32
        holding `(top1_id, p1, top2_id, p2)` per proposal slot."""
        c = self.cfg
        B, S, H = hidden_slots.shape
        K = c.selector_top_k
        if (
            self.sm12x
            and hidden_slots.is_cuda
            and hidden_slots.dtype == torch.bfloat16
            and K == 16
            and c.selector_rank == 256
            and H == 2048
            and B * S <= 64
        ):
            from engine.models.qwen4_moe import kernels as KQ
            ws = KQ.get_df2_ws(hidden_slots.device, B, S + 1, c.vocab_size)
            h_flat = hidden_slots.reshape(B * S, H).contiguous()
            if isinstance(self.head_fn, _NVFP4DraftLinear):
                logits = self.head_fn(h_flat, out=ws["logits"])
            else:
                logits = self.head_fn(h_flat)
            if logits.dtype == torch.bfloat16:
                h_proj = KQ.bf16_gemv_rows(h_flat, self.sel_proj_w, f32=False).view(B, S, c.selector_rank)
                return KQ.dflash2_topk16_select_greedy(
                    logits, anchors.long(), h_proj, self.sel_pred, self.sel_succ, ws,
                    B, S, c.output_multiplier, c.final_logit_softcapping,
                )

        raw_logits = self.head_fn(hidden_slots.reshape(B * S, H))
        vals_k, cand_ids = torch.topk(raw_logits, K, dim=-1)  # [B*S, K]
        cand_ids = cand_ids.view(B, S, K)
        unary = self._transform_unary(vals_k).view(B, S, K)  # [B, S, K] fp32

        # Score transitions: score[b, s, p, c] = unary[b, s, c] + <pred[b, s, p] * proj(h[b, s]), succ[b, s, c]>
        h_proj = F.linear(hidden_slots, self.sel_proj_w).float()  # [B, S, R]
        keys = self.sel_succ[cand_ids].float()  # [B, S, K, R]
        pred_ids = torch.cat(
            [anchors.view(B, 1, 1).expand(B, 1, K), cand_ids[:, :-1, :]], dim=1
        )  # [B, S, K]
        preds = self.sel_pred[pred_ids].float()  # [B, S, K, R]
        edge = torch.einsum("bspr,bscr->bspc", preds * h_proj.unsqueeze(2), keys)
        scores = unary.unsqueeze(2) + edge  # [B, S, K, K]

        # Greedy path walk from anchor (slot 0 uses p=0 since all K copies hold anchor).
        out = torch.empty((B, S, 4), dtype=torch.float32, device=hidden_slots.device)
        prev_idx = torch.zeros(B, dtype=torch.long, device=hidden_slots.device)
        b_ar = torch.arange(B, device=hidden_slots.device)
        for s in range(S):
            row_sc = scores[:, 0, 0, :] if s == 0 else scores[b_ar, s, prev_idx, :]  # [B, K]
            probs = torch.softmax(row_sc, dim=-1)
            top2_p, top2_i = torch.topk(probs, min(2, K), dim=-1)
            tok1 = cand_ids[b_ar, s, top2_i[:, 0]]
            tok2 = cand_ids[b_ar, s, top2_i[:, 1]] if K >= 2 else tok1
            p1 = top2_p[:, 0]
            p2 = top2_p[:, 1] if K >= 2 else torch.zeros_like(p1)
            out[:, s, 0] = tok1.float()
            out[:, s, 1] = p1
            out[:, s, 2] = tok2.float()
            out[:, s, 3] = p2
            prev_idx = top2_i[:, 0]
        return out

    @torch.no_grad()
    def draft_batch(
        self,
        anchors: torch.Tensor,
        starts: torch.Tensor,
        ck: torch.Tensor,
        cv: torch.Tensor,
        ctx_ok: torch.Tensor,
        slots: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Draft `B` blocks in one forward: `anchors [B]`, `starts [B]` -> `[B, block_size - 1, 4]` fp32."""
        c = self.cfg
        B, blk = int(anchors.shape[0]), c.block_size
        dev = anchors.device
        mask = torch.full((B, blk - 1), c.mask_token_id, dtype=torch.long, device=dev)
        blk_ids = torch.cat((anchors.view(B, 1).long(), mask), dim=1)  # [B, blk]
        h = self.embed.index_select(0, blk_ids.reshape(-1)).contiguous()  # [B * blk, H]

        pos = starts.view(B, 1).long() + torch.arange(blk, device=dev, dtype=torch.long).unsqueeze(0)  # [B, blk]
        cos_2d, sin_2d = _rope_tables(pos.reshape(-1), c.head_dim, c.rope_theta, h.dtype)

        if self._fast_layers and B * blk <= 64:
            from engine.models.qwen4_moe import kernels as KQ
            ws = KQ.get_df2_ws(dev, B, blk, c.vocab_size)
            W = self.W
            eps = c.rms_norm_eps
            x_norm = ws["x_norm"]
            h_tmp = ws["h_tmp"]
            y_fp8, s_fp8 = ws["y_fp8"], ws["s_fp8"]
            q_buf, bk_buf, bv_buf = ws["q"], ws["bk"], ws["bv"]
            KQ.dflash2_rms_2048(h, W["layers.0.input_layernorm.weight"], x_norm, eps)
            n_layers = c.num_hidden_layers
            for i in range(n_layers):
                p = f"layers.{i}"
                pr = self.projs[i]
                ab0, ab1, akp, mb0, mb1, mkp = self.conv_fast[i]
                coef_a = KQ.bf16_gemv_rows(x_norm, akp, f32=False)
                KQ.dflash2_conv_prep_fp8(x_norm, coef_a, ab0, y_fp8, s_fp8, blk)
                qkv = pr["qkv"].call_prequant(y_fp8, s_fp8)
                KQ.dflash2_qk_norm_rope(
                    qkv, W[f"{p}.self_attn.q_norm.weight"], W[f"{p}.self_attn.k_norm.weight"],
                    cos_2d, sin_2d, q_buf, bk_buf, bv_buf, B, blk, c.num_attention_heads, c.num_key_value_heads, eps,
                )
                attn_out = dflash2_gqa_attn(q_buf, ck[i], cv[i], bk_buf, bv_buf, ctx_ok, is_causal=c.is_causal, slots=slots)
                attn_out = pr["o"](attn_out)
                KQ.dflash2_conv_finish_add_rms(
                    attn_out, coef_a, ab1, h, W[f"{p}.post_attention_layernorm.weight"], h_tmp, x_norm, blk, eps,
                )
                coef_m = KQ.bf16_gemv_rows(x_norm, mkp, f32=False)
                KQ.dflash2_conv_prep_fp8(x_norm, coef_m, mb0, y_fp8, s_fp8, blk)
                mlp_act = pr["gate_up"].call_prequant(y_fp8, s_fp8, silu_inter=True)
                mlp_out = pr["down"](mlp_act)
                next_nw = W[f"layers.{i + 1}.input_layernorm.weight"] if (i + 1 < n_layers) else W["norm.weight"]
                KQ.dflash2_conv_finish_add_rms(mlp_out, coef_m, mb1, h_tmp, next_nw, h, x_norm, blk, eps)
            h_out = x_norm.view(B, blk, c.hidden_size)
            return self._select_greedy(anchors, h_out[:, 1:, :])

        cos = cos_2d.view(B, 1, blk, c.head_dim)
        sin = sin_2d.view(B, 1, blk, c.head_dim)
        for i in range(c.num_hidden_layers):
            h = self._run_layer(i, h, B, blk, cos, sin, ck[i], cv[i], ctx_ok, slots)
        h_out = _rms(h, self.W["norm.weight"], c.rms_norm_eps).view(B, blk, c.hidden_size)
        return self._select_greedy(anchors, h_out[:, 1:, :])


class _PackedDraftGraph:
    def __init__(self, heads: tuple):
        from engine import capture_lock
        self.heads = heads
        self.stream = capture_lock.lease_stream()
        self.graph: torch.cuda.CUDAGraph | None = None
        self.out: torch.Tensor | None = None
        dev = heads[0].m.device
        B = len(heads)
        self._slots = torch.tensor([h._kv_slot for h in heads], dtype=torch.int64, device=dev)
        self._anchors = torch.zeros(B, dtype=torch.long, device=dev)
        self._starts = torch.zeros(B, dtype=torch.long, device=dev)
        self._ok = torch.zeros((B, heads[0].m.cfg.block_size, heads[0].W), dtype=torch.bool, device=dev)

    def stage(self) -> None:
        for b, h in enumerate(self.heads):
            self._anchors[b:b + 1].copy_(h._d["i"][:1])
            self._starts[b:b + 1].copy_(h._d["i"][1:2])
            self._ok[b].copy_(h._d["ok"])

    def capture(self) -> None:
        from engine import capture_lock
        m = self.heads[0].m
        self.stage()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(2):
                m.draft_batch(self._anchors, self._starts, m._k_slab, m._v_slab, self._ok, self._slots)
        torch.cuda.current_stream().wait_stream(self.stream)
        self.graph = torch.cuda.CUDAGraph()
        with capture_lock.LOCK, torch.cuda.graph(self.graph, stream=self.stream):
            self.out = m.draft_batch(self._anchors, self._starts, m._k_slab, m._v_slab, self._ok, self._slots)
        torch.cuda.synchronize()

    def release(self) -> None:
        from engine import capture_lock
        if self.graph is not None:
            self.graph.reset()
            self.graph = None
            capture_lock.give_back(self.stream)


class Qwen4DFlash2Head:
    """Per-slot DFlash2 draft head implementing the `MTPTreeDrafter` head protocol."""

    ignores_streams = True

    def __init__(self, srv, model: Qwen4DFlash2Model, tap_keys: tuple[int, ...], graph: bool = True):
        self.srv = srv
        self.m = model
        self.tap_keys = tuple(int(k) for k in tap_keys)
        tree_mode = (_S.get("QWEN4_DFLASH2_TREE", "auto") or "auto").strip().lower()
        self._tree_on = tree_mode not in ("0", "off", "false", "chain")
        c = model.cfg
        self.depth = c.slots
        self.max_width = c.block_size
        self.W = c.window
        dev = model.device
        pin = dev.type == "cuda"
        self._kv_slot, self.k, self.v = model.alloc_kv_slot()
        self.tag = torch.full((self.W,), -1, dtype=torch.long, device=dev)
        self._blk_ar = torch.arange(c.block_size, dtype=torch.long, device=dev)[:, None]
        self.fed = 0
        self.gen = None
        self.st = type("Qwen4DFlash2State", (), {"length": 0})()
        self.captures = 0
        self._out: torch.Tensor | None = None
        self._n = 0
        self._pend: tuple[int, int] | None = None
        self.stats = {"drafts": 0, "context_rows": 0}

        self._slot_t = (
            torch.tensor([self._kv_slot], dtype=torch.int64, device=dev)
            if self._kv_slot is not None else None
        )
        self._h = {
            "i": torch.zeros(2, dtype=torch.long, pin_memory=pin),
        }
        self._d = {
            "i": torch.zeros(2, dtype=torch.long, device=dev),
            "ok": torch.zeros((c.block_size, self.W), dtype=torch.bool, device=dev),
        }
        self._copied = torch.cuda.Event() if pin else None
        self.graph = None if not (graph and pin) else False
        self._gout: torch.Tensor | None = None

    @property
    def fn(self):
        return self.srv.fn

    def reset(self) -> None:
        self.st.length = 0
        self.tag.fill_(-1)
        self.fed = 0
        self.gen = None
        cut = getattr(self, "_cut_ref", None)
        if cut is not None and not getattr(cut, "frozen", False):
            # Do not let a prior low-acceptance prose turn leave short/medium-context
            # StairCut.skip() latched (PROBE up to 256) across a fresh request (e.g. code
            # after sampled prose).
            for cls in list(cut.spec.keys()):
                if cls <= 2048:
                    plain = cut.plain_ms(cls)
                    if plain is not None and cut.spec[cls] > plain:
                        prior = cut.prices.prior(1, "spec", cls)
                        m = cut.rounds.get(cls)
                        if prior is not None and m is not None and m[1] > 0:
                            m[0] = 0.5 * m[0] + 0.5 * prior * m[1]
                            if m[0] / m[1] > plain:
                                m[0] = min(prior, plain) * m[1]
                            cut.spec[cls] = m[0] / m[1]
                        elif prior is not None and prior <= plain:
                            cut.spec[cls] = prior
                        cut.skipped.pop(cls, None)
                        cut.probe.pop(cls, None)
                        cut.plain_turns.pop(cls, None)

    def prime(self, rows, nexts) -> None:
        self.st.length += len(nexts)

    def views(self) -> list:
        return []

    def resume(self, n: int) -> None:
        self.st.length = int(n)
        if int(n) < self.fed:
            self.tag[self.tag >= int(n)] = -1
            self.fed = int(n)

    def capture_all(self) -> None:
        pass

    def _read_taps(self, a: int, b: int) -> torch.Tensor | None:
        sink = getattr(self.srv.st, "taps", None)
        if sink is None or b <= a:
            return None
        parts = [sink.get_range(k, a, b) for k in self.tap_keys]
        return torch.stack(parts, dim=1)  # [n, num_taps, H]

    @torch.no_grad()
    def feed(self, n: int) -> None:
        """Bring context ring KV up to position `n - 1` lazily from `srv.st.taps`."""
        sink = getattr(self.srv.st, "taps", None)
        if sink is None:
            return
        if self.gen != sink.gen or n < self.fed:
            self.tag.fill_(-1)
            self.fed = 0
            self.gen = sink.gen
        lo = max(self.fed, n - self.W, 0)
        if lo >= n:
            return
        taps = self._read_taps(lo, n)
        if taps is None or taps.shape[0] == 0:
            return
        pos = torch.arange(lo, n, dtype=torch.long, device=self.m.device)
        _, keys, vals = self.m.context(taps, pos)
        slots = pos % self.W
        self.k.index_copy_(2, slots, keys)
        self.v.index_copy_(2, slots, vals)
        self.tag.index_copy_(0, slots, pos)
        self.fed = n
        self.stats["context_rows"] += int(n - lo)

    def _stage(self, anchor: int, n: int) -> None:
        tag = self.tag
        ok = (tag >= max(n - self.W + 1, 0)) & (tag < n)
        pos = self._blk_ar + int(n)
        self._d["ok"].copy_(ok[None, :] & ((pos - tag[None, :]) < self.W))
        if self._copied is not None:
            self._copied.synchronize()
        self._h["i"][0] = int(anchor)
        self._h["i"][1] = int(n)
        self._d["i"].copy_(self._h["i"], non_blocking=True)
        if self._copied is not None:
            self._copied.record()
        self.stats["drafts"] += 1

    def _draft_once(self) -> torch.Tensor:
        d = self._d
        if self._slot_t is not None and self.m._k_slab is not None:
            sl = self._slot_t
            ck, cv = self.m._k_slab, self.m._v_slab
        else:
            sl = None
            ck, cv = self.k.unsqueeze(1), self.v.unsqueeze(1)
        return self.m.draft_batch(d["i"][:1], d["i"][1:2], ck, cv, d["ok"].unsqueeze(0), sl)[0]

    def _capture(self) -> None:
        from engine import capture_lock
        # SPD-223: lease a dedicated capture stream so evicting another graph's pool never frees this stream's cuBLAS workspace.
        s = self._stream = getattr(self, "_stream", None) or capture_lock.lease_stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._draft_once()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with capture_lock.LOCK, torch.cuda.graph(g, stream=s):
            self._gout = self._draft_once()
        torch.cuda.synchronize()
        self.graph = g
        self.captures += 1

    @torch.no_grad()
    def draft_at(self, anchor: int, n: int) -> torch.Tensor:
        self.feed(n)
        self._stage(anchor, n)
        if self.graph is None:
            return self._draft_once()
        if self.graph is False:
            self._capture()
        self.graph.replay()
        return self._gout

    @torch.no_grad()
    def launch(self, rows, nexts: list[int]) -> None:
        self._n = len(nexts)
        if draft_meet.MEET is not None and draft_meet.MEET(self):
            self._pend = (int(nexts[-1]), int(self.srv.kv.length))
            return
        self._out = self.draft_at(int(nexts[-1]), int(self.srv.kv.length))

    def read(self) -> tuple[list, list]:
        self.st.length += self._n
        out = self._out.tolist()
        if not self._tree_on:
            return [[int(r[0])] for r in out], [[r[1]] for r in out]
        return [[int(r[0]), int(r[2])] for r in out], [[r[1], r[3]] for r in out]

    @staticmethod
    @torch.no_grad()
    def run_packed(heads: list) -> None:
        m = heads[0].m
        # Batched context feed across all active lanes in ONE `m.context()` forward!
        taps_list = []
        pos_list = []
        slices = []
        off = 0
        for h in heads:
            anchor, n = h._pend
            sink = getattr(h.srv.st, "taps", None)
            if sink is not None:
                if h.gen != sink.gen or n < h.fed:
                    h.tag.fill_(-1)
                    h.fed = 0
                    h.gen = sink.gen
                lo = max(h.fed, n - h.W, 0)
                if lo < n:
                    t = h._read_taps(lo, n)
                    if t is not None and t.shape[0] > 0:
                        cnt = int(t.shape[0])
                        taps_list.append(t)
                        pos_list.append(torch.arange(lo, n, dtype=torch.long, device=m.device))
                        slices.append((h, off, off + cnt, lo, n))
                        off += cnt
        if taps_list:
            taps_all = taps_list[0] if len(taps_list) == 1 else torch.cat(taps_list, dim=0)
            pos_all = pos_list[0] if len(pos_list) == 1 else torch.cat(pos_list, dim=0)
            _, keys_all, vals_all = m.context(taps_all, pos_all)
            for h, a, b, lo, n in slices:
                p_h = pos_all[a:b]
                sl_h = p_h % h.W
                h.k.index_copy_(2, sl_h, keys_all[:, :, a:b])
                h.v.index_copy_(2, sl_h, vals_all[:, :, a:b])
                h.tag.index_copy_(0, sl_h, p_h)
                h.fed = n
                h.stats["context_rows"] += int(n - lo)
        for h in heads:
            anchor, n = h._pend
            h._stage(anchor, n)
        if m.device.type != "cuda" or any(h._kv_slot is None for h in heads):
            for h in heads:
                h._out = h._draft_once()
            return
        reg = m.__dict__.setdefault("_packed", {})
        key = tuple(id(h) for h in heads)
        g = reg.pop(key, None)
        if g is None:
            g = _PackedDraftGraph(tuple(heads))
            g.capture()
            for h in heads:
                h.captures += 1
        else:
            g.stage()
        reg[key] = g
        while len(reg) > _PACK_GRAPHS:
            reg.pop(next(iter(reg))).release()
        g.graph.replay()
        for b, h in enumerate(heads):
            h._out = g.out[b]


def _attach_taps(srv, tap_keys: tuple[int, ...], hidden: int, device, dtype: torch.dtype) -> None:
    srv.st.taps = TapSink(tap_keys, cap=_RING_TAP_CAP, hidden=hidden, device=device, dtype=dtype, ring=True)
    # Drop any graphs captured before `st.taps` was attached (e.g. load-time self_check) so replays write taps.
    gc = getattr(srv, "gc", None)
    if gc is not None and hasattr(gc, "drop"):
        gc.drop()


def build_dflash2_head(srv, cfg, loaded, path: str, log=print) -> tuple[str, Qwen4DFlash2Head]:
    """Build or reuse shared Qwen4 DFlash2 weights and attach a per-slot `Qwen4DFlash2Head`."""
    embed = loaded.W["embed_tokens.weight"]
    dev = str(embed.device)
    dt = embed.dtype
    proj_mode = (_S.get("QWEN4_DFLASH2_PROJ", "bf16") or "bf16").strip().lower()
    head_mode = (_S.get("QWEN4_DFLASH2_HEAD", "bf16") or "bf16").strip().lower()
    if not dev.startswith("cuda"):
        proj_mode = "bf16"
        head_mode = "bf16"

    cache_key = (os.path.abspath(path), dev, proj_mode, head_mode, id(loaded))
    cached = _SHARED_DFLASH2.get(cache_key)
    if cached is None:
        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            raw = json.load(f)
        if "DFlash2DraftModel" not in (raw.get("architectures") or []):
            raise ValueError(f"{path}: not a DFlash2 draft ({raw.get('architectures')})")
        dcfg = Qwen4DFlash2Config(raw)
        if dcfg.hidden_size != cfg.hidden_size:
            raise ValueError(f"DFlash2 hidden {dcfg.hidden_size} != target {cfg.hidden_size}")
        if dcfg.vocab_size != cfg.vocab_size:
            raise ValueError(f"DFlash2 vocab {dcfg.vocab_size} != target {cfg.vocab_size}")
        Wb = load_weights(path, dev)
        lm_w = loaded.W["lm_head.weight"]
        lm_t = lm_w if torch.is_tensor(lm_w) else lm_w.dequant(dt)
        head_fn = _make_draft_lin(lm_t, head_mode)
        model = Qwen4DFlash2Model(dcfg, Wb, embed, head_fn, proj_mode=proj_mode)
        tap_keys = tuple(int(k) for k in dcfg.target_layer_ids)
        if log:
            log(
                f"[dflash2] Qwen4 {path}: {dcfg.num_hidden_layers}L causal={dcfg.is_causal}, "
                f"block={dcfg.block_size}, window={dcfg.window}, taps={list(tap_keys)}, "
                f"proj={proj_mode}, head={head_mode}"
            )
        cached = (model, tap_keys)
        _SHARED_DFLASH2[cache_key] = cached

    model, tap_keys = cached
    _attach_taps(srv, tap_keys, cfg.hidden_size, embed.device, dt)
    graph_on = dev.startswith("cuda") and _S.get("QWEN4_GRAPHS", "1") == "1"
    head = Qwen4DFlash2Head(srv, model, tap_keys, graph=graph_on)
    return "dflash2", head
