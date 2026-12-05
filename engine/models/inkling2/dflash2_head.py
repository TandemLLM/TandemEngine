"""Inkling 2 DFlash2 block-diffusion drafter (`incoai/Inkling-2-Mini-DFlash2`) for `MTPTreeDrafter`.

Supports:
- 5-layer non-causal sliding-window (`window=2048`) block diffusion (`block_size=8`, 7 draft tokens/round)
- Grouped 2-tap dynamic convolutions (`conv_kernel_size=2`, `conv_group_size=16`)
- Rank-256 top-16 candidate path selector with `selector_softcap_mode == "after_correction"` (`30.0 * tanh(s / 30.0)`)
- Target taps `[5, 23, 41, 48]` read lazily from `srv.st.taps` (`TapSink(ring=True)`) — zero prefill overhead
- Zero-copy Triton GQA block-diffusion attention (`_dflash2_attn_kernel`) skipping empty ring tiles in 1 cycle
- Fused QKV and Gate/Up projections accelerated by Blackwell SM121 `flashinfer.mm_fp4` (with clean W4A16/BF16 fallback)
- Single-lane CUDA graph capture and multi-lane `_PackedGraph` capture across concurrent slots (`draft_meet.MEET`)
"""

from __future__ import annotations

import json
import math
import os

import torch
import torch.nn.functional as F

from engine.drafters.dflash2 import (
    DFlash2Config,
    _Conv,
    _apply_rope,
    _lin,
    _rms,
    _rope_tables,
    load_weights,
    quantise_projections,
)
from engine.drafters.lilicorr import LiLiCorrHead, LiLiCorrModel, PACK, PACK_GRAPHS, _PackedGraph
from engine.methods import draft_meet
from engine.methods.ops.tap import TapSink
from engine.settings import SETTINGS as _S

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception:  # noqa: BLE001
    _HAVE_TRITON = False

try:
    import flashinfer as _flashinfer
    _HAVE_FLASHINFER_FP4 = hasattr(_flashinfer, "mm_fp4") and hasattr(_flashinfer, "fp4_quantize")
except Exception:  # noqa: BLE001
    _flashinfer = None
    _HAVE_FLASHINFER_FP4 = False

_RING_TAP_CAP = 8448
_FP4_MAX = 448.0 * 6.0

_TREE_SPECS: dict[str, tuple[tuple[int, int], ...]] = {
    "chain4": ((0, 0), (1, 1), (2, 2)),
    "tree4_2_1": ((0, 0), (1, 1), (0, 0)),
    "chain5": ((0, 0), (1, 1), (2, 2), (3, 3)),
    "tree5_3_1": ((0, 0), (1, 1), (2, 2), (0, 0)),
    "chain6": ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4)),
    "tree6_4_1": ((0, 0), (1, 1), (2, 2), (3, 3), (0, 0)),
    "tree6_3_2": ((0, 0), (1, 1), (2, 2), (0, 0), (4, 1)),
    "tree6_3_1_1": ((0, 0), (1, 1), (2, 2), (0, 0), (1, 1)),
    "chain7": ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5)),
    "tree7_5_1": ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (0, 0)),
    "tree7_4_2": ((0, 0), (1, 1), (2, 2), (3, 3), (0, 0), (5, 1)),
    "tree7_4_1_1": ((0, 0), (1, 1), (2, 2), (3, 3), (0, 0), (1, 1)),
    "chain8": ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6)),
    "tree8_6_1": ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (0, 0)),
    "tree8_5_1_1": ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (0, 0), (1, 1)),
    "tree8_5_2": ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (0, 0), (6, 1)),
    "tree8_4_3": ((0, 0), (1, 1), (2, 2), (3, 3), (0, 0), (5, 1), (6, 2)),
    "tree8_4_2_1": ((0, 0), (1, 1), (2, 2), (3, 3), (0, 0), (5, 1), (1, 1)),
    "tree10_5_3_1": ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (0, 0), (6, 1), (7, 2), (1, 1)),
    "tree10_7_2": ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (0, 0), (8, 1)),
    "tree12_6_3_1_1": ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (0, 0), (7, 1), (8, 2), (0, 0), (1, 1)),
    "tree12_7_3_1": ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (0, 0), (8, 1), (9, 2), (1, 1)),
    "tree12_7_2_1_1": ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (0, 0), (8, 1), (0, 0), (1, 1)),
    "tree16_6_4_2_2_1": ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (0, 0), (7, 1), (8, 2), (9, 3), (0, 0), (11, 1), (1, 1), (13, 2), (2, 2)),
    "tree16_7_4_2_1_1": ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (0, 0), (8, 1), (9, 2), (10, 3), (0, 0), tuple([12, 1]), (1, 1), (2, 2)),
    "tree16_7_3_2_2_1": ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (0, 0), (8, 1), (9, 2), (0, 0), (11, 1), (1, 1), (13, 2), (2, 2)),
}

_TREE_DEV_CACHE: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor, list[int], list[int]]] = {}


def _spec_name_for_lanes(lanes: int) -> str:
    raw = (_S.get("INKLING2_DFLASH2_TREE") or "auto").strip()
    if raw in _TREE_SPECS:
        return raw
    if ":" in raw:
        # Format: "1:tree8_6_1,2:tree6_4_1,4:tree6_4_1,8:tree5_3_1" (pick smallest threshold >= lanes)
        pairs: list[tuple[int, str]] = []
        for item in raw.split(","):
            if ":" in item:
                k_s, v_s = item.split(":", 1)
                v_s = v_s.strip()
                if v_s in _TREE_SPECS:
                    pairs.append((int(k_s.strip()), v_s))
        if pairs:
            pairs.sort()
            for thr, name in pairs:
                if lanes <= thr:
                    return name
            return pairs[-1][1]
    # Auto schedule tuned for Inkling-2-Mini DFlash2 on GB10 (balancing MoE batch cliffs and depth-1 branching):
    if lanes <= 1:
        return "tree6_4_1"
    if lanes <= 4:
        return "chain4"
    return "tree7_4_1_1"


def _spec_slots_for_lanes(lanes: int) -> int:
    edges = _TREE_SPECS[_spec_name_for_lanes(lanes)]
    return max(int(s) for _, s in edges) + 1


def _tree_spec_tensors(name: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, list[int], list[int]]:
    key = (name, str(device))
    got = _TREE_DEV_CACHE.get(key)
    if got is None:
        edges = _TREE_SPECS[name]
        pars = [int(p) for p, _ in edges]
        slots = [int(s) for _, s in edges]
        got = (
            torch.tensor(pars, dtype=torch.int32, device=device),
            torch.tensor(slots, dtype=torch.int32, device=device),
            pars,
            slots,
        )
        _TREE_DEV_CACHE[key] = got
    return got


if _HAVE_TRITON:

    @triton.jit
    def _dflash2_gqa_attn_kernel(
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
        D: tl.constexpr, BN: tl.constexpr, BBLK: tl.constexpr,
    ):
        """Zero-copy non-causal GQA attention for DFlash2: folds (REP, BLK) into BM=32 rows on Tensor Cores.

        Q: [B, G, REP, BLK, D]; CK/CV: [S_cap, G, W, D] slab indexed by SLOTS[b]; BK/BV: [B, G, BLK, D];
        OK: [B, BLK, W] uint8/bool. OUT: [B, BLK, G*REP, D].
        """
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
        q_tile = tl.load(q_ptrs)  # [BM, D] bf16

        m_i = tl.full([BM], -1e38, dtype=tl.float32)
        l_i = tl.zeros([BM], dtype=tl.float32)
        acc = tl.zeros([BM, D], dtype=tl.float32)

        ck_base = CK + slot_id * s_ck_slot + g * s_ckg
        cv_base = CV + slot_id * s_cv_slot + g * s_cvg
        ok_base = OK + b * s_okb

        offs_n0 = tl.arange(0, BN)
        for j0 in range(0, W, BN):
            offs_n = j0 + offs_n0
            # Check row-0..BLK-1 visibility in this BN tile before touching K/V memory.
            ok_blk = tl.load(ok_base + blk_idx[:, None] * s_okt + offs_n[None, :], mask=offs_n[None, :] < W, other=0)
            if tl.max(ok_blk) != 0:
                valid = (ok_blk != 0) & (offs_n[None, :] < W)
                k_tile = tl.load(
                    ck_base + offs_n[None, :] * s_ckw + d_offs[:, None],
                    mask=offs_n[None, :] < W, other=0.0,
                )  # [D, BN] bf16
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
                )  # [BN, D] bf16
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile).to(tl.float32)
                m_i = tl.where(m_new > -1e30, m_new, -1e38)

        # Final non-causal block-internal tile: BK/BV [BLK, D] padded to BBLK (>=16) for tl.dot
        offs_b = tl.arange(0, BBLK)
        valid_b = offs_b < BLK
        bk_tile = tl.load(
            BK + b * s_bkb + g * s_bkg + offs_b[None, :] * s_bkt + d_offs[:, None],
            mask=valid_b[None, :], other=0.0,
        )  # [D, BBLK]
        b_scores = tl.dot(q_tile, bk_tile).to(tl.float32) * SCALE_LOG2
        b_scores = tl.where(valid_b[None, :], b_scores, float("-inf"))
        m_tile = tl.max(b_scores, axis=1)
        m_new = tl.maximum(m_i, m_tile)
        alpha = tl.where(m_i > -1e30, tl.exp2(m_i - m_new), 0.0)
        p = tl.where(valid_b[None, :], tl.exp2(b_scores - m_new[:, None]), 0.0)
        bv_tile = tl.load(
            BV + b * s_bvb + g * s_bvg + offs_b[:, None] * s_bvt + d_offs[None, :],
            mask=valid_b[:, None], other=0.0,
        )  # [BBLK, D]
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(bv_tile.dtype), bv_tile).to(tl.float32)

        out_tile = (acc / l_i[:, None]).to(tl.bfloat16)
        h_idx = g * REP + rep_idx
        tl.store(
            OUT + b * s_ob + blk_idx[:, None] * s_ot + h_idx[:, None] * s_oh + d_offs[None, :],
            out_tile,
        )


def _dflash2_gqa_attn(
    q: torch.Tensor,
    ck: torch.Tensor,
    cv: torch.Tensor,
    bk: torch.Tensor,
    bv: torch.Tensor,
    ctx_ok: torch.Tensor,
    slots: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fast Triton non-causal GQA attention with zero KV concatenation or multi-lane stacking.

    q: [B, nh, blk, D], ck/cv: [S_cap, nkv, W, D], bk/bv: [B, nkv, blk, D], ctx_ok: [B, blk, W] bool,
    slots: optional [B] int64 indices into ck/cv dim 0 (defaults to arange(B)).
    Returns [B * blk, nh * D] in q.dtype.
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
        _dflash2_gqa_attn_kernel[(B, nkv)](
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
            num_warps=4, num_stages=2,
        )
        return out.reshape(B * blk, nh * D)
    # Fallback PyTorch BF16 GQA SDPA
    ck_b = ck if slots is None else ck.index_select(0, slots)
    cv_b = cv if slots is None else cv.index_select(0, slots)
    ones = torch.ones((B, blk, blk), dtype=torch.bool, device=q.device)
    m4 = torch.cat([ctx_ok, ones], dim=2).unsqueeze(1)
    k_all = torch.cat([ck_b.to(q.dtype), bk.to(q.dtype)], dim=2)
    v_all = torch.cat([cv_b.to(q.dtype), bv.to(q.dtype)], dim=2)
    o = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=m4, enable_gqa=True)
    return o.transpose(1, 2).reshape(B * blk, nh * D)


class _FlashInferFP4Linear:
    """Blackwell SM121 NVFP4 linear using `flashinfer.mm_fp4` with dynamic per-tensor activation quantization."""

    def __init__(self, w_bf16: torch.Tensor, backend: str = "b12x"):
        N, K = int(w_bf16.shape[0]), int(w_bf16.shape[1])
        self.N_orig = N
        self.K = K
        Np = ((N + 127) // 128) * 128
        self.N_pad = Np
        self.backend = backend
        if Np != N:
            w_pad = torch.zeros((Np, K), dtype=torch.bfloat16, device=w_bf16.device)
            w_pad[:N].copy_(w_bf16)
        else:
            w_pad = w_bf16.contiguous().to(torch.bfloat16)
        amax = w_pad.abs().amax().float().clamp(min=1e-12)
        self.gs_b = (_FP4_MAX / amax).reshape(1).contiguous()
        self.inv_gs_b = (1.0 / self.gs_b).contiguous()
        wb, wsf = _flashinfer.fp4_quantize(w_pad, self.gs_b, sf_vec_size=16, is_sf_swizzled_layout=True)
        self.wb_t = wb.t()
        self.wsf_t = wsf.t()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x2 = x.reshape(-1, self.K).contiguous()
        if x2.dtype != torch.bfloat16:
            x2 = x2.to(torch.bfloat16)
        amax_a = x2.abs().amax().float().clamp(min=1e-12)
        gs_a = (_FP4_MAX / amax_a).reshape(1)
        alpha = self.inv_gs_b / gs_a
        xa, xsf = _flashinfer.fp4_quantize(x2, gs_a, sf_vec_size=16, is_sf_swizzled_layout=True)
        y = _flashinfer.mm_fp4(xa, self.wb_t, xsf, self.wsf_t, alpha, torch.bfloat16, backend=self.backend)
        if self.N_pad != self.N_orig:
            y = y[:, :self.N_orig]
        return y.view(*x.shape[:-1], self.N_orig)


def _use_flashinfer_sm12x(dev: str) -> bool:
    if not _HAVE_FLASHINFER_FP4 or not str(dev).startswith("cuda"):
        return False
    try:
        from tools import gpu as _gpu
        cap = _gpu.capability(dev)
        return cap is not None and cap[0] >= 12
    except Exception:  # noqa: BLE001
        return False


class _InklingDFlash2Config:
    """Adapter exposing `DFlash2Config` fields expected by `LiLiCorrModel` / `LiLiCorrHead`."""

    def __init__(self, c: DFlash2Config, raw: dict):
        if c.is_causal or not c.sliding_window or any(t != "sliding_attention" for t in c.layer_types):
            raise ValueError("Inkling DFlash2 head requires non-causal sliding_attention layers")
        if not c.selector_rank or not c.selector_top_k:
            raise ValueError("Inkling DFlash2 head requires candidate_selector")
        dc = raw.get("dflash_config") or {}
        for k in (
            "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
            "intermediate_size", "rms_norm_eps", "rope_theta", "vocab_size", "block_size", "mask_token_id",
            "target_layer_ids", "conv_kernel_size", "conv_group_size", "selector_rank", "selector_top_k",
        ):
            setattr(self, k, getattr(c, k))
        self.window = int(c.sliding_window)
        self.sinks = False
        self.final_logit_softcapping = float(c.final_logit_softcapping or 0.0)
        self.selector_softcap_mode = str(dc.get("selector_softcap_mode") or "after_correction")
        if self.selector_softcap_mode not in ("before_correction", "after_correction"):
            raise ValueError(f"unsupported selector_softcap_mode={self.selector_softcap_mode!r}")

    @property
    def slots(self) -> int:
        return self.block_size - 1

    @property
    def num_groups(self) -> int:
        return self.hidden_size // self.conv_group_size if self.conv_group_size else 0


class Inkling2DFlash2Model(LiLiCorrModel):
    """DFlash2 block-diffusion model with Inkling embed_norm, zero-copy Triton GQA attention & SM121 FP4 fused GEMMs."""

    def __init__(
        self,
        cfg: _InklingDFlash2Config,
        W: dict,
        embed: torch.Tensor,
        head,
        *,
        embed_norm: torch.Tensor | None = None,
        embed_eps: float = 1e-6,
        kv_from: dict | None = None,
        ids_map: torch.Tensor | None = None,
        fused_projs: list[dict] | None = None,
    ):
        self.cfg, self.W, self.embed, self.head, self.ids_map = cfg, W, embed, head, ids_map
        self.embed_norm = embed_norm
        self.embed_eps = float(embed_eps)
        self.softcap = float(cfg.final_logit_softcapping or 0.0)
        self.softcap_mode = cfg.selector_softcap_mode
        self.fused_projs = fused_projs
        c = cfg
        self.convs = []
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
        kw = kv_from if kv_from is not None else W
        kv_cat = torch.cat(
            [kw[f"layers.{i}.self_attn.{x}_proj.weight"] for i in range(c.num_hidden_layers) for x in "kv"]
        ).contiguous()
        self.kv_w = kv_cat
        self._fc_lin = None
        self._kv_lin = None
        if fused_projs is not None:
            o0 = fused_projs[0]["o"]
            if isinstance(o0, _NVFP4ChannelLinear):
                self._fc_lin = _NVFP4ChannelLinear(W["fc.weight"])
                self._kv_lin = _NVFP4ChannelLinear(kv_cat)
            elif isinstance(o0, _FP8ChannelLinear):
                self._fc_lin = _FP8ChannelLinear(W["fc.weight"])
                self._kv_lin = _FP8ChannelLinear(kv_cat)
        self.sink = [None] * c.num_hidden_layers
        self._knorm_w = torch.stack(
            [W[f"layers.{i}.self_attn.k_norm.weight"] for i in range(c.num_hidden_layers)], dim=0
        ).contiguous()
        self._q_dim = c.num_attention_heads * c.head_dim
        self._kv_dim = c.num_key_value_heads * c.head_dim
        self._inter = c.intermediate_size
        self._kv_slab_cap = 16
        self._k_slab: torch.Tensor | None = None
        self._v_slab: torch.Tensor | None = None
        self._kv_next_slot = 0

    def alloc_kv_slot(self) -> tuple[int | None, torch.Tensor, torch.Tensor]:
        """Allocate a slice in the shared `[L, S_cap, nkv, W, D]` KV slab for zero-copy multi-lane attention."""
        c = self.cfg
        dev, dt = self.device, self.embed.dtype
        if dev.type == "cuda" and self._kv_next_slot < self._kv_slab_cap:
            if self._k_slab is None:
                self._k_slab = torch.zeros(
                    (c.num_hidden_layers, self._kv_slab_cap, c.num_key_value_heads, c.window, c.head_dim),
                    dtype=dt, device=dev,
                )
                self._v_slab = torch.zeros_like(self._k_slab)
            slot = self._kv_next_slot
            self._kv_next_slot += 1
            return slot, self._k_slab[:, slot], self._v_slab[:, slot]
        k = torch.zeros((c.num_hidden_layers, c.num_key_value_heads, c.window, c.head_dim), dtype=dt, device=dev)
        return None, k, torch.zeros_like(k)

    def context(self, taps: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project target taps `[n, T, H]` -> `(g, K, V)` using FP8 `fc` / `kv_w` when enabled."""
        c, W = self.cfg, self.W
        n, L, eps = taps.shape[0], c.num_hidden_layers, c.rms_norm_eps
        flat = taps.reshape(n, -1)
        g_raw = self._fc_lin(flat) if self._fc_lin is not None else F.linear(flat, W["fc.weight"])
        g = _rms(g_raw, W["hidden_norm.weight"], eps)
        kv_raw = self._kv_lin(g) if self._kv_lin is not None else F.linear(g, self.kv_w)
        kv = kv_raw.view(n, L, 2, c.num_key_value_heads, c.head_dim)
        k_raw = kv[:, :, 0].transpose(0, 1)  # [L, n, nkv, D]
        k_f = k_raw.float()
        keys = (k_f * torch.rsqrt(k_f.pow(2).mean(dim=-1, keepdim=True) + eps)).to(k_raw.dtype) * self._knorm_w[:, None, None, :]
        cos, sin = _rope_tables(positions, c.head_dim, c.rope_theta, g.dtype)
        keys = _apply_rope(keys.transpose(1, 2), cos, sin)
        return g, keys, kv[:, :, 1].permute(1, 2, 0, 3)

    def _embed_ids(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.embed.index_select(0, ids)
        if self.embed_norm is not None:
            h = _rms(h, self.embed_norm, self.embed_eps)
        return h

    def _run_layer(
        self,
        i: int,
        h: torch.Tensor,
        B: int,
        blk: int,
        row: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        ck: torch.Tensor,
        cv: torch.Tensor,
        ctx_ok: torch.Tensor,
        slots: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One DFlash2 layer over B blocks of length `blk` (B=1 or packed multi-lane)."""
        c, W, p = self.cfg, self.W, f"layers.{i}"
        nh, nkv, D, eps = c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rms_norm_eps
        conv_pair = self.convs[i]
        fp = None if self.fused_projs is None else self.fused_projs[i]

        # 1) Attention sublayer
        x = _rms(h, W[f"{p}.input_layernorm.weight"], eps)
        a_coef = None
        if conv_pair is not None:
            x, a_coef = conv_pair[0].prepare(x, row)
        if fp is not None:
            qkv = fp["qkv"](x)
            q_flat, k_flat, v_flat = qkv.split((self._q_dim, self._kv_dim, self._kv_dim), dim=-1)
        else:
            q_flat = _lin(x, W[f"{p}.self_attn.q_proj.weight"])
            k_flat = _lin(x, W[f"{p}.self_attn.k_proj.weight"])
            v_flat = _lin(x, W[f"{p}.self_attn.v_proj.weight"])
        q = _rms(q_flat.view(B * blk, nh, D), W[f"{p}.self_attn.q_norm.weight"], eps).view(B, blk, nh, D).transpose(1, 2)
        k = _rms(k_flat.view(B * blk, nkv, D), W[f"{p}.self_attn.k_norm.weight"], eps).view(B, blk, nkv, D).transpose(1, 2)
        v = v_flat.view(B, blk, nkv, D).transpose(1, 2).contiguous()
        # Apply RoPE: cos/sin [B, 1, blk, D]
        q = q * cos + torch.cat((-q[..., D // 2:], q[..., :D // 2]), dim=-1) * sin
        k = k * cos + torch.cat((-k[..., D // 2:], k[..., :D // 2]), dim=-1) * sin
        o = _dflash2_gqa_attn(q.contiguous(), ck, cv, k.contiguous(), v, ctx_ok, slots=slots)
        o = fp["o"](o) if fp is not None else _lin(o, W[f"{p}.self_attn.o_proj.weight"])
        if conv_pair is not None:
            o = conv_pair[0].finish(o, a_coef, row)
        h = h + o

        # 2) MLP sublayer
        x = _rms(h, W[f"{p}.post_attention_layernorm.weight"], eps)
        m_coef = None
        if conv_pair is not None:
            x, m_coef = conv_pair[1].prepare(x, row)
        if fp is not None:
            gu = fp["gate_up"](x)
            gate, up = gu.split((self._inter, self._inter), dim=-1)
            y = fp["down"](F.silu(gate) * up)
        else:
            gate = _lin(x, W[f"{p}.mlp.gate_proj.weight"])
            up = _lin(x, W[f"{p}.mlp.up_proj.weight"])
            y = _lin(F.silu(gate) * up, W[f"{p}.mlp.down_proj.weight"])
        if conv_pair is not None:
            y = conv_pair[1].finish(y, m_coef, row)
        return h + y

    def block(
        self,
        anchor: torch.Tensor,
        pos0: torch.Tensor,
        ck: torch.Tensor,
        cv: torch.Tensor,
        ctx_ok: torch.Tensor,
    ) -> torch.Tensor:
        c, W = self.cfg, self.W
        blk, eps, dev = c.block_size, c.rms_norm_eps, self.device
        ids = torch.full((blk,), c.mask_token_id, dtype=torch.long, device=dev)
        ids[:1] = anchor
        h = self._embed_ids(ids)
        row = torch.arange(blk, device=dev)
        cos, sin = _rope_tables(pos0 + row, c.head_dim, c.rope_theta, h.dtype)
        cos4 = cos.view(1, 1, blk, c.head_dim)
        sin4 = sin.view(1, 1, blk, c.head_dim)
        ok3 = ctx_ok.unsqueeze(0)  # [1, blk, W]
        for i in range(c.num_hidden_layers):
            h = self._run_layer(i, h, 1, blk, row, cos4, sin4, ck[i:i + 1], cv[i:i + 1], ok3)
        return _rms(h, W["norm.weight"], eps)

    def block_multi(self, reqs: list, slots: torch.Tensor | None = None) -> torch.Tensor:
        c, W = self.cfg, self.W
        B, blk, eps, dev = len(reqs), c.block_size, c.rms_norm_eps, self.device
        ids = torch.full((B, blk), c.mask_token_id, dtype=torch.long, device=dev)
        ids[:, 0] = torch.cat([r[0].view(1) for r in reqs])
        h = self._embed_ids(ids.view(-1))
        rb = torch.arange(blk, device=dev)
        row = rb.repeat(B)
        pos = torch.stack([r[1].reshape(()) for r in reqs]).view(B, 1) + rb
        cos, sin = _rope_tables(pos.view(-1), c.head_dim, c.rope_theta, h.dtype)
        cos4 = cos.view(B, 1, blk, c.head_dim)
        sin4 = sin.view(B, 1, blk, c.head_dim)
        ok3 = torch.stack([r[4] for r in reqs], dim=0)  # [B, blk, W]
        use_slab = slots is not None and self._k_slab is not None
        for i in range(c.num_hidden_layers):
            if use_slab:
                ck_i = self._k_slab[i]
                cv_i = self._v_slab[i]
            else:
                ck_i = torch.stack([r[2][i] for r in reqs], dim=0)
                cv_i = torch.stack([r[3][i] for r in reqs], dim=0)
            h = self._run_layer(i, h, B, blk, row, cos4, sin4, ck_i, cv_i, ok3, slots=(slots if use_slab else None))
        return _rms(h, W["norm.weight"], eps)

    def _apply_softcap(self, x: torch.Tensor) -> torch.Tensor:
        if self.softcap > 0.0:
            return self.softcap * torch.tanh(x / self.softcap)
        return x

    def selector(
        self, rows: torch.Tensor, ids: torch.Tensor, unary: torch.Tensor, anchor: torch.Tensor
    ) -> torch.Tensor:
        """scores [slots, k_pred, k_cand]: unary + <A[pred] * project(row), B[cand]>, softcapped per mode."""
        W, k = self.W, self.cfg.selector_top_k
        if self.softcap > 0.0 and self.softcap_mode == "before_correction":
            unary = self._apply_softcap(unary)
        hidden = F.linear(rows, W["candidate_selector.hidden_projection.weight"])
        keys = W["candidate_selector.successor_codebook"][ids]
        pred_ids = torch.cat([anchor.reshape(1, 1).expand(1, k), ids[:-1]], dim=0)
        preds = W["candidate_selector.predecessor_codebook"][pred_ids]
        pair = preds.float() * hidden.float()[:, None, :]
        scores = unary[:, None, :] + torch.einsum("lpr,lcr->lpc", pair, keys.float())
        if self.softcap > 0.0 and self.softcap_mode == "after_correction":
            scores = self._apply_softcap(scores)
        return scores

    def selector_multi(
        self, rows: torch.Tensor, ids: torch.Tensor, unary: torch.Tensor, anchors: torch.Tensor
    ) -> torch.Tensor:
        """Batched selector over B sequences: rows [B, S, H], ids/unary [B, S, k], anchors [B] -> [B, S, k, k]."""
        W, k = self.W, self.cfg.selector_top_k
        B, S = ids.shape[0], ids.shape[1]
        if self.softcap > 0.0 and self.softcap_mode == "before_correction":
            unary = self._apply_softcap(unary)
        hidden = F.linear(rows, W["candidate_selector.hidden_projection.weight"])  # [B, S, R]
        keys = W["candidate_selector.successor_codebook"][ids]  # [B, S, k, R]
        pred_ids = torch.cat([anchors.view(B, 1, 1).expand(B, 1, k), ids[:, :-1]], dim=1)  # [B, S, k]
        preds = W["candidate_selector.predecessor_codebook"][pred_ids]  # [B, S, k, R]
        pair = preds.float() * hidden.float()[:, :, None, :]  # [B, S, k, R]
        scores = unary[:, :, None, :] + torch.einsum("blpr,blcr->blpc", pair, keys.float())
        if self.softcap > 0.0 and self.softcap_mode == "after_correction":
            scores = self._apply_softcap(scores)
        return scores

    @staticmethod
    def walk_sampled(
        ids: torch.Tensor, sc: torch.Tensor, temp: float, gen: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sampled q-aware walk over DFlash2 selector scores `[S, k, k]` at temperature `temp`.

        Returns `(out4 [S, 4] fp32, q_probs [S, k] fp32)` where `out4` carries
        `(sampled_tok, slot_conf, alt_tok, alt_q)` and `q_probs[s]` is the exact proposal
        distribution over `ids[s]` from which `sampled_tok` was drawn.
        """
        S, k = ids.shape
        inv_t = 1.0 / max(float(temp), 1e-4)
        u = torch.rand(S, generator=gen, device=ids.device)
        raw_rows: list[torch.Tensor] = []
        q_rows: list[torch.Tensor] = []
        picks: list[torch.Tensor] = []
        prev: torch.Tensor | None = None
        for s in range(S):
            row = sc[0, 0] if s == 0 else sc[s, prev]
            q_s = torch.softmax(row * inv_t, dim=-1)
            cdf = torch.cumsum(q_s, dim=-1)
            pick = (cdf <= u[s]).sum().clamp(max=k - 1)
            raw_rows.append(row)
            q_rows.append(q_s)
            picks.append(pick)
            prev = pick
        q_probs = torch.stack(q_rows, dim=0)                              # [S, k]
        conf = torch.softmax(torch.stack(raw_rows, dim=0), dim=-1).amax(dim=-1)
        pick_idx = torch.stack(picks, dim=0)                              # [S]
        tok0 = ids.gather(1, pick_idx.view(S, 1)).squeeze(1)
        top2 = torch.topk(q_probs, 2, dim=-1)
        alt_idx = torch.where(top2.indices[:, 0] == pick_idx, top2.indices[:, 1], top2.indices[:, 0])
        tok1 = ids.gather(1, alt_idx.view(S, 1)).squeeze(1)
        p1 = q_probs.gather(1, alt_idx.view(S, 1)).squeeze(1)
        out4 = torch.stack([tok0.float(), conf, tok1.float(), p1], dim=1)
        return out4, q_probs

    def draft(self, anchor, pos0, ck, cv, ctx_ok, anchor_g=None, anchor_ok=1.0) -> tuple[torch.Tensor, torch.Tensor]:
        hid = self.block(anchor, pos0, ck, cv, ctx_ok)
        s_keep = min(self.cfg.slots, _spec_slots_for_lanes(1))
        rows = hid[1 : 1 + s_keep]
        logits = self.head(rows)
        top, ids = torch.topk(logits, self.cfg.selector_top_k, dim=-1)
        top = top.float()
        if self.ids_map is not None:
            ids = self.ids_map[ids]
        sc = self.selector(rows, ids, top, anchor)
        return ids, sc

    def draft_multi(self, reqs: list, slots: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.cfg
        B = len(reqs)
        S = min(c.slots, _spec_slots_for_lanes(B))
        hid = self.block_multi(reqs, slots=slots)
        rows = hid.view(B, c.block_size, -1)[:, 1 : 1 + S]  # [B, S, H]
        logits = self.head(rows.reshape(B * S, -1))
        top, ids = torch.topk(logits, c.selector_top_k, dim=-1)
        top = top.float()
        if self.ids_map is not None:
            ids = self.ids_map[ids]
        top = top.view(B, S, c.selector_top_k)
        ids = ids.view(B, S, c.selector_top_k)
        anchors = torch.cat([r[0].view(1) for r in reqs])
        sc = self.selector_multi(rows, ids, top, anchors)  # [B, S, k, k]
        return ids, sc


    def block_multi_staged(
        self,
        anchors: torch.Tensor,
        pos0: torch.Tensor,
        ok3: torch.Tensor,
        slots: torch.Tensor,
    ) -> torch.Tensor:
        c, W = self.cfg, self.W
        B, blk, eps, dev = int(anchors.shape[0]), c.block_size, c.rms_norm_eps, self.device
        ids = torch.full((B, blk), c.mask_token_id, dtype=torch.long, device=dev)
        ids[:, 0] = anchors
        h = self._embed_ids(ids.view(-1))
        rb = torch.arange(blk, device=dev)
        row = rb.repeat(B)
        pos = pos0.view(B, 1) + rb
        cos, sin = _rope_tables(pos.view(-1), c.head_dim, c.rope_theta, h.dtype)
        cos4 = cos.view(B, 1, blk, c.head_dim)
        sin4 = sin.view(B, 1, blk, c.head_dim)
        for i in range(c.num_hidden_layers):
            h = self._run_layer(
                i, h, B, blk, row, cos4, sin4, self._k_slab[i], self._v_slab[i], ok3, slots=slots
            )
        return _rms(h, W["norm.weight"], eps)

    def draft_multi_staged(
        self,
        anchors: torch.Tensor,
        pos0: torch.Tensor,
        ok3: torch.Tensor,
        slots: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.cfg
        B = int(anchors.shape[0])
        S = min(c.slots, _spec_slots_for_lanes(B))
        hid = self.block_multi_staged(anchors, pos0, ok3, slots)
        rows = hid.view(B, c.block_size, -1)[:, 1 : 1 + S]
        logits = self.head(rows.reshape(B * S, -1))
        top, ids = torch.topk(logits, c.selector_top_k, dim=-1)
        top = top.float()
        if self.ids_map is not None:
            ids = self.ids_map[ids]
        top = top.view(B, S, c.selector_top_k)
        ids = ids.view(B, S, c.selector_top_k)
        sc = self.selector_multi(rows, ids, top, anchors)
        return ids, sc


class _InklingPackedGraph:
    """Batch-size-keyed CUDA graph for `Inkling2DFlash2Head`: 1 graph per B in 2..8 across ALL slot permutations!"""

    def __init__(self, m: Inkling2DFlash2Model, B: int):
        c = m.cfg
        dev = m.device
        self.m = m
        self.B = int(B)
        # a capture stream of its own (engine/capture_lock.py, SPD-223): its reset drops only its own workspace
        from engine import capture_lock
        self.stream = capture_lock.lease_stream()
        self.graph: torch.cuda.CUDAGraph | None = None
        self.out: tuple[torch.Tensor, torch.Tensor] | None = None
        self.h_meta = torch.zeros((3, B), dtype=torch.int64, pin_memory=True)
        self.d_meta = torch.zeros((3, B), dtype=torch.int64, device=dev)
        self.anchors = self.d_meta[0]
        self.pos0 = self.d_meta[1]
        self.slots = self.d_meta[2]
        self.h_ok3 = torch.zeros((B, c.block_size, c.window), dtype=torch.bool, pin_memory=True)
        self.ok3 = torch.zeros((B, c.block_size, c.window), dtype=torch.bool, device=dev)
        self._rb_cpu = torch.arange(c.block_size, dtype=torch.long)[:, None]
        self.h_nk = torch.zeros((B, c.slots), dtype=torch.int64, pin_memory=True)
        self.d_nk = torch.zeros((B, c.slots), dtype=torch.int64, device=dev)
        self.d_out4 = torch.empty((B, c.slots, 4), dtype=torch.float32, device=dev)
        self.h_out4 = torch.empty((B, c.slots, 4), dtype=torch.float32, pin_memory=True)
        self.q_b = torch.empty((B, c.slots, c.selector_top_k), dtype=torch.float32, device=dev)
        self.u_zero = torch.zeros((B, c.slots), dtype=torch.float32, device=dev)
        self.d_tok = torch.empty((B, 16), dtype=torch.long, device=dev)
        self.h_tok = torch.empty((B, 16), dtype=torch.long, pin_memory=True)
        self.d_vq = torch.empty((B, 16), dtype=torch.uint8, device=dev)
        self.h_vq = torch.empty((B, 16), dtype=torch.uint8, pin_memory=True)
        self.d_qt = torch.empty((B, 16, c.selector_top_k), dtype=torch.float32, device=dev)
        self.u_zero_t = torch.zeros((B, 16), dtype=torch.float32, device=dev)

    def stage_direct(self, heads: list) -> None:
        """Stage all B heads directly into pinned host buffers + 2 async H2D copies (zero event syncs)."""
        rb = self._rb_cpu
        for b, h in enumerate(heads):
            anchor, n = h._pend
            W = h.W
            self.h_meta[0, b] = anchor
            self.h_meta[1, b] = n
            self.h_meta[2, b] = int(h._kv_slot)
            tag = h.tag
            ok = (tag >= max(n - W + 1, 0)) & (tag < n)
            self.h_ok3[b].copy_(ok[None, :] & ((rb + n) - tag[None, :] < W))
            h.stats["drafts"] += 1
        self.d_meta.copy_(self.h_meta, non_blocking=True)
        self.ok3.copy_(self.h_ok3, non_blocking=True)

    def stage(self, heads: list) -> None:
        self.stage_direct(heads)

    def capture(self) -> None:
        from engine import capture_lock
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(2):
                self.m.draft_multi_staged(self.anchors, self.pos0, self.ok3, self.slots)
        torch.cuda.current_stream().wait_stream(self.stream)
        g = torch.cuda.CUDAGraph()
        with capture_lock.LOCK, torch.cuda.graph(g, stream=self.stream):
            self.out = self.m.draft_multi_staged(self.anchors, self.pos0, self.ok3, self.slots)
        torch.cuda.synchronize()
        self.graph = g

    def release(self) -> None:
        """The graph reset (its own pool, `out` with it, and its stream's workspace), the stream back, the reset
        counted (the memory policy walks the allocator again)."""
        from engine import capture_lock
        if self.graph is not None:
            self.graph.reset()
            self.graph = None
            capture_lock.give_back(self.stream)
            self.stream = None
            capture_lock.graphs_reset()
        elif self.stream is not None:
            capture_lock.give_back(self.stream)
            self.stream = None
        self.out = None


class Inkling2DFlash2Head(LiLiCorrHead):
    """DFlash2 draft head reading Inkling 2 `TapSink` directly, with CUDA-graphed single & packed drafting."""

    ignores_streams = True
    max_width = 16

    def __init__(self, srv, model: Inkling2DFlash2Model, tap_keys: tuple[int, ...], graph: bool = True):
        super().__init__(srv, model, graph=graph)
        # Re-bind k/v onto the model's shared KV slab so multi-lane packed drafts copy 0 bytes of KV!
        self._kv_slot, self.k, self.v = model.alloc_kv_slot()
        self.tap_keys = tuple(int(k) for k in tap_keys)
        self._sampler = None
        self._q_spine = None
        c = model.cfg
        pin = model.device.type == "cuda"
        self._d_out4 = torch.empty((1, c.slots, 4), dtype=torch.float32, device=model.device)
        self._h_out4 = torch.empty((c.slots, 4), dtype=torch.float32, pin_memory=pin)
        self._d_q = torch.empty((1, c.slots, c.selector_top_k), dtype=torch.float32, device=model.device)
        self._d_u_zero = torch.zeros((1, c.slots), dtype=torch.float32, device=model.device)
        self._d_tok = torch.empty((1, 16), dtype=torch.long, device=model.device)
        self._h_tok = torch.empty((16,), dtype=torch.long, pin_memory=pin)
        self._d_vq = torch.empty((1, 16), dtype=torch.uint8, device=model.device)
        self._h_vq = torch.empty((16,), dtype=torch.uint8, pin_memory=pin)
        self._d_qt = torch.empty((1, 16, c.selector_top_k), dtype=torch.float32, device=model.device)
        self._d_u_zero_t = torch.zeros((1, 16), dtype=torch.float32, device=model.device)
        self._walk_ev: torch.cuda.Event | None = None
        self._walk_h4: torch.Tensor | None = None
        self._walk_q: torch.Tensor | None = None
        self._walk_sampled: bool = False
        self._tree_ev: torch.cuda.Event | None = None
        self._tree_meta: tuple | None = None
        self.keyed = None
        self._s_policy: int | None = None

    def capture_all(self) -> None:
        super().capture_all()
        m = self.m
        if m.device.type == "cuda" and m._k_slab is not None and not m.__dict__.get("_packed_precap"):
            reg = m.__dict__.setdefault("_packed", {})
            for B in (2, 3, 4, 5, 6, 7, 8):
                if B not in reg:
                    g = _InklingPackedGraph(m, B)
                    g.capture()
                    reg[B] = g
            m._packed_precap = True

    def fixed_width(self, lanes: int) -> int:
        """Canonical fixed block width (anchor + drafts) so joint CUDA graphs never thrash on variable widths."""
        return len(_TREE_SPECS[_spec_name_for_lanes(int(lanes))]) + 1

    def set_sampling(self, sampler) -> None:
        self._sampler = sampler

    def keyed_for(self, sampler, start: int):
        """SPD-249: stage position-keyed Philox seeds for seeded sampled requests (`Sampler.coupled`)."""
        if sampler is None or not getattr(sampler, "coupled", False):
            return None
        from engine.sample import _key
        seed = sampler.seed
        keys = [_key(seed, int(start) + s) for s in range(self.depth)]
        temp = sampler.draft_temperature if sampler.draft_temperature is not None else sampler.temperature
        return (keys, 1.0 / max(float(temp), 1e-4))

    def _policy_s(self, dev: torch.device) -> int:
        if self._s_policy is None:
            from engine import keyed_noise as KN
            V = int(self.srv.fn.model.vocab) if self.srv is not None else int(self.m.cfg.vocab_size)
            self._s_policy = int(KN.policy(V, dev)[0])
        return self._s_policy

    def pre_commit(self, path: list[int]) -> None:
        """Under QSE_RUNNER_PIPE=1, commit accepted target rows + taps before launching the next draft."""
        if hasattr(self.srv, "pre_commit_tree"):
            self.srv.pre_commit_tree(path)

    def _inv_t(self) -> float:
        sm = self._sampler
        if sm is not None and sm.on and not sm.coupled:
            temp = sm.draft_temperature if sm.draft_temperature is not None else sm.temperature
            return 1.0 / max(float(temp), 1e-4)
        return 0.0

    def draft_at(self, anchor: int, n: int):
        out = super().draft_at(anchor, n)
        ids, sc = out
        self._walk_ev = None
        self._walk_h4 = None
        self._walk_q = None
        self._walk_sampled = False
        self._tree_ev = None
        self._tree_meta = None
        if ids.is_cuda and ids.shape[-1] == 16:
            from tools.k_sm121_mma import dflash2_tree_walk_cuda, is_sm12x_cuda
            if is_sm12x_cuda(ids.device):
                spec_name = _spec_name_for_lanes(1)
                ep_d, es_d, pars, slots = _tree_spec_tensors(spec_name, ids.device)
                E = len(pars)
                kd = self.keyed
                s_ids = int(ids.shape[0])
                if kd is not None:
                    keys_l, inv_t = kd
                    nk = torch.tensor([keys_l[:s_ids]], dtype=torch.int64, device=ids.device)
                    s_pol = self._policy_s(ids.device)
                    u = self._d_u_zero_t[:, :E]
                    dflash2_tree_walk_cuda(
                        ids.unsqueeze(0), sc.unsqueeze(0), u, ep_d, es_d,
                        self._d_tok[:, :E], self._d_qt[:, :E], self._d_vq[:, :E], inv_t,
                        noise_keys=nk, S_policy=s_pol,
                    )
                    is_sampled_q = False
                else:
                    inv_t = self._inv_t()
                    if inv_t > 0.0:
                        u = torch.rand((1, E), generator=self._sampler._rng(ids.device), device=ids.device)
                    else:
                        u = self._d_u_zero_t[:, :E]
                    dflash2_tree_walk_cuda(
                        ids.unsqueeze(0), sc.unsqueeze(0), u, ep_d, es_d,
                        self._d_tok[:, :E], self._d_qt[:, :E], self._d_vq[:, :E], inv_t,
                    )
                    is_sampled_q = inv_t > 0.0
                self._h_tok[:E].copy_(self._d_tok[0, :E], non_blocking=True)
                self._h_vq[:E].copy_(self._d_vq[0, :E], non_blocking=True)
                ev = torch.cuda.Event()
                ev.record()
                self._tree_ev = ev
                self._tree_meta = (self._h_tok[:E], self._h_vq[:E], self._d_qt[0, :E], pars, slots, is_sampled_q)
                return out
        return out

    def read_tree(self, anchor: int, max_nodes: int):
        """Return a lossless multi-sibling `DraftTree` (with per-node exact proposal `q`) in one sync."""
        from engine.tree import DraftTree
        self.st.length += self._n
        ids, sc = self._out
        m = max(0, int(max_nodes) - 1)
        if self._tree_ev is not None and self._tree_meta is not None:
            self._tree_ev.synchronize()
            self._tree_ev = None
            h_tok, h_vq, d_qt, pars, slots, is_sampled = self._tree_meta
            self._tree_meta = None
            k_keep = min(m, len(pars))
            toks_h = h_tok[:k_keep].tolist()
            vq_h = h_vq[:k_keep].tolist()
            toks = [int(anchor)] + [int(t) for t in toks_h]
            parents = [-1] + list(pars[:k_keep])
            scores = [1.0] * len(toks)
            if is_sampled:
                q_list = [None] + [
                    (ids[slots[e]], d_qt[e]) if vq_h[e] else None
                    for e in range(k_keep)
                ]
                if not any(v is not None for v in q_list):
                    q_list = None
            else:
                q_list = None
            return DraftTree(tokens=toks, parents=parents, scores=scores, q=q_list)
        # CPU / non-SM12x fallback: chain walk
        sm = self._sampler
        if sm is not None and sm.on and not sm.coupled:
            temp = sm.draft_temperature if sm.draft_temperature is not None else sm.temperature
            out4, q_probs = self.m.walk_sampled(ids, sc, temp, sm._rng(ids.device))
            k_keep = min(m, out4.shape[0])
            toks = [int(anchor)] + [int(out4[s, 0].item()) for s in range(k_keep)]
            parents = list(range(-1, k_keep))
            q_list = [None] + [(ids[s], q_probs[s]) for s in range(k_keep)]
            return DraftTree(tokens=toks, parents=parents, scores=[1.0] * len(toks), q=q_list)
        out4 = self.m.walk(ids, sc[0, 0], sc[1:])
        k_keep = min(m, out4.shape[0])
        toks = [int(anchor)] + [int(out4[s, 0].item()) for s in range(k_keep)]
        parents = list(range(-1, k_keep))
        return DraftTree(tokens=toks, parents=parents, scores=[1.0] * len(toks), q=None)

    def read(self) -> tuple[list, list]:
        self.st.length += self._n
        ids, sc = self._out
        if self._walk_ev is not None and self._walk_h4 is not None:
            self._walk_ev.synchronize()
            self._walk_ev = None
            out = self._walk_h4.tolist()
            if self._walk_sampled and self._walk_q is not None:
                self._q_spine = [(ids[s], self._walk_q[s]) for s in range(ids.shape[0])]
            else:
                self._q_spine = None
            return [[int(r[0]), int(r[2])] for r in out], [[r[1], r[3]] for r in out]
        sm = self._sampler
        if sm is not None and sm.on and not sm.coupled:
            temp = sm.draft_temperature if sm.draft_temperature is not None else sm.temperature
            out4, q_probs = self.m.walk_sampled(ids, sc, temp, sm._rng(ids.device))
            self._q_spine = [(ids[s], q_probs[s]) for s in range(ids.shape[0])]
        else:
            out4 = self.m.walk(ids, sc[0, 0], sc[1:])
            self._q_spine = None
        out = out4.tolist()
        return [[int(r[0]), int(r[2])] for r in out], [[r[1], r[3]] for r in out]

    def read_q(self):
        return self._q_spine

    def reset(self) -> None:
        super().reset()
        self.tag.fill_(-1)
        self.fed = 0
        self.gen = None
        self._sampler = None
        self._q_spine = None
        self._walk_ev = None
        self._walk_h4 = None
        self._walk_q = None
        self._walk_sampled = False
        self._tree_ev = None
        self._tree_meta = None
        self.keyed = None
        taps = None if self.srv is None else getattr(self.srv.st, "taps", None)
        if taps is not None:
            taps.reset()

    def resume(self, n: int) -> None:
        n = int(n)
        self.st.length = n
        if n < self.fed:
            self.tag[self.tag >= n] = -1
            self.fed = n

    def feed(self, n: int) -> None:
        """Project only the unprojected target taps within the DFlash2 sliding window `[max(0, n - W + 1), n)`."""
        st = self.srv.st
        sink = getattr(st, "taps", None)
        if sink is None:
            return
        cur_gen = (id(st), id(sink), int(getattr(sink, "gen", 0)))
        if cur_gen != self.gen or n < self.fed:
            self.gen = cur_gen
            self.tag.fill_(-1)
            self.fed = 0
        a = max(self.fed, n - self.W + 1, n - sink.cap, 0)
        if a < n:
            dev = self.m.device
            targets = torch.stack([sink.get_range(k, a, n) for k in self.tap_keys], dim=1)
            pos = torch.arange(a, n)
            g, k, v = self.m.context(targets, pos.to(dev))
            slot = (pos % self.W).to(dev)
            self.g.index_copy_(0, slot, g)
            self.k.index_copy_(2, slot, k)
            self.v.index_copy_(2, slot, v)
            self.tag[pos % self.W] = pos
            self.stats["context_rows"] += n - a
        self.fed = max(self.fed, n)

    @staticmethod
    @torch.no_grad()
    def feed_multi(heads: list, ns: list) -> None:
        """Batch all active lanes' unprojected context rows into ONE `m.context` call."""
        jobs = []
        for h, n in zip(heads, ns):
            st = h.srv.st
            sink = getattr(st, "taps", None)
            if sink is None:
                continue
            cur_gen = (id(st), id(sink), int(getattr(sink, "gen", 0)))
            if cur_gen != h.gen or n < h.fed:
                h.gen = cur_gen
                h.tag.fill_(-1)
                h.fed = 0
            a = max(h.fed, n - h.W + 1, n - sink.cap, 0)
            if a < n:
                jobs.append((h, sink, a, n))
            h.fed = max(h.fed, n)
        if not jobs:
            return
        m = heads[0].m
        dev = m.device
        taps = torch.cat(
            [torch.stack([sink.get_range(k, a, n) for k in h.tap_keys], dim=1) for h, sink, a, n in jobs],
            dim=0,
        )
        poss_cpu = torch.cat([torch.arange(a, n, dtype=torch.long) for _, _, a, n in jobs])
        poss = poss_cpu.pin_memory().to(dev, non_blocking=True) if dev.type == "cuda" else poss_cpu.to(dev)
        _, k, v = m.context(taps, poss)
        o = 0
        for h, _, a, n in jobs:
            cnt = n - a
            slot = poss[o:o + cnt] % h.W
            h.k.index_copy_(2, slot, k[:, :, o:o + cnt])
            h.v.index_copy_(2, slot, v[:, :, o:o + cnt])
            pos_cpu = poss_cpu[o:o + cnt]
            h.tag[pos_cpu % h.W] = pos_cpu
            h.stats["context_rows"] += cnt
            o += cnt

    @staticmethod
    @torch.no_grad()
    def run_packed(heads: list) -> None:
        """SPD-233: batch context projection + one `_InklingPackedGraph` replay + ONE async D2H event across all lanes."""
        Inkling2DFlash2Head.feed_multi(heads, [h._pend[1] for h in heads])
        m = heads[0].m
        if m.device.type != "cuda":
            for h in heads:
                h._stage(*h._pend)
            out = m.draft_multi([h._req() for h in heads])
            ids_b, sc_b = out
            for b, h in enumerate(heads):
                h._out = (ids_b[b], sc_b[b])
                h._walk_ev = None
            return
        reg = m.__dict__.setdefault("_packed", {})
        B = len(heads)
        can_slab = m._k_slab is not None and all(getattr(h, "_kv_slot", None) is not None for h in heads)
        g = reg.get(B) if can_slab else None
        if can_slab and g is None:
            g = _InklingPackedGraph(m, B)
            g.stage_direct(heads)
            g.capture()
            for h in heads:
                h.captures += 1
            reg[B] = g
        if g is not None:
            g.stage_direct(heads)
            g.graph.replay()
            ids_b, sc_b = g.out
        else:
            for h in heads:
                h._stage(*h._pend)
            ids_b, sc_b = m.draft_multi([h._req() for h in heads], slots=None)
        from tools.k_sm121_mma import dflash2_tree_walk_cuda, is_sm12x_cuda
        if ids_b.shape[-1] == 16 and is_sm12x_cuda(ids_b.device):
            inv_ts = [h._inv_t() for h in heads]
            B = ids_b.shape[0]
            spec_name = _spec_name_for_lanes(B)
            ep_d, es_d, pars, slots = _tree_spec_tensors(spec_name, ids_b.device)
            E = len(pars)
            if g is not None:
                d_tok = g.d_tok.view(-1)[:B * E].view(B, E)
                h_tok = g.h_tok.view(-1)[:B * E].view(B, E)
                d_vq = g.d_vq.view(-1)[:B * E].view(B, E)
                h_vq = g.h_vq.view(-1)[:B * E].view(B, E)
                d_qt = g.d_qt.view(-1)[:B * E * 16].view(B, E, 16)
                u_z = g.u_zero_t.view(-1)[:B * E].view(B, E)
            else:
                d_tok = torch.empty((B, E), dtype=torch.long, device=ids_b.device)
                h_tok = torch.empty((B, E), dtype=torch.long, pin_memory=True)
                d_vq = torch.empty((B, E), dtype=torch.uint8, device=ids_b.device)
                h_vq = torch.empty((B, E), dtype=torch.uint8, pin_memory=True)
                d_qt = torch.empty((B, E, 16), dtype=torch.float32, device=ids_b.device)
                u_z = torch.zeros((B, E), dtype=torch.float32, device=ids_b.device)
            kds = [h.keyed for h in heads]
            s_ids = int(ids_b.shape[1])
            all_keyed = all(k is not None for k in kds)
            any_keyed = any(k is not None for k in kds)
            if all_keyed and len({k[1] for k in kds}) == 1:
                inv_t0 = kds[0][1]
                if g is not None:
                    h_nk = g.h_nk.view(-1)[:B * s_ids].view(B, s_ids)
                    for b, kd in enumerate(kds):
                        for si in range(s_ids):
                            h_nk[b, si] = kd[0][si]
                    nk = g.d_nk.view(-1)[:B * s_ids].view(B, s_ids)
                    nk.copy_(h_nk, non_blocking=True)
                else:
                    nk = torch.tensor([k[0][:s_ids] for k in kds], dtype=torch.int64, device=ids_b.device)
                s_pol = heads[0]._policy_s(ids_b.device)
                dflash2_tree_walk_cuda(ids_b, sc_b, u_z, ep_d, es_d, d_tok, d_qt, d_vq, inv_t0, noise_keys=nk, S_policy=s_pol)
                sampled_flags = [False] * B
            elif not any_keyed and len(set(inv_ts)) == 1:
                inv_t0 = inv_ts[0]
                if inv_t0 > 0.0:
                    u = torch.rand((B, E), generator=heads[0]._sampler._rng(ids_b.device), device=ids_b.device)
                else:
                    u = u_z
                dflash2_tree_walk_cuda(ids_b, sc_b, u, ep_d, es_d, d_tok, d_qt, d_vq, inv_t0)
                sampled_flags = [inv_t0 > 0.0] * B
            else:
                sampled_flags = []
                for b, (h, iv, kd) in enumerate(zip(heads, inv_ts, kds)):
                    if kd is not None:
                        keys_l, k_iv = kd
                        nk = torch.tensor([keys_l[:s_ids]], dtype=torch.int64, device=ids_b.device)
                        s_pol = h._policy_s(ids_b.device)
                        dflash2_tree_walk_cuda(
                            ids_b[b:b + 1], sc_b[b:b + 1], u_z[b:b + 1], ep_d, es_d,
                            d_tok[b:b + 1], d_qt[b:b + 1], d_vq[b:b + 1], k_iv,
                            noise_keys=nk, S_policy=s_pol,
                        )
                        sampled_flags.append(False)
                    else:
                        ub = torch.rand((1, E), generator=h._sampler._rng(ids_b.device), device=ids_b.device) if iv > 0.0 else u_z[b:b + 1]
                        dflash2_tree_walk_cuda(
                            ids_b[b:b + 1], sc_b[b:b + 1], ub, ep_d, es_d,
                            d_tok[b:b + 1], d_qt[b:b + 1], d_vq[b:b + 1], iv,
                        )
                        sampled_flags.append(iv > 0.0)
            h_tok.copy_(d_tok, non_blocking=True)
            h_vq.copy_(d_vq, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
            for b, (h, is_sq) in enumerate(zip(heads, sampled_flags)):
                h._out = (ids_b[b], sc_b[b])
                h._walk_ev = None
                h._walk_h4 = None
                h._walk_q = None
                h._walk_sampled = False
                h._tree_ev = ev
                h._tree_meta = (h_tok[b], h_vq[b], d_qt[b], pars, slots, is_sq)
            return
        for b, h in enumerate(heads):
            h._out = (ids_b[b], sc_b[b])
            h._walk_ev = None
            h._walk_h4 = None
            h._walk_q = None
            h._walk_sampled = False
            h._tree_ev = None
            h._tree_meta = None


_SHARED_DFLASH2: dict = {}


def _attach_taps(srv, tap_keys: tuple[int, ...], hidden: int, device, dtype) -> None:
    if getattr(srv.st, "taps", None) is None:
        srv.st.taps = TapSink(tap_keys, _RING_TAP_CAP, hidden, device=device, dtype=dtype, ring=True)
    if getattr(srv, "_dflash2_taps_wrapped", False):
        return
    orig_commit = srv.commit_tree
    orig_restart = srv.restart
    srv._pre_committed = None

    def commit_with_taps(path: list) -> None:
        p_list = [int(x) for x in path]
        key = tuple(p_list)
        if srv._pre_committed is not None:
            prev, srv._pre_committed = srv._pre_committed, None
            if prev == key:
                return
            raise RuntimeError(f"commit_tree({p_list}) does not match pre_commit_tree({list(prev)})")
        sink = getattr(srv.st, "taps", None)
        base = int(srv.st.length)
        if sink is not None and p_list:
            n = len(p_list)
            if p_list != list(range(n)):
                tdev = next(iter(sink.rows.values())).device
                if sink.ring:
                    src = torch.tensor([(base + i) % sink.cap for i in p_list], dtype=torch.long, device=tdev)
                    dst = torch.tensor([(base + j) % sink.cap for j in range(n)], dtype=torch.long, device=tdev)
                    for k in tap_keys:
                        buf = sink.rows[k]
                        buf.index_copy_(0, dst, buf.index_select(0, src))
                else:
                    src = torch.tensor([base + i for i in p_list], dtype=torch.long, device=tdev)
                    for k in tap_keys:
                        buf = sink.rows[k]
                        buf[base:base + n].copy_(buf.index_select(0, src))
            for k in tap_keys:
                sink.hi[k] = base + n
        orig_commit(p_list)
        srv.st.block = None

    def pre_commit_tree(path: list) -> None:
        """QSE_RUNNER_PIPE=1 fix: eagerly commit accepted rows & taps before drafting the next round."""
        p_list = [int(x) for x in path]
        if p_list and getattr(srv.st, "block", None) is not None:
            commit_with_taps(p_list)
            srv._pre_committed = tuple(p_list)

    def restart_with_taps() -> None:
        srv._pre_committed = None
        orig_restart()
        sink = getattr(srv.st, "taps", None)
        if sink is not None:
            sink.reset()

    srv.commit_tree = commit_with_taps
    srv.pre_commit_tree = pre_commit_tree
    srv.restart = restart_with_taps
    srv._dflash2_taps_wrapped = True


class _FP8ChannelLinear:
    """Per-output-channel static FP8 weight x per-row dynamic FP8 activation (SM121a MMA for M<=64, _scaled_mm for M>64)."""

    def __init__(self, w_bf16: torch.Tensor):
        w = w_bf16.contiguous().to(torch.bfloat16)
        self.N, self.K = int(w.shape[0]), int(w.shape[1])
        sw = (w.abs().amax(dim=1, keepdim=True).float().clamp(min=1e-12) / 448.0).contiguous()
        w_q = (w.float() / sw).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        self.w_u8 = w_q.view(torch.uint8)
        self.sw = sw.view(-1).contiguous()
        self.w_fp8_t = w_q.t()
        self.sw_t = sw.t().contiguous()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x2 = x.reshape(-1, self.K).contiguous()
        M = int(x2.shape[0])
        if x2.is_cuda and x2.dtype == torch.bfloat16:
            from tools.k_sm121_mma import fp8_mma_linear_rows_cuda, is_sm12x_cuda, quant_fp8_rows_cuda
            if is_sm12x_cuda(x2.device):
                if M <= 96 and (self.K % 64) == 0:
                    y = fp8_mma_linear_rows_cuda(x2, self.w_u8, self.sw, f32=False)
                    return y.view(*x.shape[:-1], self.N)
                if (self.K & 7) == 0:
                    x_fp8, sx = quant_fp8_rows_cuda(x2)
                    y = torch._scaled_mm(x_fp8, self.w_fp8_t, scale_a=sx, scale_b=self.sw_t, out_dtype=torch.bfloat16)
                    return y.view(*x.shape[:-1], self.N)
        sx = (x2.abs().amax(dim=1, keepdim=True).float().clamp(min=1e-12) / 448.0).contiguous()
        x_fp8 = (x2.float() / sx).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        y = torch._scaled_mm(x_fp8, self.w_fp8_t, scale_a=sx, scale_b=self.sw_t, out_dtype=torch.bfloat16)
        return y.view(*x.shape[:-1], self.N)


class _NVFP4ChannelLinear:
    """SM121a per-channel + block-16 NVFP4 MMA linear (`M <= 64`, `K % 128 == 0`) with FP8 fallback for `M > 64`."""

    def __init__(self, w_bf16: torch.Tensor):
        from tools.k_sm121_mma import quant_nvfp4_rows_cuda
        w = w_bf16.contiguous().to(torch.bfloat16)
        self.N, self.K = int(w.shape[0]), int(w.shape[1])
        self.w_q, self.w_sf, self.w_rs = quant_nvfp4_rows_cuda(w)
        self.fp8_fb = _FP8ChannelLinear(w)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x2 = x.reshape(-1, self.K).contiguous()
        M = int(x2.shape[0])
        if x2.is_cuda and x2.dtype == torch.bfloat16 and M <= 96 and (self.K % 128) == 0:
            from tools.k_sm121_mma import nvfp4_linear_mma_rows_cuda
            y = nvfp4_linear_mma_rows_cuda(x2, self.w_q, self.w_sf, self.w_rs, f32=False)
            return y.view(*x.shape[:-1], self.N)
        return self.fp8_fb(x)


def _build_fused_projs(Wb: dict, n_layers: int, proj_mode: str, dev: str) -> tuple[list[dict] | None, str]:
    """Fuse QKV and Gate/Up projections per layer (`bf16_fused`, `fp8`, `nvfp4_mma`, `nvfp4_fi`, or `nvfp4_w4a16`)."""
    use_fi = (proj_mode == "1") and _use_flashinfer_sm12x(dev)
    use_mma = (proj_mode == "mma") and dev.startswith("cuda")
    use_fp8 = (proj_mode == "fp8") and dev.startswith("cuda")
    out = []
    for i in range(n_layers):
        p = f"layers.{i}"
        qkv_w = torch.cat([
            Wb[f"{p}.self_attn.q_proj.weight"],
            Wb[f"{p}.self_attn.k_proj.weight"],
            Wb[f"{p}.self_attn.v_proj.weight"],
        ], dim=0).contiguous()
        o_w = Wb[f"{p}.self_attn.o_proj.weight"].contiguous()
        gu_w = torch.cat([
            Wb[f"{p}.mlp.gate_proj.weight"],
            Wb[f"{p}.mlp.up_proj.weight"],
        ], dim=0).contiguous()
        d_w = Wb[f"{p}.mlp.down_proj.weight"].contiguous()
        if use_fi:
            out.append({
                "qkv": _FlashInferFP4Linear(qkv_w, backend="b12x"),
                "o": _FlashInferFP4Linear(o_w, backend="b12x"),
                "gate_up": _FlashInferFP4Linear(gu_w, backend="b12x"),
                "down": _FlashInferFP4Linear(d_w, backend="b12x"),
            })
        elif use_mma:
            out.append({
                "qkv": _NVFP4ChannelLinear(qkv_w),
                "o": _NVFP4ChannelLinear(o_w),
                "gate_up": _NVFP4ChannelLinear(gu_w),
                "down": _NVFP4ChannelLinear(d_w),
            })
        elif use_fp8:
            out.append({
                "qkv": _FP8ChannelLinear(qkv_w),
                "o": _FP8ChannelLinear(o_w),
                "gate_up": _FP8ChannelLinear(gu_w),
                "down": _FP8ChannelLinear(d_w),
            })
        elif proj_mode != "1":
            out.append({
                "qkv": lambda x, w=qkv_w: F.linear(x, w),
                "o": lambda x, w=o_w: F.linear(x, w),
                "gate_up": lambda x, w=gu_w: F.linear(x, w),
                "down": lambda x, w=d_w: F.linear(x, w),
            })
        else:
            return None, "nvfp4_w4a16"
    tag = "nvfp4_fi" if use_fi else ("nvfp4_mma" if use_mma else ("fp8_fused" if use_fp8 else "bf16_fused"))
    return out, tag


def build_dflash2_head(srv, cfg, loaded, path: str, log=print) -> tuple[str, Inkling2DFlash2Head]:
    """Build or reuse shared DFlash2 weights and attach a per-slot `Inkling2DFlash2Head`."""
    dev = str(loaded.W["embed_tokens.weight"].device)
    dt = loaded.W["embed_tokens.weight"].dtype
    raw_proj = (_S.get("INKLING2_DFLASH2_NVFP4", "fp8") or "fp8").strip().lower()
    proj_mode = raw_proj if dev.startswith("cuda") else "0"
    nvfp4_proj = proj_mode == "1"
    head_mode = (_S.get("INKLING2_DFLASH2_HEAD", "nvfp4") or "bf16").lower() if dev.startswith("cuda") else "bf16"
    use_embed_norm = _S.get("INKLING2_DFLASH2_EMBED_NORM", "1") == "1"

    cache_key = (os.path.abspath(path), dev, proj_mode, head_mode, use_embed_norm, id(loaded))
    cached = _SHARED_DFLASH2.get(cache_key)
    if cached is None:
        with open(os.path.join(path, "config.json")) as f:
            raw = json.load(f)
        if "DFlash2DraftModel" not in (raw.get("architectures") or []):
            raise ValueError(f"{path}: not a DFlash2 draft ({raw.get('architectures')})")
        dcfg = _InklingDFlash2Config(DFlash2Config(raw), raw)
        if dcfg.hidden_size != cfg.hidden_size:
            raise ValueError(f"DFlash2 hidden {dcfg.hidden_size} != target {cfg.hidden_size}")
        if dcfg.vocab_size not in (cfg.vocab_size, cfg.padded_vocab_size):
            raise ValueError(f"DFlash2 vocab {dcfg.vocab_size} != target {cfg.vocab_size}/{cfg.padded_vocab_size}")

        Wb = load_weights(path, dev)
        fused_projs, proj_tag = _build_fused_projs(Wb, dcfg.num_hidden_layers, proj_mode, dev)
        W = Wb
        if nvfp4_proj and fused_projs is None:
            W = quantise_projections(Wb, dcfg.num_hidden_layers, key=f"{path}:{dev}")

        vu = int(cfg.unpadded_vocab_size)
        lm_w = loaded.W["lm_head.weight"]
        unembed_w = lm_w[:vu].contiguous() if lm_w.shape[0] > vu else lm_w

        if head_mode == "nvfp4" and _use_flashinfer_sm12x(dev):
            h_fi = _FlashInferFP4Linear(unembed_w, backend="cutlass")
            head_tag = "nvfp4_fi"

            def head_fn(rows: torch.Tensor) -> torch.Tensor:
                return h_fi(rows)
        elif head_mode == "nvfp4":
            from tools.head_gemv import head_to_nvfp4
            from tools.nvfp4_linear import nvfp4_matmul

            h_nv = head_to_nvfp4(unembed_w)
            head_tag = "nvfp4_w4a16"

            def head_fn(rows: torch.Tensor) -> torch.Tensor:
                return nvfp4_matmul(rows.contiguous(), h_nv)
        elif head_mode == "fp8":
            from tools.head_gemv import head_matmul_fp8, quantize_head_fp8

            h_fp8 = quantize_head_fp8(unembed_w)
            head_tag = "fp8"

            def head_fn(rows: torch.Tensor) -> torch.Tensor:
                return head_matmul_fp8(rows.contiguous(), h_fp8)
        else:
            head_tag = "bf16"

            def head_fn(rows: torch.Tensor) -> torch.Tensor:
                return F.linear(rows.contiguous(), unembed_w)

        embed_norm = loaded.W.get("embed_tokens.embed_norm.weight") if use_embed_norm else None
        model = Inkling2DFlash2Model(
            dcfg,
            W,
            loaded.W["embed_tokens.weight"],
            head_fn,
            embed_norm=embed_norm,
            embed_eps=cfg.rms_norm_eps,
            kv_from=Wb,
            fused_projs=fused_projs,
        )
        tap_keys = tuple(int(k) for k in dcfg.target_layer_ids)
        log(
            f"[dflash2] Inkling-2 {path}: {dcfg.num_hidden_layers}L, block={dcfg.block_size}, "
            f"window={dcfg.window}, taps={list(tap_keys)}, softcap={dcfg.final_logit_softcapping} "
            f"({dcfg.selector_softcap_mode}), proj={proj_tag}, head={head_tag}"
        )
        cached = (model, tap_keys)
        _SHARED_DFLASH2[cache_key] = cached

    model, tap_keys = cached
    _attach_taps(srv, tap_keys, cfg.hidden_size, loaded.W["embed_tokens.weight"].device, dt)
    graph_on = dev.startswith("cuda") and _S.get("INKLING2_GRAPHS", "1") == "1"
    head = Inkling2DFlash2Head(srv, model, tap_keys, graph=graph_on)
    return "dflash2", head
