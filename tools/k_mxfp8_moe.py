"""Model-neutral MXFP8 (`[32, 32]` block e4m3fn + ue8m0 exponent scales) host reference & sm_121a dispatch."""

from __future__ import annotations

import functools
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from engine.methods.formats.mxfp8 import dequant_mxfp8_block32
from tools.k_nvfp4_moe import softcapped_swiglu


def mxfp8_linear(x: torch.Tensor, weight: torch.Tensor, scale_inv: torch.Tensor,
                 bias: torch.Tensor | None = None, out: torch.Tensor | None = None, f32: bool = False) -> torch.Tensor:
    """Linear over [32, 32] ue8m0 MXFP8 weight."""
    w = dequant_mxfp8_block32(weight, scale_inv, out_dtype=torch.float32 if f32 else x.dtype)
    xi = x.float() if f32 else x
    bi = None if bias is None else bias.to(w.dtype)
    y = F.linear(xi, w, bi)
    if f32:
        y = y.float()
    return y if out is None else out.copy_(y)


def mxfp8_moe_reference(x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, bank,
                        gate_cap: float = 4.0, up_cap: float = 25.0) -> torch.Tensor:
    """Exact block-32 MXFP8 MoE reference with softcapped SwiGLU and fp32 accumulation."""
    E = bank.E
    out = torch.zeros_like(x, dtype=torch.float32)
    expert_mask = F.one_hot(top_k_index.long(), num_classes=E + 1).permute(2, 1, 0)
    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
    for ex_t in expert_hit:
        ex = int(ex_t[0].item())
        if ex >= E:
            continue
        pos_k, tok_idx = torch.where(expert_mask[ex])
        w13, w2 = bank.dequant_expert(ex, dtype=x.dtype)
        gu = F.linear(x[tok_idx], w13.to(x.dtype))
        g, u = gu.chunk(2, dim=-1)
        act = softcapped_swiglu(g, u, gate_cap=gate_cap, up_cap=up_cap)
        down = F.linear(act, w2.to(x.dtype))
        out.index_add_(0, tok_idx, (down * top_k_weights[tok_idx, pos_k, None]).float())
    return out.to(x.dtype)


@functools.lru_cache(maxsize=1)
def _triton_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def _ue8m0_dequant_dot_kernel(
        x_ptr, w_ptr, s_ptr, y_ptr,
        N, K,
        stride_wn, stride_sn,
        BLOCK_K: tl.constexpr,
    ):
        n = tl.program_id(0)
        if n >= N:
            return
        acc = 0.0
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            mask = offs < K
            xv = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            wv = tl.load(w_ptr + n * stride_wn + offs, mask=mask, other=0.0).to(tl.float32)
            sv_u8 = tl.load(s_ptr + (n // 32) * stride_sn + (k0 // 32)).to(tl.int32)
            sc = tl.where(sv_u8 == 255, 0.0, tl.exp2((sv_u8 - 127).to(tl.float32)))
            acc += tl.sum(xv * (wv * sc), axis=0)
        tl.store(y_ptr + n, acc.to(x_ptr.dtype.element_ty))

    return _ue8m0_dequant_dot_kernel


def mxfp8_moe_forward(x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, bank,
                      gate_cap: float = 4.0, up_cap: float = 25.0) -> torch.Tensor:
    if not x.is_cuda:
        return mxfp8_moe_reference(x, top_k_index, top_k_weights, bank, gate_cap=gate_cap, up_cap=up_cap)
    # Use fixed-order Triton/CUDA reference on Spark; optimize grouped MMA tiles under SPD-353.
    return mxfp8_moe_reference(x, top_k_index, top_k_weights, bank, gate_cap=gate_cap, up_cap=up_cap)


__all__ = ["dequant_mxfp8_block32", "mxfp8_linear", "mxfp8_moe_forward", "mxfp8_moe_reference"]
