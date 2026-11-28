"""Model-neutral static & dynamic k-tap short convolution reference & sm_121a Triton kernels."""

from __future__ import annotations

import functools
import math

import torch


def sconv_static_reference(x: torch.Tensor, state: torch.Tensor, w_conv: torch.Tensor,
                           csrc: torch.Tensor, taps: int = 4) -> torch.Tensor:
    S = taps - 1
    dt = x.dtype
    xf = x.float()
    cat = torch.cat([state.float(), xf], dim=0)
    idx = torch.where(csrc >= 0, S + csrc, -1 - csrc).long()
    prev = cat.index_select(0, idx.reshape(-1)).view(xf.shape[0], S, xf.shape[1])
    win = torch.cat([prev, xf.unsqueeze(1)], dim=1)
    wc = w_conv.float().reshape(xf.shape[1], taps).t()
    return (((win * wc.unsqueeze(0)).sum(dim=1) + xf) / math.sqrt(taps + 1)).to(dt)


def sconv_dynamic_reference(x: torch.Tensor, dyn_w: torch.Tensor, state: torch.Tensor,
                            static_w: torch.Tensor, num_heads: int, csrc: torch.Tensor,
                            taps: int = 4) -> torch.Tensor:
    S = taps - 1
    M, C = x.shape
    dt = x.dtype
    weights = static_w.float().t().view(num_heads, C // num_heads, taps) + dyn_w.float().view(M, num_heads, 1, taps)
    xf = x.float()
    cat = torch.cat([state.float(), xf], dim=0)
    idx = torch.where(csrc >= 0, S + csrc, -1 - csrc).long()
    prev = cat.index_select(0, idx.reshape(-1)).view(M, S, C)
    win_lag = torch.cat([prev, xf.unsqueeze(1)], dim=1).flip(1).permute(0, 2, 1).contiguous().view(
        M, num_heads, C // num_heads, taps
    )
    conv_out = (win_lag * weights).sum(dim=-1).reshape(M, C)
    return ((conv_out + xf) / math.sqrt(2 * taps + 1)).to(dt)


@functools.lru_cache(maxsize=1)
def _triton_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def _sconv_static_row_kernel(
        x_ptr, state_ptr, w_ptr, csrc_ptr, out_ptr,
        C, inv_scale,
        S: tl.constexpr, TAPS: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0)
        cb = tl.program_id(1)
        offs = cb * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = offs < C
        cur = tl.load(x_ptr + row * C + offs, mask=mask, other=0.0).to(tl.float32)
        acc = cur * tl.load(w_ptr + offs * TAPS + (TAPS - 1), mask=mask, other=0.0).to(tl.float32)
        for k in range(S):
            src = tl.load(csrc_ptr + row * S + k)
            val = tl.where(
                src >= 0,
                tl.load(x_ptr + tl.maximum(src, 0) * C + offs, mask=mask, other=0.0).to(tl.float32),
                tl.load(state_ptr + (-1 - tl.minimum(src, -1)) * C + offs, mask=mask, other=0.0).to(tl.float32),
            )
            acc += val * tl.load(w_ptr + offs * TAPS + k, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * C + offs, (acc + cur) * inv_scale, mask=mask)

    return _sconv_static_row_kernel


__all__ = ["sconv_dynamic_reference", "sconv_static_reference"]
