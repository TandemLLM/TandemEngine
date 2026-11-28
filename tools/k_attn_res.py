"""Model-neutral fused Block AttnRes + Rank-64 Tanh Message Gate reference & Triton kernels."""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F


def attn_res_reference(blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor,
                       normalize_values: bool = True, eps: float = 1e-6) -> tuple[torch.Tensor, ...]:
    stacked = torch.stack(list(blocks) + [partial], dim=-2).float()
    if normalize_values:
        vals = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    else:
        vals = stacked
    q = query.float().view(-1, stacked.shape[-1])
    logits = torch.matmul(vals, q.t()) * (stacked.shape[-1] ** -0.5)
    weights = F.softmax(logits.transpose(-1, -2), dim=-1)
    return torch.matmul(weights, vals).unbind(-2)


def msg_gate_reference(h: torch.Tensor, msg: torch.Tensor, down_w: torch.Tensor,
                       forget_w: torch.Tensor, gain_w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    hf, mf = h.float(), msg.float()
    hn = hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + eps)
    mn = mf * torch.rsqrt(mf.square().mean(-1, keepdim=True) + eps)
    lat = F.linear(torch.cat([hn, mn], dim=-1).to(down_w.dtype), down_w).float()
    return (1.0 - torch.tanh(F.linear(lat, forget_w.float()))) * hf + torch.tanh(F.linear(lat, gain_w.float())) * mf


@functools.lru_cache(maxsize=1)
def _triton_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def _msg_mix_kernel(h_ptr, m_ptr, f_ptr, g_ptr, out_ptr, H, BLOCK_H: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        hv = tl.load(h_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        mv = tl.load(m_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        fv = tl.math.tanh(tl.load(f_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32))
        gv = tl.math.tanh(tl.load(g_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32))
        out = (1.0 - fv) * hv + gv * mv
        tl.store(out_ptr + row * H + offs, out, mask=mask)

    return _msg_mix_kernel


__all__ = ["attn_res_reference", "msg_gate_reference"]
