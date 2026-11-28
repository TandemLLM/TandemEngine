"""Model-neutral L2Clip + Low-Rank RelPos Bias + Dynamic Sink Attention reference & sm_121a Triton kernel."""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F


def rel_sink_attn_reference(qh: torch.Tensor, kh: torch.Tensor, vh: torch.Tensor,
                            rel_h: torch.Tensor, rel_proj: torch.Tensor, sinks: torch.Tensor,
                            q_pos: torch.Tensor, kv_pos: torch.Tensor, rel_extent: int,
                            mask_vis: torch.Tensor | None = None) -> torch.Tensor:
    """Exact softmax attention competing with dynamic per-token sink and low-rank relative position bias."""
    Hq, M, D = qh.shape[1], qh.shape[0], qh.shape[2]
    Hk = kh.shape[0]
    rep = Hq // Hk
    k_rep = kh.repeat_interleave(rep, dim=0)
    v_rep = vh.repeat_interleave(rep, dim=0)
    scores = torch.matmul(qh.transpose(0, 1), k_rep.transpose(-1, -2)) * (D ** -0.5)
    dist = q_pos[:, None] - kv_pos[None, :]
    valid = (dist >= 0) & (dist < rel_extent)
    g_idx = dist.clamp(0, rel_extent - 1).unsqueeze(0).expand(Hq, -1, -1)
    rel_logits = torch.matmul(rel_h.transpose(0, 1), rel_proj.to(rel_h.dtype))
    bias = rel_logits.gather(-1, g_idx).masked_fill(~valid.unsqueeze(0), 0.0)
    scores = scores + bias.to(scores.dtype)
    if mask_vis is not None:
        scores = scores.masked_fill(~mask_vis.unsqueeze(0), float("-inf"))
    s = sinks.transpose(0, 1).unsqueeze(-1).to(scores.dtype)
    probs = F.softmax(torch.cat([scores, s], dim=-1).float(), dim=-1)[..., :-1].to(qh.dtype)
    return torch.matmul(probs, v_rep).transpose(0, 1).contiguous().view(M, Hq * D)


@functools.lru_cache(maxsize=1)
def _triton_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def _sink_scale_online_kernel(
        o_ptr, lse_ptr, sink_ptr, out_ptr,
        M, Hq, D,
        BLOCK_D: tl.constexpr,
    ):
        # Closed-form online-softmax sink absorption: out * sigmoid(lse_keys - sink)
        row = tl.program_id(0)
        head = tl.program_id(1)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        lse = tl.load(lse_ptr + row * Hq + head).to(tl.float32)
        snk = tl.load(sink_ptr + row * Hq + head).to(tl.float32)
        w = tl.sigmoid(lse - snk)
        ov = tl.load(o_ptr + (row * Hq + head) * D + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + (row * Hq + head) * D + offs, ov * w, mask=mask)

    return _sink_scale_online_kernel


__all__ = ["rel_sink_attn_reference"]
