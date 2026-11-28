"""Model-neutral static & dynamic k-tap short convolution reference & sm_121a Triton kernels."""

from __future__ import annotations

import functools
import math

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:  # noqa: BLE001
    HAVE_TRITON = False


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


if HAVE_TRITON:

    @triton.jit
    def _sconv_static_kernel(
        X, STATE, W, CSRC, SCRATCH, OUT,
        s_x, s_st, s_csrc, s_sc, s_out,
        C, inv_scale,
        S: tl.constexpr, TAPS: tl.constexpr, HAS_SCRATCH: tl.constexpr,
        WRITE_ONE: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0)
        cb = tl.program_id(1)
        offs = cb * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = offs < C

        cur = tl.load(X + row * s_x + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_SCRATCH:
            tl.store(SCRATCH + row * s_sc + offs, cur, mask=mask)

        # Load state rows BEFORE shifting when WRITE_ONE (S == 3 typically)
        s0 = tl.load(STATE + 0 * s_st + offs, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(STATE + 1 * s_st + offs, mask=mask, other=0.0).to(tl.float32) if S >= 2 else s0
        s2 = tl.load(STATE + 2 * s_st + offs, mask=mask, other=0.0).to(tl.float32) if S >= 3 else s0

        w_last = tl.load(W + offs * TAPS + (TAPS - 1), mask=mask, other=0.0).to(tl.float32)
        acc = cur * w_last

        for k in tl.static_range(S):
            src = tl.load(CSRC + row * s_csrc + k)
            if WRITE_ONE:
                # For M=1 chain, k=0->s0, k=1->s1, k=2->s2 directly when src < 0
                st_v = s0 if k == 0 else (s1 if k == 1 else s2)
                val = tl.where(src >= 0, cur, st_v)
            else:
                st_idx = -1 - src
                st_v = tl.load(STATE + tl.maximum(st_idx, 0) * s_st + offs, mask=mask & (src < 0), other=0.0).to(tl.float32)
                x_v = tl.load(X + tl.maximum(src, 0) * s_x + offs, mask=mask & (src >= 0), other=0.0).to(tl.float32)
                val = tl.where(src >= 0, x_v, st_v)
            wk = tl.load(W + offs * TAPS + k, mask=mask, other=0.0).to(tl.float32)
            acc += val * wk

        out_v = ((acc + cur) * inv_scale).to(tl.bfloat16)
        tl.store(OUT + row * s_out + offs, out_v, mask=mask)

        if WRITE_ONE:
            if S >= 2:
                tl.store(STATE + 0 * s_st + offs, s1, mask=mask)
            if S >= 3:
                tl.store(STATE + 1 * s_st + offs, s2, mask=mask)
            tl.store(STATE + (S - 1) * s_st + offs, cur, mask=mask)

    @triton.jit
    def _sconv_dynamic_kernel(
        X, DYN_W, STATE, STATIC_W, CSRC, SCRATCH, OUT,
        s_x, s_dw, s_st, s_sw_c, s_sw_t, s_csrc, s_sc, s_out,
        C, HEAD_DIM, inv_scale,
        S: tl.constexpr, TAPS: tl.constexpr, HAS_SCRATCH: tl.constexpr,
        WRITE_ONE: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0)
        cb = tl.program_id(1)
        offs = cb * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = offs < C
        head = offs // HEAD_DIM

        cur = tl.load(X + row * s_x + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_SCRATCH:
            tl.store(SCRATCH + row * s_sc + offs, cur, mask=mask)

        s0 = tl.load(STATE + 0 * s_st + offs, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(STATE + 1 * s_st + offs, mask=mask, other=0.0).to(tl.float32) if S >= 2 else s0
        s2 = tl.load(STATE + 2 * s_st + offs, mask=mask, other=0.0).to(tl.float32) if S >= 3 else s0

        # lag 0 = current token
        sw0 = tl.load(STATIC_W + offs * s_sw_c + 0 * s_sw_t, mask=mask, other=0.0).to(tl.float32)
        dw0 = tl.load(DYN_W + row * s_dw + head * TAPS + 0, mask=mask, other=0.0).to(tl.float32)
        acc = cur * (sw0 + dw0)

        # lag 1..S: lag L corresponds to csrc column (S - L)
        for lag in tl.static_range(1, TAPS):
            k_csrc = S - lag
            src = tl.load(CSRC + row * s_csrc + k_csrc)
            if WRITE_ONE:
                st_v = s0 if k_csrc == 0 else (s1 if k_csrc == 1 else s2)
                val = tl.where(src >= 0, cur, st_v)
            else:
                st_idx = -1 - src
                st_v = tl.load(STATE + tl.maximum(st_idx, 0) * s_st + offs, mask=mask & (src < 0), other=0.0).to(tl.float32)
                x_v = tl.load(X + tl.maximum(src, 0) * s_x + offs, mask=mask & (src >= 0), other=0.0).to(tl.float32)
                val = tl.where(src >= 0, x_v, st_v)
            sw_l = tl.load(STATIC_W + offs * s_sw_c + lag * s_sw_t, mask=mask, other=0.0).to(tl.float32)
            dw_l = tl.load(DYN_W + row * s_dw + head * TAPS + lag, mask=mask, other=0.0).to(tl.float32)
            acc += val * (sw_l + dw_l)

        out_v = ((acc + cur) * inv_scale).to(tl.bfloat16)
        tl.store(OUT + row * s_out + offs, out_v, mask=mask)

        if WRITE_ONE:
            if S >= 2:
                tl.store(STATE + 0 * s_st + offs, s1, mask=mask)
            if S >= 3:
                tl.store(STATE + 1 * s_st + offs, s2, mask=mask)
            tl.store(STATE + (S - 1) * s_st + offs, cur, mask=mask)


def _update_conv_state_chunk(state: torch.Tensor, x: torch.Tensor, S: int) -> None:
    M = x.shape[0]
    if M >= S:
        state.copy_(x[-S:].to(state.dtype))
    elif M > 0:
        state.copy_(torch.cat([state[M:], x.to(state.dtype)], dim=0))


def sconv_static_cuda(
    x: torch.Tensor,
    state: torch.Tensor,
    w_conv: torch.Tensor,
    csrc: torch.Tensor,
    scratch: torch.Tensor | None,
    taps: int,
    write: bool = False,
    update_in_place: bool = False,
) -> torch.Tensor:
    """1-launch fused Triton static short conv (`write and M == 1` shifts state inside the same kernel)."""
    M, C = x.shape
    S = taps - 1
    out = torch.empty((M, C), dtype=x.dtype, device=x.device)
    if M == 0:
        return out
    assert HAVE_TRITON and x.is_cuda and S <= 3 and taps == 4, "sconv_static_cuda supports CUDA taps=4"
    xc = x.contiguous()
    w2 = w_conv.reshape(C, taps).contiguous()
    sc_ptr = scratch if scratch is not None else xc
    sc_stride = scratch.stride(0) if scratch is not None else xc.stride(0)
    write_one = bool(write and M == 1)
    BLOCK_C = 256
    _sconv_static_kernel[(M, triton.cdiv(C, BLOCK_C))](
        xc, state, w2, csrc, sc_ptr, out,
        xc.stride(0), state.stride(0), csrc.stride(0), sc_stride, out.stride(0),
        C, 1.0 / math.sqrt(taps + 1),
        S=S, TAPS=taps, HAS_SCRATCH=(scratch is not None), WRITE_ONE=write_one, BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    if update_in_place and not write_one:
        _update_conv_state_chunk(state, xc, S)
    return out


def sconv_dynamic_cuda(
    x: torch.Tensor,
    dyn_w: torch.Tensor,
    state: torch.Tensor,
    static_w: torch.Tensor,
    num_heads: int,
    csrc: torch.Tensor,
    scratch: torch.Tensor | None,
    taps: int,
    write: bool = False,
    update_in_place: bool = False,
) -> torch.Tensor:
    """1-launch fused Triton dynamic short conv (`write and M == 1` shifts state inside the same kernel)."""
    M, C = x.shape
    S = taps - 1
    out = torch.empty((M, C), dtype=x.dtype, device=x.device)
    if M == 0:
        return out
    assert HAVE_TRITON and x.is_cuda and S <= 3 and taps == 4, "sconv_dynamic_cuda supports CUDA taps=4"
    xc = x.contiguous()
    dw = dyn_w.contiguous()
    if static_w.shape[0] == taps:
        s_sw_c, s_sw_t = static_w.stride(1), static_w.stride(0)
    else:
        s_sw_c, s_sw_t = static_w.stride(0), static_w.stride(1)
    sc_ptr = scratch if scratch is not None else xc
    sc_stride = scratch.stride(0) if scratch is not None else xc.stride(0)
    write_one = bool(write and M == 1)
    BLOCK_C = 256
    _sconv_dynamic_kernel[(M, triton.cdiv(C, BLOCK_C))](
        xc, dw, state, static_w, csrc, sc_ptr, out,
        xc.stride(0), dw.stride(0), state.stride(0), s_sw_c, s_sw_t, csrc.stride(0), sc_stride, out.stride(0),
        C, C // num_heads, 1.0 / math.sqrt(2 * taps + 1),
        S=S, TAPS=taps, HAS_SCRATCH=(scratch is not None), WRITE_ONE=write_one, BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    if update_in_place and not write_one:
        _update_conv_state_chunk(state, xc, S)
    return out


__all__ = ["sconv_dynamic_cuda", "sconv_dynamic_reference", "sconv_static_cuda", "sconv_static_reference"]
