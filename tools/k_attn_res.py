"""Model-neutral fused Block AttnRes + Rank-64 Tanh Message Gate + Row-Invariant RMSNorm / L2Clip kernels."""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:  # noqa: BLE001
    HAVE_TRITON = False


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


if HAVE_TRITON:

    @triton.jit
    def _rms_norm_kernel(
        X, W, Y,
        s_x, s_y, D, eps,
        HAS_W: tl.constexpr, OUT_BF16: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        xf = tl.load(X + row * s_x + offs, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(xf * xf, axis=0) / D
        y = xf * tl.rsqrt(var + eps)
        if HAS_W:
            w = tl.load(W + offs, mask=mask, other=0.0).to(tl.float32)
            y = y * w
        if OUT_BF16:
            tl.store(Y + row * s_y + offs, y.to(tl.bfloat16), mask=mask)
        else:
            tl.store(Y + row * s_y + offs, y, mask=mask)

    @triton.jit
    def _qk_clip_log_kernel(
        X, S, POS, Y,
        s_xm, s_xh, s_ym, s_yh,
        D, thr, alpha, inv_floor,
        HAS_SCALE: tl.constexpr, LOG_SCALE: tl.constexpr, OUT_BF16: tl.constexpr,
        H: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        m = tl.program_id(0)
        h = tl.program_id(1)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        v = tl.load(X + m * s_xm + h * s_xh + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_SCALE:
            sc = tl.load(S + h * D + offs, mask=mask, other=1.0).to(tl.float32)
            v = v * sc
        n = tl.sqrt(tl.sum(v * v, axis=0))
        scale = tl.minimum(thr / (n + 1e-6), 1.0)
        v = v * scale
        if LOG_SCALE:
            p = tl.load(POS + m).to(tl.float32) + 1.0
            ratio = tl.maximum(p * inv_floor, 1.0)
            v = v * (1.0 + alpha * tl.log(ratio))
        if OUT_BF16:
            tl.store(Y + m * s_ym + h * s_yh + offs, v.to(tl.bfloat16), mask=mask)
        else:
            tl.store(Y + m * s_ym + h * s_yh + offs, v, mask=mask)

    @triton.jit
    def _attn_res_kernel(
        VALS, QUERY, OUT,
        s_vm, s_vb, s_qh,
        B, H, Q, scale, eps,
        NORM: tl.constexpr, BLOCK_H: tl.constexpr,
    ):
        m = tl.program_id(0)
        q = tl.program_id(1)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        qv = tl.load(QUERY + q * s_qh + offs, mask=mask, other=0.0).to(tl.float32)
        m_i = -1e38
        l_i = 0.0
        acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        for b in range(B):
            vb = tl.load(VALS + m * s_vm + b * s_vb + offs, mask=mask, other=0.0).to(tl.float32)
            if NORM:
                var = tl.sum(vb * vb, axis=0) / H
                vb = vb * tl.rsqrt(var + eps)
            sb = tl.sum(vb * qv, axis=0) * scale
            m_new = tl.maximum(m_i, sb) if b > 0 else sb
            alpha = tl.exp(m_i - m_new) if b > 0 else 0.0
            wb = tl.exp(sb - m_new)
            l_i = l_i * alpha + wb
            acc = acc * alpha + wb * vb
            m_i = m_new
        tl.store(OUT + (m * Q + q) * H + offs, acc / l_i, mask=mask)

    @triton.jit
    def _rms_cat2_kernel(
        H_PTR, M_PTR, OUT,
        s_hm, s_mm, s_om,
        H, eps,
        OUT_BF16: tl.constexpr, BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        hf = tl.load(H_PTR + row * s_hm + offs, mask=mask, other=0.0).to(tl.float32)
        mf = tl.load(M_PTR + row * s_mm + offs, mask=mask, other=0.0).to(tl.float32)
        hn = hf * tl.rsqrt(tl.sum(hf * hf, axis=0) / H + eps)
        mn = mf * tl.rsqrt(tl.sum(mf * mf, axis=0) / H + eps)
        if OUT_BF16:
            tl.store(OUT + row * s_om + offs, hn.to(tl.bfloat16), mask=mask)
            tl.store(OUT + row * s_om + H + offs, mn.to(tl.bfloat16), mask=mask)
        else:
            tl.store(OUT + row * s_om + offs, hn, mask=mask)
            tl.store(OUT + row * s_om + H + offs, mn, mask=mask)

    @triton.jit
    def _msg_mix_fg_kernel(
        H_PTR, M_PTR, FG_PTR, OUT,
        s_hm, s_mm, s_fg, s_om,
        H,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        hv = tl.load(H_PTR + row * s_hm + offs, mask=mask, other=0.0).to(tl.float32)
        mv = tl.load(M_PTR + row * s_mm + offs, mask=mask, other=0.0).to(tl.float32)
        f_in = tl.load(FG_PTR + row * s_fg + offs, mask=mask, other=0.0).to(tl.float32)
        g_in = tl.load(FG_PTR + row * s_fg + H + offs, mask=mask, other=0.0).to(tl.float32)
        fv = 2.0 * tl.sigmoid(2.0 * f_in) - 1.0
        gv = 2.0 * tl.sigmoid(2.0 * g_in) - 1.0
        tl.store(OUT + row * s_om + offs, (1.0 - fv) * hv + gv * mv, mask=mask)

    @triton.jit
    def _linear_rows_kernel(X, W, Y, M, N, K, s_x, s_w, s_y, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                            F32: tl.constexpr):
        pm = tl.program_id(0)
        pn = tl.program_id(1)
        rows = pm * BM + tl.arange(0, BM)
        cols = pn * BN + tl.arange(0, BN)
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for k0 in range(0, K, BK):
            ks = k0 + tl.arange(0, BK)
            x = tl.load(X + rows[:, None] * s_x + ks[None, :], mask=(rows[:, None] < M) & (ks[None, :] < K), other=0.0)
            w = tl.load(W + cols[:, None] * s_w + ks[None, :], mask=(cols[:, None] < N) & (ks[None, :] < K), other=0.0)
            acc += tl.dot(x, tl.trans(w))
        out = acc if F32 else acc.to(tl.bfloat16)
        tl.store(Y + rows[:, None] * s_y + cols[None, :], out, mask=(rows[:, None] < M) & (cols[None, :] < N))


def rms_norm_row(x: torch.Tensor, weight: torch.Tensor | None = None, eps: float = 1e-6,
                 out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """1-CTA-per-row RMSNorm in FP32 on CUDA: invariant to batch size `M`."""
    dt = out_dtype or x.dtype
    if not (HAVE_TRITON and x.is_cuda):
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
        if weight is not None:
            y = y * weight.float()
        return y.to(dt)
    orig_shape = x.shape
    D = orig_shape[-1]
    x2 = x.contiguous().view(-1, D)
    R = x2.shape[0]
    out_t = torch.float32 if dt == torch.float32 else torch.bfloat16
    y2 = torch.empty((R, D), dtype=out_t, device=x.device)
    if R == 0:
        return y2.view(*orig_shape)
    BD = max(16, triton.next_power_of_2(D))
    nw = 4 if BD <= 1024 else 8
    w_t = weight.contiguous() if weight is not None else x2
    _rms_norm_kernel[(R,)](
        x2, w_t, y2,
        x2.stride(0), y2.stride(0), D, float(eps),
        HAS_W=(weight is not None), OUT_BF16=(out_t == torch.bfloat16), BLOCK_D=BD,
        num_warps=nw,
    )
    out = y2.view(*orig_shape)
    return out if out.dtype == dt else out.to(dt)


def qk_clip_log_row(x: torch.Tensor, thr: float, scale_w: torch.Tensor | None = None,
                    pos: torch.Tensor | None = None, log_alpha: float = 0.0,
                    log_n_floor: int = 128) -> torch.Tensor:
    """1-CTA-per-(row, head) fused scale -> L2 clip -> optional global log_scale in FP32."""
    M, H, D = x.shape
    dt = x.dtype
    if M == 0:
        return x
    assert HAVE_TRITON and x.is_cuda, "qk_clip_log_row requires CUDA + Triton"
    xc = x.contiguous()
    y = torch.empty((M, H, D), dtype=dt, device=x.device)
    BD = max(16, triton.next_power_of_2(D))
    sc_t = scale_w.contiguous() if scale_w is not None else xc
    pos_t = pos.contiguous() if pos is not None else xc
    _qk_clip_log_kernel[(M, H)](
        xc, sc_t, pos_t, y,
        xc.stride(0), xc.stride(1), y.stride(0), y.stride(1),
        D, float(thr), float(log_alpha), 1.0 / float(log_n_floor),
        HAS_SCALE=(scale_w is not None), LOG_SCALE=(pos is not None),
        OUT_BF16=(dt == torch.bfloat16), H=H, BLOCK_D=BD,
        num_warps=1 if BD <= 128 else 4,
    )
    return y


@functools.lru_cache(maxsize=1)
def _triton_kernels():
    @triton.jit
    def _msg_mix_kernel(h_ptr, m_ptr, f_ptr, g_ptr, out_ptr, H, BLOCK_H: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        hv = tl.load(h_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        mv = tl.load(m_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
        fv = 2.0 * tl.sigmoid(2.0 * tl.load(f_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)) - 1.0
        gv = 2.0 * tl.sigmoid(2.0 * tl.load(g_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)) - 1.0
        out = (1.0 - fv) * hv + gv * mv
        tl.store(out_ptr + row * H + offs, out, mask=mask)

    return _msg_mix_kernel


def attn_res_row(stacked: torch.Tensor, query: torch.Tensor, normalize_values: bool = True,
                 eps: float = 1e-6) -> torch.Tensor:
    """1-CTA-per-(row, query) fused Block AttnRes in FP32 (`[M, B, H]`, `[Q, H]` -> `[M, Q, H]`)."""
    M, B, H = stacked.shape
    q2 = query.contiguous().view(-1, H)
    Q = q2.shape[0]
    out = torch.empty((M, Q, H), dtype=torch.float32, device=stacked.device)
    if M == 0:
        return out
    assert HAVE_TRITON and stacked.is_cuda, "attn_res_row requires CUDA + Triton"
    vals = stacked
    do_norm = bool(normalize_values)
    if do_norm and Q > 1:
        vals = rms_norm_row(stacked, None, eps, out_dtype=torch.float32)
        do_norm = False
    vals = vals.contiguous()
    BH = max(16, triton.next_power_of_2(H))
    _attn_res_kernel[(M, Q)](
        vals, q2, out,
        vals.stride(0), vals.stride(1), q2.stride(0),
        B, H, Q, float(H) ** -0.5, float(eps),
        NORM=do_norm, BLOCK_H=BH, num_warps=4 if BH <= 2048 else 8,
    )
    return out


def rms_cat2(h: torch.Tensor, msg: torch.Tensor, eps: float = 1e-6,
             out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """1-CTA-per-row fused unweighted RMSNorm(h) || RMSNorm(msg) into [M, 2*H]."""
    M, H = h.shape
    out = torch.empty((M, 2 * H), dtype=out_dtype, device=h.device)
    if M == 0:
        return out
    assert HAVE_TRITON and h.is_cuda, "rms_cat2 requires CUDA + Triton"
    hc, mc = h.contiguous(), msg.contiguous()
    BH = max(16, triton.next_power_of_2(H))
    _rms_cat2_kernel[(M,)](
        hc, mc, out,
        hc.stride(0), mc.stride(0), out.stride(0),
        H, float(eps), OUT_BF16=(out_dtype == torch.bfloat16), BLOCK_H=BH,
        num_warps=4 if BH <= 2048 else 8,
    )
    return out


def msg_mix_row(h: torch.Tensor, msg: torch.Tensor, fg_logits: torch.Tensor) -> torch.Tensor:
    """1-CTA-per-row fused (1 - tanh(f)) * h + tanh(g) * msg in FP32."""
    M, H = h.shape
    out = torch.empty((M, H), dtype=torch.float32, device=h.device)
    if M == 0:
        return out
    assert HAVE_TRITON and h.is_cuda, "msg_mix_row requires CUDA + Triton"
    hc, mc, fgc = h.contiguous(), msg.contiguous(), fg_logits.contiguous()
    BH = max(16, triton.next_power_of_2(H))
    _msg_mix_fg_kernel[(M,)](
        hc, mc, fgc, out,
        hc.stride(0), mc.stride(0), fgc.stride(0), out.stride(0),
        H, BLOCK_H=BH, num_warps=4 if BH <= 2048 else 8,
    )
    return out


def linear_rows(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False) -> torch.Tensor:
    """Row-invariant BF16 linear `x @ w.T` for small batches (16-row Tensor Core tiles, exact K order)."""
    M, K = x.shape
    N = w.shape[0]
    dt = torch.float32 if f32 else x.dtype
    y = torch.empty((M, N), dtype=dt, device=x.device) if out is None else out
    if M == 0 or N == 0:
        return y
    assert HAVE_TRITON and x.is_cuda, "linear_rows requires CUDA + Triton"
    xc, wc = x.contiguous(), w.contiguous()
    BN = 32 if N < 64 else (128 if N >= 8192 else 64)
    _linear_rows_kernel[(triton.cdiv(M, 16), triton.cdiv(N, BN))](
        xc, wc, y, M, N, K, xc.stride(0), wc.stride(0), y.stride(0),
        BM=16, BN=BN, BK=64, F32=bool(f32), num_warps=4, num_stages=2,
    )
    return y


__all__ = [
    "attn_res_reference",
    "attn_res_row",
    "linear_rows",
    "msg_gate_reference",
    "msg_mix_row",
    "qk_clip_log_row",
    "rms_cat2",
    "rms_norm_row",
]
