"""Model-neutral RoPE-only GQA prep, row-invariant GQA attention, add+RMSNorm, and SwiGLU kernels.

Shared tools module (`tools/k_rope_prep.py`) for GQA families without QK-norm (standard full-head NeoX
`rotate_half` RoPE, `add_rms` with `weight` not `1 + weight`, `attn_rows` with fixed 512-key split-combine
for `REP = Hq // Hk <= 16`, and `enable_gqa` FlashAttention chunk path). Every GPU kernel has an exact
row-wise CPU reference (`M=1 == M=K` bitwise on both CPU and CUDA).
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:  # noqa: BLE001 (CPU hosts without Triton)
    HAVE_TRITON = False

#: Fixed split size for `attn_rows` so context-class changes never move a row's bits.
CHUNK = 512
#: Max query heads per KV head (`Hq // Hk <= BM`); `BM = 16` gives 100% tensor-core row fill at 16:1 GQA.
BM = 16
#: Ancestor slots per verify row (64 verify rows + 1 anchor; matches BLOCK_ROWS = 64).
ANC = 65
#: Triton's CPU interpreter has broken bf16 `tl.dot`; use fp32 dots under `TRITON_INTERPRET=1`.
DOT32 = os.environ.get("TRITON_INTERPRET") == "1"

#: Cached probe of whether PyTorch FlashAttention accepts `enable_gqa=True` on this CUDA device.
FLASH_GQA: bool | None = None


def classes(max_len: int) -> list[int]:
    """Attention split classes: doubling from 4 chunks (2,048 keys) until covering `max_len`."""
    out, n = [], 4
    while True:
        out.append(n)
        if n * CHUNK >= max_len:
            return out
        n *= 2


def class_of(rows: int, max_len: int) -> int:
    """Smallest split class whose `CHUNK`-key programs cover `rows` visible keys."""
    for n in classes(max(int(max_len), int(rows))):
        if n * CHUNK >= rows:
            return n
    raise ValueError(f"{rows} keys exceed window {max_len}")


def rope_tables(max_len: int, head_dim: int, theta: float, device,
                dtype: torch.dtype = torch.bfloat16) -> tuple[torch.Tensor, torch.Tensor]:
    """NeoX full-head rotary tables `(cos, sin)` of shape `[max_len, head_dim]` in `dtype`."""
    inv_freq = 1.0 / (float(theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    pos = torch.arange(int(max_len), dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype).contiguous(), emb.sin().to(dtype).contiguous()


if HAVE_TRITON:

    @triton.jit
    def _rne(x):
        """Exact round-to-nearest-even fp32 value of `bf16(x)` via integer bit ops (prevents compiler folding)."""
        u = x.to(tl.uint32, bitcast=True)
        r = (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16).to(tl.float32, bitcast=True)
        return tl.where(x != x, x, r)

    @triton.jit
    def _add_rms(H_IN, D_IN, H_OUT, N_OUT, W, eps, N: tl.constexpr, BLOCK: tl.constexpr, ADD: tl.constexpr):
        r = tl.program_id(0)
        o = tl.arange(0, BLOCK)
        m = o < N
        h = tl.load(H_IN + r * N + o, mask=m, other=0.0)
        if ADD:
            d = tl.load(D_IN + r * N + o, mask=m, other=0.0)
            h = (h.to(tl.float32) + d.to(tl.float32)).to(tl.bfloat16)
            tl.store(H_OUT + r * N + o, h, mask=m)
        hf = h.to(tl.float32)
        var = tl.sum(hf * hf, 0) / N
        nrm = (hf * tl.rsqrt(var + eps)).to(tl.bfloat16)
        w = tl.load(W + o, mask=m, other=0.0)
        tl.store(N_OUT + r * N + o, (nrm.to(tl.float32) * w.to(tl.float32)).to(tl.bfloat16), mask=m)

    @triton.jit
    def _silu_mul(GU, OUT, I: tl.constexpr, BLOCK: tl.constexpr):
        r = tl.program_id(0)
        c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = c < I
        g = tl.load(GU + r * (2 * I) + c, mask=m, other=0.0).to(tl.float32)
        u = tl.load(GU + r * (2 * I) + I + c, mask=m, other=0.0).to(tl.float32)
        sg = _rne(g * tl.sigmoid(g))
        tl.store(OUT + r * I + c, (sg * u).to(tl.bfloat16), mask=m)

    @triton.jit
    def _moe_bf16_gu(X, s_x, IDS, W13, A, S: tl.constexpr, H: tl.constexpr, I: tl.constexpr,
                     BN: tl.constexpr, BK: tl.constexpr):
        p = tl.program_id(0).to(tl.int64)
        nb = tl.program_id(1).to(tl.int64)
        row = p // S
        e = tl.load(IDS + p).to(tl.int64)
        n = nb * BN + tl.arange(0, BN)
        nmask = n < I
        g = tl.zeros([BN], dtype=tl.float32)
        u = tl.zeros([BN], dtype=tl.float32)
        wb = W13 + e * (2 * I * H)
        for k0 in range(0, H, BK):
            k = k0 + tl.arange(0, BK)
            kmask = k < H
            xv = tl.load(X + row * s_x + k, mask=kmask, other=0.0).to(tl.float32)
            wg = tl.load(wb + n[:, None] * H + k[None, :], mask=nmask[:, None] & kmask[None, :], other=0.0).to(tl.float32)
            wu = tl.load(wb + (I + n[:, None]) * H + k[None, :], mask=nmask[:, None] & kmask[None, :], other=0.0).to(tl.float32)
            g += tl.sum(wg * xv[None, :], axis=1)
            u += tl.sum(wu * xv[None, :], axis=1)
        gb = g.to(tl.bfloat16).to(tl.float32)
        sl = _rne(gb * tl.sigmoid(gb))
        tl.store(A + p * I + n, (sl * u.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16), mask=nmask)

    @triton.jit
    def _moe_bf16_down(A, IDS, W2, YD, S: tl.constexpr, H: tl.constexpr, I: tl.constexpr,
                       BN: tl.constexpr, BK: tl.constexpr):
        p = tl.program_id(0).to(tl.int64)
        nb = tl.program_id(1).to(tl.int64)
        e = tl.load(IDS + p).to(tl.int64)
        n = nb * BN + tl.arange(0, BN)
        nmask = n < H
        acc = tl.zeros([BN], dtype=tl.float32)
        wb = W2 + e * (H * I)
        for k0 in range(0, I, BK):
            k = k0 + tl.arange(0, BK)
            kmask = k < I
            av = tl.load(A + p * I + k, mask=kmask, other=0.0).to(tl.float32)
            wv = tl.load(wb + n[:, None] * I + k[None, :], mask=nmask[:, None] & kmask[None, :], other=0.0).to(tl.float32)
            acc += tl.sum(wv * av[None, :], axis=1)
        tl.store(YD + p * H + n, acc, mask=nmask)

    @triton.jit
    def _moe_combine_rows(YD, WTS, OUT, S: tl.constexpr, H: tl.constexpr, BH: tl.constexpr):
        m = tl.program_id(0).to(tl.int64)
        hb = tl.program_id(1).to(tl.int64)
        h = hb * BH + tl.arange(0, BH)
        hmask = h < H
        acc = tl.zeros([BH], dtype=tl.float32)
        for s in range(0, S):
            w = tl.load(WTS + m * S + s).to(tl.float32)
            y = tl.load(YD + (m * S + s) * H + h, mask=hmask, other=0.0).to(tl.float32)
            acc += y * w
        tl.store(OUT + m * H + h, acc.to(tl.bfloat16), mask=hmask)

    @triton.jit
    def _fp32_linear_rows(X, W, Y, M, N, K: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
        r = tl.program_id(0).to(tl.int64)
        nb = tl.program_id(1).to(tl.int64)
        ns = nb * BN + tl.arange(0, BN)
        nmask = ns < N
        acc = tl.zeros([BN], dtype=tl.float32)
        for k0 in range(0, K, BK):
            ks = k0 + tl.arange(0, BK)
            kmask = ks < K
            xv = tl.load(X + r * K + ks, mask=kmask, other=0.0).to(tl.float32)
            wv = tl.load(W + ns[:, None] * K + ks[None, :], mask=nmask[:, None] & kmask[None, :], other=0.0).to(tl.float32)
            acc += tl.sum(wv * xv[None, :], axis=1)
        tl.store(Y + r * N + ns, acc, mask=nmask)

    @triton.jit
    def _qk_rope_prep(QKV, s_qkv, POS, SLOT, COS, SIN, Q, KC, VC, s_kh, s_kn, s_vh, s_vn,
                      HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr):
        r = tl.program_id(0).to(tl.int64)
        hh = tl.program_id(1)
        HALF: tl.constexpr = D // 2
        o = tl.arange(0, HALF)
        pos = tl.load(POS + r).to(tl.int64)
        is_q = hh < HQ
        off = tl.where(is_q, hh * D, HQ * D + (hh - HQ) * D)
        x1 = tl.load(QKV + r * s_qkv + off + o).to(tl.float32)
        x2 = tl.load(QKV + r * s_qkv + off + HALF + o).to(tl.float32)
        c1 = tl.load(COS + pos * D + o).to(tl.float32)
        c2 = tl.load(COS + pos * D + HALF + o).to(tl.float32)
        s1 = tl.load(SIN + pos * D + o).to(tl.float32)
        s2 = tl.load(SIN + pos * D + HALF + o).to(tl.float32)
        o1 = (_rne(x1 * c1) + _rne((-x2) * s1)).to(tl.bfloat16)
        o2 = (_rne(x2 * c2) + _rne(x1 * s2)).to(tl.bfloat16)
        if hh < HQ:
            tl.store(Q + (r * HQ + hh) * D + o, o1)
            tl.store(Q + (r * HQ + hh) * D + HALF + o, o2)
        else:
            kvh = hh - HQ
            slot = tl.load(SLOT + r).to(tl.int64)
            tl.store(KC + kvh * s_kh + slot * s_kn + o, o1)
            tl.store(KC + kvh * s_kh + slot * s_kn + HALF + o, o2)
            voff = HQ * D + HK * D + kvh * D
            tl.store(VC + kvh * s_vh + slot * s_vn + o, tl.load(QKV + r * s_qkv + voff + o))
            tl.store(VC + kvh * s_vh + slot * s_vn + HALF + o, tl.load(QKV + r * s_qkv + voff + HALF + o))

    @triton.jit
    def _attn_split(Q, K, V, CTL, s_ctl, ANCT, s_anc, PM, PL, PACC, s_kh, s_kn, s_vh, s_vn, KS, VS, s_sh,
                    SCALE: tl.constexpr, REP: tl.constexpr, D: tl.constexpr, HQ: tl.constexpr, HK: tl.constexpr,
                    BM_: tl.constexpr, BN: tl.constexpr, CHUNK_: tl.constexpr, NS: tl.constexpr,
                    DOT32_: tl.constexpr, FP8: tl.constexpr = False):
        t = tl.program_id(0)
        kvh = tl.program_id(1)
        sp = tl.program_id(2)
        n = tl.load(CTL + t * s_ctl)
        L = tl.load(CTL + t * s_ctl + 1)
        rows = tl.arange(0, BM_)
        rmask = rows < REP
        qh = kvh * REP + rows
        od = tl.arange(0, D)
        q = tl.load(Q + (t * HQ + qh[:, None]) * D + od[None, :], mask=rmask[:, None], other=0.0)
        c0 = sp * CHUNK_
        c1 = tl.minimum(c0 + CHUNK_, n)
        m_i = tl.full([BM_], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BM_], dtype=tl.float32)
        acc = tl.zeros([BM_, D], dtype=tl.float32)
        for n0 in range(c0, c1, BN):
            cols = n0 + tl.arange(0, BN)
            cmask = cols < c1
            tail = cols >= L
            a = tl.load(ANCT + t * s_anc + (cols - L), mask=cmask & tail, other=0)
            slot = tl.where(tail, a, cols).to(tl.int64)
            if FP8:
                kq = tl.load(K + kvh * s_kh + slot[:, None] * s_kn + od[None, :], mask=cmask[:, None], other=0)
                ksc = tl.load(KS + kvh * s_sh + slot, mask=cmask, other=0.0)
                k = (kq.to(tl.float8e4nv, bitcast=True).to(tl.float32) * ksc[:, None]).to(tl.bfloat16)
            else:
                k = tl.load(K + kvh * s_kh + slot[:, None] * s_kn + od[None, :], mask=cmask[:, None], other=0.0)
            if DOT32_:
                s = tl.dot(q.to(tl.float32), tl.trans(k.to(tl.float32))) * SCALE
            else:
                s = tl.dot(q, tl.trans(k)) * SCALE
            s = tl.where(cmask[None, :] & rmask[:, None], s, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
            p = tl.exp(s - m_safe[:, None])
            alpha = tl.exp(m_i - m_safe)
            l_i = l_i * alpha + tl.sum(p, 1)
            if FP8:
                vq = tl.load(V + kvh * s_vh + slot[:, None] * s_vn + od[None, :], mask=cmask[:, None], other=0)
                vsc = tl.load(VS + kvh * s_sh + slot, mask=cmask, other=0.0)
                v = (vq.to(tl.float8e4nv, bitcast=True).to(tl.float32) * vsc[:, None]).to(tl.bfloat16)
            else:
                v = tl.load(V + kvh * s_vh + slot[:, None] * s_vn + od[None, :], mask=cmask[:, None], other=0.0)
            if DOT32_:
                acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16).to(tl.float32), v.to(tl.float32))
            else:
                acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new
        base = ((t.to(tl.int64) * HK + kvh) * NS + sp) * BM_ + rows
        tl.store(PM + base, m_i)
        tl.store(PL + base, l_i)
        tl.store(PACC + base[:, None] * D + od[None, :], acc)

    @triton.jit
    def _attn_combine(PM, PL, PACC, OUT, REP: tl.constexpr, D: tl.constexpr, HQ: tl.constexpr, HK: tl.constexpr,
                      BM_: tl.constexpr, NS: tl.constexpr):
        t = tl.program_id(0).to(tl.int64)
        qh = tl.program_id(1)
        kvh = qh // REP
        r = qh % REP
        od = tl.arange(0, D)
        b0 = (t * HK + kvh) * NS * BM_ + r
        mx = tl.load(PM + b0)
        for s in range(1, NS):
            mx = tl.maximum(mx, tl.load(PM + b0 + s * BM_))
        mx = tl.where(mx == -float("inf"), 0.0, mx)
        num = tl.zeros([D], dtype=tl.float32)
        den = 0.0
        for s in range(0, NS):
            w = tl.exp(tl.load(PM + b0 + s * BM_) - mx)
            num = num + tl.load(PACC + (b0 + s * BM_) * D + od) * w
            den = den + tl.load(PL + b0 + s * BM_) * w
        o = num / tl.where(den == 0.0, 1.0, den)
        tl.store(OUT + (t * HQ + qh) * D + od, o.to(tl.bfloat16))


# ------------------------------------------------------------------ wrappers + host references
def add_rms_reference(h: torch.Tensor, d: torch.Tensor | None, w: torch.Tensor, eps: float,
                      h_out: torch.Tensor | None = None, n_out: torch.Tensor | None = None):
    """Exact row-wise `(h + d, rms_norm(h + d) * w)` in `h.dtype` (supports both bf16 and fp32)."""
    dt = h.dtype
    if h.shape[0] > 1 and not h.is_cuda:
        hs, ns = [], []
        for i in range(h.shape[0]):
            hi, ni = add_rms_reference(h[i:i + 1], None if d is None else d[i:i + 1], w, eps)
            hs.append(hi)
            ns.append(ni)
        hn = torch.cat(hs, dim=0)
        nn = torch.cat(ns, dim=0)
    else:
        hn = h if d is None else (h.float() + d.float()).to(dt)
        hf = hn.float()
        nrm = (hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + eps)).to(dt)
        nn = (nrm.float() * w.float()).to(dt)
    if h_out is not None and d is not None:
        h_out.copy_(hn)
        hn = h_out
    if n_out is not None:
        n_out.copy_(nn)
        nn = n_out
    return hn, nn


def add_rms(h: torch.Tensor, d: torch.Tensor | None, w: torch.Tensor, eps: float,
            h_out: torch.Tensor | None = None, n_out: torch.Tensor | None = None):
    """Row-invariant fused `(h + d, rms_norm(h + d) * w)`."""
    if not (HAVE_TRITON and h.is_cuda and h.dtype == torch.bfloat16):
        return add_rms_reference(h, d, w, eps, h_out=h_out, n_out=n_out)
    M, N = h.shape
    hn = h if d is None else (torch.empty_like(h) if h_out is None else h_out)
    nn = torch.empty_like(h) if n_out is None else n_out
    _add_rms[(M,)](h, d if d is not None else h, hn, nn, w, eps, N=N,
                   BLOCK=triton.next_power_of_2(N), ADD=d is not None, num_warps=4)
    return hn, nn


def silu_mul_reference(gu: torch.Tensor, I: int) -> torch.Tensor:
    """Row-wise `F.silu(gate) * up` in `gu.dtype`."""
    if gu.shape[0] > 1 and not gu.is_cuda:
        return torch.cat([silu_mul_reference(gu[i:i + 1], I) for i in range(gu.shape[0])], dim=0)
    return F.silu(gu[:, :I]) * gu[:, I:]


def silu_mul(gu: torch.Tensor, I: int) -> torch.Tensor:
    """Row-invariant fused `F.silu(gu[:, :I]) * gu[:, I:]`."""
    if not (HAVE_TRITON and gu.is_cuda and gu.dtype == torch.bfloat16):
        return silu_mul_reference(gu, I)
    M = gu.shape[0]
    out = torch.empty(M, I, dtype=gu.dtype, device=gu.device)
    BLOCK = 256
    _silu_mul[(M, triton.cdiv(I, BLOCK))](gu.contiguous(), out, I=I, BLOCK=BLOCK, num_warps=4)
    return out


def moe_bf16_rows(x: torch.Tensor, ids: torch.Tensor, wts: torch.Tensor,
                  w13: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    """Graph-safe, row-invariant BF16 routed MoE (`M=1 == M=K` bitwise on CUDA)."""
    M, H = int(x.shape[0]), int(x.shape[1])
    S = int(ids.shape[1])
    I = int(w13.shape[1]) // 2
    if M == 0:
        return torch.empty((0, H), dtype=x.dtype, device=x.device)
    P = M * S
    xc = x.contiguous()
    flat_ids = ids.reshape(-1).contiguous()
    wts_f = wts.float().contiguous()
    a = torch.empty((P, I), dtype=torch.bfloat16, device=x.device)
    yd = torch.empty((P, H), dtype=torch.float32, device=x.device)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=x.device)
    BN = 32
    BK = 128
    _moe_bf16_gu[(P, triton.cdiv(I, BN))](
        xc, xc.stride(0), flat_ids, w13.contiguous(), a, S=S, H=H, I=I, BN=BN, BK=BK, num_warps=4,
    )
    _moe_bf16_down[(P, triton.cdiv(H, BN))](
        a, flat_ids, w2.contiguous(), yd, S=S, H=H, I=I, BN=BN, BK=BK, num_warps=4,
    )
    BH = 64
    _moe_combine_rows[(M, triton.cdiv(H, BH))](
        yd, wts_f, out, S=S, H=H, BH=BH, num_warps=2,
    )
    return out


def fp32_linear_rows_reference(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """Row-wise exact fp32 linear `x.float() @ w.float().T`."""
    wf = w.float()
    M, N = int(x.shape[0]), int(wf.shape[0])
    if M == 0:
        y = torch.empty((0, N), dtype=torch.float32, device=x.device)
    elif M == 1:
        y = F.linear(x.float(), wf)
    else:
        y = torch.cat([F.linear(x[i:i + 1].float(), wf) for i in range(M)], dim=0)
    return y if out is None else out.copy_(y)


def fp32_linear_rows(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """Row-invariant fp32 linear (`M=1 == M=K` bitwise on CUDA) for fp32 MoE routers over bf16/fp32 rows."""
    M, K = int(x.shape[0]), int(x.shape[1])
    N = int(w.shape[0])
    if M == 0:
        y = torch.empty((0, N), dtype=torch.float32, device=x.device)
        return y if out is None else out.copy_(y)
    if not (HAVE_TRITON and x.is_cuda):
        return fp32_linear_rows_reference(x, w, out=out)
    y = torch.empty((M, N), dtype=torch.float32, device=x.device) if out is None else out
    BN = 16
    BK = 128
    _fp32_linear_rows[(M, triton.cdiv(N, BN))](
        x.contiguous(), w.contiguous(), y, M, N, K=K, BK=BK, BN=BN, num_warps=4,
    )
    return y


def _rot_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def qk_prep_reference(qkv: torch.Tensor, pos: torch.Tensor, slot: torch.Tensor, qw, kw,
                      cos: torch.Tensor, sin: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor,
                      hq: int, hk: int, eps: float) -> torch.Tensor:
    """Row-wise NeoX RoPE (no QK-norm when `qw is None and kw is None`) + KV cache write."""
    R = qkv.shape[0]
    D = kc.shape[-1]
    dt = qkv.dtype
    q_end = hq * D
    k_end = q_end + hk * D
    q_raw = qkv[:, :q_end].view(R, hq, D)
    k_raw = qkv[:, q_end:k_end].view(R, hk, D)
    v_raw = qkv[:, k_end:k_end + hk * D].view(R, hk, D)
    if qw is not None:
        qf = q_raw.float()
        q_raw = ((qf * torch.rsqrt(qf.square().mean(-1, keepdim=True) + eps)).to(dt).float() * qw.float()).to(dt)
    if kw is not None:
        kf = k_raw.float()
        k_raw = ((kf * torch.rsqrt(kf.square().mean(-1, keepdim=True) + eps)).to(dt).float() * kw.float()).to(dt)
    c = cos.index_select(0, pos.long()).to(dt)
    s = sin.index_select(0, pos.long()).to(dt)
    if R > 1 and not qkv.is_cuda:
        qs, ks = [], []
        for i in range(R):
            ci, si = c[i:i + 1, None, :], s[i:i + 1, None, :]
            qs.append(q_raw[i:i + 1] * ci + _rot_half(q_raw[i:i + 1]) * si)
            ks.append(k_raw[i:i + 1] * ci + _rot_half(k_raw[i:i + 1]) * si)
        q_out = torch.cat(qs, dim=0)
        k_out = torch.cat(ks, dim=0)
    else:
        c1, s1 = c[:, None, :], s[:, None, :]
        q_out = q_raw * c1 + _rot_half(q_raw) * s1
        k_out = k_raw * c1 + _rot_half(k_raw) * s1
    idx = slot.long()
    kc.index_copy_(1, idx, k_out.transpose(0, 1).to(kc.dtype))
    vc.index_copy_(1, idx, v_raw.transpose(0, 1).to(vc.dtype))
    return q_out.contiguous()


def qk_prep(qkv: torch.Tensor, pos: torch.Tensor, slot: torch.Tensor, qw, kw,
            cos: torch.Tensor, sin: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor,
            hq: int, hk: int, eps: float) -> torch.Tensor:
    """Rotate `q` and `k` (NeoX full-head RoPE) and write `k`, `v` into `kc`, `vc` at `slot`."""
    if not (HAVE_TRITON and qkv.is_cuda and qkv.dtype == torch.bfloat16 and qw is None and kw is None):
        return qk_prep_reference(qkv, pos, slot, qw, kw, cos, sin, kc, vc, hq, hk, eps)
    R = qkv.shape[0]
    D = kc.shape[-1]
    q_out = torch.empty(R, hq, D, dtype=qkv.dtype, device=qkv.device)
    _qk_rope_prep[(R, hq + hk)](
        qkv, qkv.stride(0), pos, slot, cos, sin, q_out,
        kc, vc, kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1),
        HQ=hq, HK=hk, D=D, num_warps=4,
    )
    return q_out


def attn_rows_reference(q: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor, ctl: torch.Tensor,
                        anc: torch.Tensor, out: torch.Tensor | None = None,
                        ks: torch.Tensor | None = None, vs: torch.Tensor | None = None) -> torch.Tensor:
    """Row-wise reference GQA attention in fp32 (cast to `q.dtype` at the end)."""
    if ks is not None:
        from tools.kv_fp8 import kv_dequant
        kc, vc = kv_dequant(kc, ks), kv_dequant(vc, vs)
    M, HQ, D = q.shape
    rep = HQ // kc.shape[0]
    rows = []
    for t in range(M):
        n, L = int(ctl[t, 0].item()), int(ctl[t, 1].item())
        pos = torch.arange(n, device=q.device)
        slot = torch.where(pos >= L, anc[t].long()[(pos - L).clamp(min=0, max=anc.shape[1] - 1)], pos)
        k = kc[:, slot].float().repeat_interleave(rep, 0)
        v = vc[:, slot].float().repeat_interleave(rep, 0)
        s = torch.einsum("hd,hnd->hn", q[t].float(), k) * (D ** -0.5)
        rows.append(torch.einsum("hn,hnd->hd", torch.softmax(s, -1), v))
    y = torch.stack(rows).to(q.dtype)
    if out is not None:
        out.copy_(y)
        return out
    return y


def attn_rows(q: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor, ctl: torch.Tensor, anc: torch.Tensor,
              ns: int, bufs: dict | None = None, out: torch.Tensor | None = None,
              ks: torch.Tensor | None = None, vs: torch.Tensor | None = None) -> torch.Tensor:
    """Row-invariant split-combine GQA attention (`M=1 == M=K`, `REP <= 16`, BF16 or FP8 KV)."""
    if not (HAVE_TRITON and q.is_cuda and q.dtype == torch.bfloat16):
        return attn_rows_reference(q, kc, vc, ctl, anc, out=out, ks=ks, vs=vs)
    M, HQ, D = q.shape
    HK = kc.shape[0]
    REP = HQ // HK
    assert REP <= BM and D == kc.shape[2] and ctl.stride(1) == 1 and anc.stride(1) == 1
    b = (bufs if bufs is not None else {}).setdefault(("attn", ns, M), {})
    if not b:
        n = M * HK * ns * BM
        b["pm"] = torch.empty(n, dtype=torch.float32, device=q.device)
        b["pl"] = torch.empty_like(b["pm"])
        b["pacc"] = torch.empty(n, D, dtype=torch.float32, device=q.device)
    if out is None:
        out = b.setdefault("out", torch.empty(M, HQ, D, dtype=torch.bfloat16, device=q.device))
    fp8 = ks is not None
    assert not fp8 or (kc.dtype == vc.dtype == torch.uint8 and ks.stride() == vs.stride() and ks.stride(1) == 1)
    _attn_split[(M, HK, ns)](
        q, kc, vc, ctl, ctl.stride(0), anc, anc.stride(0), b["pm"], b["pl"], b["pacc"],
        kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1),
        ks if fp8 else b["pm"], vs if fp8 else b["pm"], ks.stride(0) if fp8 else 0,
        SCALE=D ** -0.5, REP=REP, D=D, HQ=HQ, HK=HK, BM_=BM, BN=32, CHUNK_=CHUNK, NS=ns,
        DOT32_=DOT32, num_warps=4, num_stages=2, FP8=fp8,
    )
    _attn_combine[(M, HQ)](
        b["pm"], b["pl"], b["pacc"], out,
        REP=REP, D=D, HQ=HQ, HK=HK, BM_=BM, NS=ns, num_warps=1,
    )
    return out


def chunk_attention(qh: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor | None:
    """`AttnGQA` chunk hook: FlashAttention `enable_gqa=True` on CUDA (None on CPU -> SDPA fallback)."""
    global FLASH_GQA
    if not qh.is_cuda or FLASH_GQA is False:
        return None
    Hq, Hk = qh.shape[1], k.shape[1]
    if Hq == Hk:
        return None
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.attention.bias import causal_lower_right
    T, KV = qh.shape[2], k.shape[2]
    one = (T == 1)
    try:
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            oo = F.scaled_dot_product_attention(
                torch.cat([qh, qh], dim=2) if one else qh,
                k, v,
                attn_mask=None if one else causal_lower_right(T, KV),
                enable_gqa=True,
            )
        FLASH_GQA = True
        return oo[:, :, 1:] if one else oo
    except RuntimeError:
        FLASH_GQA = False
        return None


__all__ = [
    "ANC",
    "BM",
    "CHUNK",
    "add_rms",
    "add_rms_reference",
    "attn_rows",
    "attn_rows_reference",
    "chunk_attention",
    "class_of",
    "classes",
    "fp32_linear_rows",
    "fp32_linear_rows_reference",
    "moe_bf16_rows",
    "qk_prep",
    "qk_prep_reference",
    "rope_tables",
    "silu_mul",
    "silu_mul_reference",
]
