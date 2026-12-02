"""Hy4-flash bit-equal Triton optimizations (SPD-365 / SPD-367).

Kept in a Hy4-only module (registered only in `engine/models/hy4_flash/serving.py` `MODULES`) so
`engine/models/hy4_flash/kernels.py` (which is shared with `bailing_hybrid`) stays untouched.

Every target-path kernel here preserves 0-ULP bit-equality with `kernels.py` and `engine.py`:
  - `mm_big`: `K_.mm` with J-fastest grid `(cdiv(J, BJ), Bn, cdiv(I, BI))`, larger M-tiles (`BI=64/128`),
    and optional fused `out_bf16=True` (same `BK=64` K-order and `BJ=64` tile width -> `kWidth=2`, 0-bit diff).
  - `heads_mm_bf16`: transpose-free `[T, H, K] @ [H, K, J] -> contiguous [T, H, J] bf16` (eliminates fp32
    intermediates and `.contiguous()` transpose copies; `3.8-4.4x` faster on 64-head window layers, 0-bit diff).
  - `mla_rows_opt`: `_mla_rows` with L2-friendly `(head_block, row)` grid order + stride-32 `QT=3` (`93,184 B`)
    and `QT=2` (`74,752 B`) query tiling on full-window rows (`Wn=512`, `BN=32`, runtime loop bounds and masks
    preserving identical software-pipelined step order -> 0-bit diff).
  - `gather_1slot`: single-launch Triton gather replacing PyTorch `torch.where` + fancy indexing for 1-slot
    `ik` and sparse `lat` (`2.7x` faster on 12L sparse `NS=2048`, 0-bit diff).
  - DFly2 helpers (`lse_top2`, `dfly_blk_mix`): draft-only speedups (target verify decides text).
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:  # noqa: BLE001
    HAVE_TRITON = False
try:
    from triton.language.extra.cuda import libdevice as _ld
    from triton.language.random import philox_impl as _philox_impl
except Exception:  # noqa: BLE001
    _ld = None
    _philox_impl = None

from engine.models.hy4_flash import kernels as K_

BK = K_.BK
MLA_HB = K_.MLA_HB
MLA_BN = K_.MLA_BN
MLA_WARPS = K_.MLA_WARPS
MLA_STAGES = K_.MLA_STAGES


def _pow2(n: int) -> int:
    p = 16
    while p < n:
        p *= 2
    return p


def _kb_of(K: int) -> int:
    return min(_pow2(K), 4096)


if HAVE_TRITON:

    # ------------------------------------------------------------------ 1. Large-BI mm (prefill & fused bf16 heads)
    @triton.jit
    def _mm_big_kernel(A, B, C, I, J, K, NB, sa_b, sa_i, sa_k, sb_b, sb_k, sb_j, sc_b, sc_i, sc_j,
                       BI: tl.constexpr, BJ: tl.constexpr, BK_: tl.constexpr, BF16: tl.constexpr,
                       OUT_BF16: tl.constexpr):
        # Grid (cdiv(J, BJ), Bn, cdiv(I, BI)): all J-blocks of (pb, oi) run in the same SM wave -> 1x DRAM read of A!
        oj = tl.program_id(0) * BJ + tl.arange(0, BJ)
        pb = tl.program_id(1).to(tl.int64)
        oi = tl.program_id(2) * BI + tl.arange(0, BI)
        a_ptr = A + pb * sa_b
        b_ptr = B + (pb % NB) * sb_b
        acc = tl.zeros([BI, BJ], dtype=tl.float32)
        for k0 in range(0, K, BK_):
            ok = k0 + tl.arange(0, BK_)
            a = tl.load(a_ptr + oi[:, None].to(tl.int64) * sa_i + ok[None, :].to(tl.int64) * sa_k,
                        mask=(oi[:, None] < I) & (ok[None, :] < K), other=0.0)
            b = tl.load(b_ptr + ok[:, None].to(tl.int64) * sb_k + oj[None, :].to(tl.int64) * sb_j,
                        mask=(ok[:, None] < K) & (oj[None, :] < J), other=0.0)
            if BF16:
                acc += tl.dot(a, b)
            else:
                acc += tl.dot(a.to(tl.float32), b.to(tl.float32))
        val = acc.to(tl.bfloat16) if OUT_BF16 else acc
        tl.store(C + pb * sc_b + oi[:, None].to(tl.int64) * sc_i + oj[None, :].to(tl.int64) * sc_j, val,
                 mask=(oi[:, None] < I) & (oj[None, :] < J))

    # ------------------------------------------------------------------ 2. L2-friendly & stride-32 _mla_rows
    @triton.jit
    def _mla_step(qa, qr, k, kr, cm, m_i, l_i, acc, scale):
        s = tl.dot(qa, tl.trans(k)) + tl.dot(qr, tl.trans(kr))
        s = tl.where(cm[None, :], s * scale, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), k)
        return m_new, l_i, acc

    @triton.jit
    def _mla_rows_swapped(QA, QR, LAT, CTL, SEL, SINK, OUT, heads, scale, s_qa_t, s_qa_h, s_qr_t, s_qr_h, s_lat, s_sel,
                          s_o_t, s_o_h, t_off, R: tl.constexpr, RP: tl.constexpr, HB: tl.constexpr, BN: tl.constexpr):
        """Identical to `K_._mla_rows` with grid `(cdiv(H, HB), T)` so sibling head blocks of row `t` share L2."""
        hb = tl.program_id(0)
        t = t_off + tl.program_id(1).to(tl.int64)
        hs = hb * HB + tl.arange(0, HB)
        hm = hs < heads
        base = tl.load(CTL + t * 3)
        n = tl.load(CTL + t * 3 + 1)
        lst = tl.load(CTL + t * 3 + 2)
        r = tl.arange(0, R)
        rp = tl.arange(0, RP)
        qa = tl.load(QA + t * s_qa_t + hs[:, None].to(tl.int64) * s_qa_h + r[None, :], mask=hm[:, None], other=0.0)
        qr = tl.load(QR + t * s_qr_t + hs[:, None].to(tl.int64) * s_qr_h + rp[None, :], mask=hm[:, None], other=0.0)
        m_i = tl.full([HB], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([HB], dtype=tl.float32)
        acc = tl.zeros([HB, R], dtype=tl.float32)
        for c0 in range(0, n, BN):
            cols = c0 + tl.arange(0, BN)
            cm = cols < n
            sel = tl.load(SEL + t * s_sel + cols, mask=cm & (lst != 0), other=0)
            pos = tl.where(lst != 0, sel, base + cols).to(tl.int64)
            k = tl.load(LAT + pos[:, None] * s_lat + r[None, :], mask=cm[:, None], other=0.0)
            kr = tl.load(LAT + pos[:, None] * s_lat + R + rp[None, :], mask=cm[:, None], other=0.0)
            m_i, l_i, acc = _mla_step(qa, qr, k, kr, cm, m_i, l_i, acc, scale)
        sink = tl.load(SINK + hs, mask=hm, other=0.0)
        mx = tl.maximum(m_i, sink)
        a = tl.exp(m_i - mx)
        o = acc * (a / (l_i * a + tl.exp(sink - mx)))[:, None]
        tl.store(OUT + t * s_o_t + hs[:, None].to(tl.int64) * s_o_h + r[None, :], o.to(tl.bfloat16), mask=hm[:, None])

    @triton.jit
    def _mla_win_q2_exact(QA, QR, LAT, CTL, SINK, OUT, heads, scale, s_qa_t, s_qa_h, s_qr_t, s_qr_h, s_lat,
                          s_o_t, s_o_h, t_start, c_pre, c_mid, c_post,
                          R: tl.constexpr, RP: tl.constexpr, HB: tl.constexpr, BN: tl.constexpr):
        """Stride-32 QT=2 full-window MLA (`74,752 B` SMEM, 0-bit diff vs `K_._mla_rows`).
        Runtime bounds `c_pre/c_mid/c_post` and runtime mask `cm` keep every loop identically software-pipelined."""
        hb = tl.program_id(0)
        g = tl.program_id(1).to(tl.int64)
        t0 = t_start + (g // BN) * (BN * 2) + (g % BN)
        hs = hb * HB + tl.arange(0, HB)
        hm = hs < heads
        r = tl.arange(0, R)
        rp = tl.arange(0, RP)
        b0 = tl.load(CTL + t0 * 3).to(tl.int64)
        qa0 = tl.load(QA + t0 * s_qa_t + hs[:, None].to(tl.int64) * s_qa_h + r[None, :], mask=hm[:, None], other=0.0)
        qr0 = tl.load(QR + t0 * s_qr_t + hs[:, None].to(tl.int64) * s_qr_h + rp[None, :], mask=hm[:, None], other=0.0)
        m0 = tl.full([HB], -float("inf"), dtype=tl.float32)
        l0 = tl.zeros([HB], dtype=tl.float32)
        a0 = tl.zeros([HB, R], dtype=tl.float32)
        for c0 in range(0, c_pre, BN):
            cols = c0 + tl.arange(0, BN)
            cm = cols < c_mid
            pos = (b0 + cols).to(tl.int64)
            k = tl.load(LAT + pos[:, None] * s_lat + r[None, :], mask=cm[:, None], other=0.0)
            kr = tl.load(LAT + pos[:, None] * s_lat + R + rp[None, :], mask=cm[:, None], other=0.0)
            m0, l0, a0 = _mla_step(qa0, qr0, k, kr, cm, m0, l0, a0, scale)
        t1 = t0 + BN
        qa1 = tl.load(QA + t1 * s_qa_t + hs[:, None].to(tl.int64) * s_qa_h + r[None, :], mask=hm[:, None], other=0.0)
        qr1 = tl.load(QR + t1 * s_qr_t + hs[:, None].to(tl.int64) * s_qr_h + rp[None, :], mask=hm[:, None], other=0.0)
        m1 = tl.full([HB], -float("inf"), dtype=tl.float32)
        l1 = tl.zeros([HB], dtype=tl.float32)
        a1 = tl.zeros([HB, R], dtype=tl.float32)
        for c0 in range(c_pre, c_mid, BN):
            cols = c0 + tl.arange(0, BN)
            cm = cols < c_mid
            pos = (b0 + cols).to(tl.int64)
            k = tl.load(LAT + pos[:, None] * s_lat + r[None, :], mask=cm[:, None], other=0.0)
            kr = tl.load(LAT + pos[:, None] * s_lat + R + rp[None, :], mask=cm[:, None], other=0.0)
            m0, l0, a0 = _mla_step(qa0, qr0, k, kr, cm, m0, l0, a0, scale)
            m1, l1, a1 = _mla_step(qa1, qr1, k, kr, cm, m1, l1, a1, scale)
        sink = tl.load(SINK + hs, mask=hm, other=0.0)
        mx0 = tl.maximum(m0, sink)
        ea0 = tl.exp(m0 - mx0)
        o0 = a0 * (ea0 / (l0 * ea0 + tl.exp(sink - mx0)))[:, None]
        tl.store(OUT + t0 * s_o_t + hs[:, None].to(tl.int64) * s_o_h + r[None, :], o0.to(tl.bfloat16), mask=hm[:, None])
        for c0 in range(c_mid, c_post, BN):
            cols = c0 + tl.arange(0, BN)
            cm = cols < c_post
            pos = (b0 + cols).to(tl.int64)
            k = tl.load(LAT + pos[:, None] * s_lat + r[None, :], mask=cm[:, None], other=0.0)
            kr = tl.load(LAT + pos[:, None] * s_lat + R + rp[None, :], mask=cm[:, None], other=0.0)
            m1, l1, a1 = _mla_step(qa1, qr1, k, kr, cm, m1, l1, a1, scale)
        mx1 = tl.maximum(m1, sink)
        ea1 = tl.exp(m1 - mx1)
        o1 = a1 * (ea1 / (l1 * ea1 + tl.exp(sink - mx1)))[:, None]
        tl.store(OUT + t1 * s_o_t + hs[:, None].to(tl.int64) * s_o_h + r[None, :], o1.to(tl.bfloat16), mask=hm[:, None])

    @triton.jit
    def _mla_win_q3_exact(QA, QR, LAT, CTL, SINK, OUT, heads, scale, s_qa_t, s_qa_h, s_qr_t, s_qr_h, s_lat,
                          s_o_t, s_o_h, t_start, c_1, c_2, c_mid, c_p1, c_p2,
                          R: tl.constexpr, RP: tl.constexpr, HB: tl.constexpr, BN: tl.constexpr):
        """Stride-32 QT=3 full-window MLA (`93,184 B` SMEM <= `101,376 B`, 0-bit diff vs `K_._mla_rows`).
        Shares 14 of 16 BN=32 tiles across 3 stride-32 rows, with lazy query loads and early row stores."""
        hb = tl.program_id(0)
        g = tl.program_id(1).to(tl.int64)
        t0 = t_start + (g // BN) * (BN * 3) + (g % BN)
        hs = hb * HB + tl.arange(0, HB)
        hm = hs < heads
        r = tl.arange(0, R)
        rp = tl.arange(0, RP)
        b0 = tl.load(CTL + t0 * 3).to(tl.int64)
        qa0 = tl.load(QA + t0 * s_qa_t + hs[:, None].to(tl.int64) * s_qa_h + r[None, :], mask=hm[:, None], other=0.0)
        qr0 = tl.load(QR + t0 * s_qr_t + hs[:, None].to(tl.int64) * s_qr_h + rp[None, :], mask=hm[:, None], other=0.0)
        m0 = tl.full([HB], -float("inf"), dtype=tl.float32)
        l0 = tl.zeros([HB], dtype=tl.float32)
        a0 = tl.zeros([HB, R], dtype=tl.float32)
        for c0 in range(0, c_1, BN):
            cols = c0 + tl.arange(0, BN)
            cm = cols < c_mid
            pos = (b0 + cols).to(tl.int64)
            k = tl.load(LAT + pos[:, None] * s_lat + r[None, :], mask=cm[:, None], other=0.0)
            kr = tl.load(LAT + pos[:, None] * s_lat + R + rp[None, :], mask=cm[:, None], other=0.0)
            m0, l0, a0 = _mla_step(qa0, qr0, k, kr, cm, m0, l0, a0, scale)
        t1 = t0 + BN
        qa1 = tl.load(QA + t1 * s_qa_t + hs[:, None].to(tl.int64) * s_qa_h + r[None, :], mask=hm[:, None], other=0.0)
        qr1 = tl.load(QR + t1 * s_qr_t + hs[:, None].to(tl.int64) * s_qr_h + rp[None, :], mask=hm[:, None], other=0.0)
        m1 = tl.full([HB], -float("inf"), dtype=tl.float32)
        l1 = tl.zeros([HB], dtype=tl.float32)
        a1 = tl.zeros([HB, R], dtype=tl.float32)
        for c0 in range(c_1, c_2, BN):
            cols = c0 + tl.arange(0, BN)
            cm = cols < c_mid
            pos = (b0 + cols).to(tl.int64)
            k = tl.load(LAT + pos[:, None] * s_lat + r[None, :], mask=cm[:, None], other=0.0)
            kr = tl.load(LAT + pos[:, None] * s_lat + R + rp[None, :], mask=cm[:, None], other=0.0)
            m0, l0, a0 = _mla_step(qa0, qr0, k, kr, cm, m0, l0, a0, scale)
            m1, l1, a1 = _mla_step(qa1, qr1, k, kr, cm, m1, l1, a1, scale)
        t2 = t0 + 2 * BN
        qa2 = tl.load(QA + t2 * s_qa_t + hs[:, None].to(tl.int64) * s_qa_h + r[None, :], mask=hm[:, None], other=0.0)
        qr2 = tl.load(QR + t2 * s_qr_t + hs[:, None].to(tl.int64) * s_qr_h + rp[None, :], mask=hm[:, None], other=0.0)
        m2 = tl.full([HB], -float("inf"), dtype=tl.float32)
        l2 = tl.zeros([HB], dtype=tl.float32)
        a2 = tl.zeros([HB, R], dtype=tl.float32)
        for c0 in range(c_2, c_mid, BN):
            cols = c0 + tl.arange(0, BN)
            cm = cols < c_mid
            pos = (b0 + cols).to(tl.int64)
            k = tl.load(LAT + pos[:, None] * s_lat + r[None, :], mask=cm[:, None], other=0.0)
            kr = tl.load(LAT + pos[:, None] * s_lat + R + rp[None, :], mask=cm[:, None], other=0.0)
            m0, l0, a0 = _mla_step(qa0, qr0, k, kr, cm, m0, l0, a0, scale)
            m1, l1, a1 = _mla_step(qa1, qr1, k, kr, cm, m1, l1, a1, scale)
            m2, l2, a2 = _mla_step(qa2, qr2, k, kr, cm, m2, l2, a2, scale)
        sink = tl.load(SINK + hs, mask=hm, other=0.0)
        mx0 = tl.maximum(m0, sink)
        ea0 = tl.exp(m0 - mx0)
        o0 = a0 * (ea0 / (l0 * ea0 + tl.exp(sink - mx0)))[:, None]
        tl.store(OUT + t0 * s_o_t + hs[:, None].to(tl.int64) * s_o_h + r[None, :], o0.to(tl.bfloat16), mask=hm[:, None])
        for c0 in range(c_mid, c_p1, BN):
            cols = c0 + tl.arange(0, BN)
            cm = cols < c_p1
            pos = (b0 + cols).to(tl.int64)
            k = tl.load(LAT + pos[:, None] * s_lat + r[None, :], mask=cm[:, None], other=0.0)
            kr = tl.load(LAT + pos[:, None] * s_lat + R + rp[None, :], mask=cm[:, None], other=0.0)
            m1, l1, a1 = _mla_step(qa1, qr1, k, kr, cm, m1, l1, a1, scale)
            m2, l2, a2 = _mla_step(qa2, qr2, k, kr, cm, m2, l2, a2, scale)
        mx1 = tl.maximum(m1, sink)
        ea1 = tl.exp(m1 - mx1)
        o1 = a1 * (ea1 / (l1 * ea1 + tl.exp(sink - mx1)))[:, None]
        tl.store(OUT + t1 * s_o_t + hs[:, None].to(tl.int64) * s_o_h + r[None, :], o1.to(tl.bfloat16), mask=hm[:, None])
        for c0 in range(c_p1, c_p2, BN):
            cols = c0 + tl.arange(0, BN)
            cm = cols < c_p2
            pos = (b0 + cols).to(tl.int64)
            k = tl.load(LAT + pos[:, None] * s_lat + r[None, :], mask=cm[:, None], other=0.0)
            kr = tl.load(LAT + pos[:, None] * s_lat + R + rp[None, :], mask=cm[:, None], other=0.0)
            m2, l2, a2 = _mla_step(qa2, qr2, k, kr, cm, m2, l2, a2, scale)
        mx2 = tl.maximum(m2, sink)
        ea2 = tl.exp(m2 - mx2)
        o2 = a2 * (ea2 / (l2 * ea2 + tl.exp(sink - mx2)))[:, None]
        tl.store(OUT + t2 * s_o_t + hs[:, None].to(tl.int64) * s_o_h + r[None, :], o2.to(tl.bfloat16), mask=hm[:, None])

    # ------------------------------------------------------------------ 3. Single-launch 1-slot KV/index gather
    @triton.jit
    def _gather_1slot_kernel(OUT, BY_SLOT, SCRATCH, Q, LT, ANC, cap, C, n, s_a, s_b, s_anc,
                             BLOCK_: tl.constexpr, BN: tl.constexpr, CB: tl.constexpr):
        r = tl.program_id(0).to(tl.int64)
        j = tl.program_id(1) * BN + tl.arange(0, BN)
        jm = j < n
        c = tl.arange(0, CB)
        cm = c < C
        lt = tl.load(LT).to(tl.int64)
        q = tl.load(Q + r * n + j, mask=jm, other=0).to(tl.int64)
        fl = q >= lt
        q_clamped = tl.maximum(tl.minimum(q, cap - 1), 0)
        diff = tl.maximum(tl.minimum(q - lt, BLOCK_ - 1), 0)
        pr = tl.load(ANC + r * s_anc + diff, mask=jm & fl, other=0).to(tl.int64)
        m2 = jm[:, None] & cm[None, :]
        va = tl.load(BY_SLOT + q_clamped[:, None] * s_a + c[None, :], mask=m2 & ~fl[:, None], other=0.0)
        vb = tl.load(SCRATCH + pr[:, None] * s_b + c[None, :], mask=m2 & fl[:, None], other=0.0)
        tl.store(OUT + (r * n + j[:, None]) * C + c[None, :], tl.where(fl[:, None], vb, va), mask=m2)

    # ------------------------------------------------------------------ 4. DFly2 draft helpers (target-text-safe)
    @triton.jit
    def _lse_top2_pass1(LOGITS, OUT_M, OUT_Z, OUT_V1, OUT_I1, OUT_V2, OUT_I2, V, s_l, BLOCK_V: tl.constexpr):
        b = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        nc = tl.num_programs(1)
        offs = c * BLOCK_V + tl.arange(0, BLOCK_V)
        msk = offs < V
        x = tl.load(LOGITS + b * s_l + offs, mask=msk, other=-float("inf")).to(tl.float32)
        m1 = tl.max(x, axis=0)
        i1 = tl.argmax(x, axis=0)
        x2 = tl.where(tl.arange(0, BLOCK_V) == i1, -float("inf"), x)
        m2 = tl.max(x2, axis=0)
        i2 = tl.argmax(x2, axis=0)
        z = tl.sum(tl.exp(x - m1), axis=0)
        slot = b * nc + c
        tl.store(OUT_M + slot, m1)
        tl.store(OUT_Z + slot, z)
        tl.store(OUT_V1 + slot, m1)
        tl.store(OUT_I1 + slot, (c * BLOCK_V + i1).to(tl.int64))
        tl.store(OUT_V2 + slot, m2)
        tl.store(OUT_I2 + slot, (c * BLOCK_V + i2).to(tl.int64))

    @triton.jit
    def _lse_top2_pass2(IN_M, IN_Z, IN_V1, IN_I1, IN_V2, IN_I2, TOK, PROB, OUT_Z, nc,
                        NC_P2: tl.constexpr, SAVE_Z: tl.constexpr):
        b = tl.program_id(0).to(tl.int64)
        c = tl.arange(0, NC_P2)
        cm = c < nc
        base = b * nc
        m = tl.load(IN_M + base + c, mask=cm, other=-float("inf"))
        z = tl.load(IN_Z + base + c, mask=cm, other=0.0)
        v1 = tl.load(IN_V1 + base + c, mask=cm, other=-float("inf"))
        i1 = tl.load(IN_I1 + base + c, mask=cm, other=0)
        v2 = tl.load(IN_V2 + base + c, mask=cm, other=-float("inf"))
        i2 = tl.load(IN_I2 + base + c, mask=cm, other=0)
        gmax = tl.max(m, axis=0)
        gz = tl.sum(z * tl.exp(m - gmax), axis=0)
        best_c = tl.argmax(v1, axis=0)
        top1_v = tl.max(v1, axis=0)
        top1_i = tl.sum(tl.where(c == best_c, i1, 0), axis=0)
        cand2_v = tl.where(c == best_c, v2, v1)
        cand2_i = tl.where(c == best_c, i2, i1)
        best2_c = tl.argmax(cand2_v, axis=0)
        top2_v = tl.max(cand2_v, axis=0)
        top2_i = tl.sum(tl.where(c == best2_c, cand2_i, 0), axis=0)
        p1 = tl.exp(top1_v - gmax) / gz
        p2 = tl.exp(top2_v - gmax) / gz
        tl.store(TOK + b * 2, top1_i)
        tl.store(TOK + b * 2 + 1, top2_i)
        tl.store(PROB + b * 2, p1)
        tl.store(PROB + b * 2 + 1, p2)
        if SAVE_Z:
            tl.store(OUT_Z + b, gz)

    @triton.jit
    def _hy4_coupled_pick(VALS, IDS, KEYS, s_key, PAR, s_par, Z, s_z, TOK, s_tok, PROB, s_prob, S,
                          KP: tl.constexpr):
        """Gumbel-max coupled draft pick matching engine/sample.py::pick_at Philox noise at each candidate id."""
        r = tl.program_id(0)
        o = tl.arange(0, KP)
        tau = tl.load(PAR + r * s_par)
        top_k = tl.load(PAR + r * s_par + 1).to(tl.int32)
        top_p = tl.load(PAR + r * s_par + 2)
        sib_m = tl.load(PAR + r * s_par + 3)
        on = tl.load(PAR + r * s_par + 4)
        v = tl.load(VALS + r * KP + o)
        ids = tl.load(IDS + r * KP + o)
        ninf = float("-inf")
        x = _ld.div_rn(v, tau)
        mx = tl.max(x, axis=0)
        keep = x > ninf
        nk = tl.sum(keep.to(tl.int32), axis=0)
        kth = tl.sum(tl.where(o == top_k - 1, x, 0.0), axis=0)
        cut = tl.where((top_k > 0) & (top_k - 1 < nk), kth, ninf)
        keep = keep & (x >= cut)
        xm = tl.where(keep, x, ninf)
        e = tl.where(keep, _ld.exp(xm - mx), 0.0)
        lse = mx + _ld.log(tl.sum(e, axis=0))
        cum = tl.cumsum(tl.where(keep, _ld.exp(xm - lse), 0.0), axis=0)
        drop = (cum > top_p) & (top_p < 1.0)
        prev = tl.cumsum(drop.to(tl.int32), axis=0) - drop.to(tl.int32)
        keep = keep & ((prev == 0) | (o == 0))
        xm = tl.where(keep, x, ninf)
        e2 = tl.where(keep, _ld.exp(xm - mx), 0.0)
        logq = xm - mx - _ld.log(tl.sum(e2, axis=0))
        key = tl.load(KEYS + r * s_key).to(tl.uint64)
        k0 = (key & 0xFFFFFFFF).to(tl.uint32)
        k1 = ((key >> 32) & 0xFFFFFFFF).to(tl.uint32)
        j = ids.to(tl.int64)
        it = j // (4 * S)
        rem = j - it * (4 * S)
        ii = rem // S
        idx = rem - ii * S
        z0 = (o * 0).to(tl.uint32)
        o0, o1, o2, o3 = _philox_impl(it.to(tl.uint32), z0, idx.to(tl.uint32), z0, k0, k1, 10)
        w = tl.where(ii == 0, o0, tl.where(ii == 1, o1, tl.where(ii == 2, o2, o3)))
        u = w.to(tl.float32) * 2.3283064365386963e-10 + 1.1641532182693481e-10
        u = tl.where(u == 1.0, 0.0, u)
        g = -_ld.log(-_ld.log(tl.maximum(u, 1e-20)))
        sc = tl.where(keep, logq + g, ninf)
        best = tl.max(sc, axis=0)
        i1 = tl.min(tl.where(sc == best, o, KP), axis=0)
        sc2 = tl.where(o == i1, ninf, sc)
        sec = tl.max(sc2, axis=0)
        has2 = sec > ninf
        i2 = tl.min(tl.where(sc2 == sec, o, KP), axis=0)
        i2 = tl.where(has2, i2, tl.where(i1 == 0, 1, 0))
        t1 = tl.sum(tl.where(o == i1, ids, 0), axis=0)
        t2 = tl.sum(tl.where(o == i2, ids, 0), axis=0)
        margin = tl.where(has2, best - sec, float("inf"))
        zz = tl.load(Z + r * s_z)
        v0 = tl.max(v, axis=0)
        q1 = _ld.exp(tl.sum(tl.where(o == i1, v, 0.0), axis=0) - v0) / zz
        q2 = _ld.exp(tl.sum(tl.where(o == i2, v, 0.0), axis=0) - v0) / zz
        s1 = q1
        s2 = tl.minimum(q2 / tl.maximum(1.0 - q1, 1e-6), 1.0)
        s2 = tl.where(has2 & (sib_m >= 0.0) & (margin <= sib_m), s2, 0.0)
        live = on != 0.0
        tl.store(TOK + r * s_tok, t1.to(tl.int64), mask=live)
        tl.store(TOK + r * s_tok + 1, t2.to(tl.int64), mask=live)
        tl.store(PROB + r * s_prob, s1, mask=live)
        tl.store(PROB + r * s_prob + 1, s2, mask=live)

    @triton.jit
    def _dfly_blk_mix(QA, QR, CTX, BLK, REL, SINK, GLIN, GBIAS, MIX_OUT,
                      H, R_DIM, RP_DIM, slot, depth, scale,
                      s_qa_b, s_qa_h, s_qr_b, s_qr_h, s_ctx_b, s_ctx_h, s_blk_b, s_blk_s,
                      s_rel_h, s_gl_b, s_gb_h, s_out_b, s_out_h,
                      R_P2: tl.constexpr, RP_P2: tl.constexpr, S_P2: tl.constexpr):
        """Single-launch DFly2 attentive-correction block attention + tanh gate + ctx blend -> bf16 [B, H, R]."""
        b = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        r = tl.arange(0, R_P2)
        rm = r < R_DIM
        rp = tl.arange(0, RP_P2)
        rpm = rp < RP_DIM
        ks = tl.arange(0, S_P2)
        km = ks <= slot
        qa = tl.load(QA + b * s_qa_b + h * s_qa_h + r, mask=rm, other=0.0).to(tl.float32)
        qr = tl.load(QR + b * s_qr_b + h * s_qr_h + rp, mask=rpm, other=0.0).to(tl.float32)
        k_n = tl.load(BLK + b * s_blk_b + ks[:, None].to(tl.int64) * s_blk_s + r[None, :],
                      mask=km[:, None] & rm[None, :], other=0.0).to(tl.float32)
        k_r = tl.load(BLK + b * s_blk_b + ks[:, None].to(tl.int64) * s_blk_s + R_DIM + rp[None, :],
                      mask=km[:, None] & rpm[None, :], other=0.0).to(tl.float32)
        dot_n = tl.sum(k_n * qa[None, :], axis=1)
        dot_r = tl.sum(k_r * qr[None, :], axis=1)
        back = depth - slot + ks
        rel = tl.load(REL + h * s_rel_h + back, mask=km, other=0.0).to(tl.float32)
        lg = tl.where(km, (dot_n + dot_r) * scale + rel, -float("inf"))
        sink = tl.load(SINK + h).to(tl.float32)
        mx = tl.maximum(tl.max(lg, axis=0), sink)
        ex = tl.where(km, tl.exp(lg - mx), 0.0)
        denom = tl.sum(ex, axis=0) + tl.exp(sink - mx)
        w = ex / denom
        blk_read = tl.sum(w[:, None] * k_n, axis=0)
        g_in = tl.load(GLIN + b * s_gl_b + h).to(tl.float32) + tl.load(GBIAS + h * s_gb_h + slot).to(tl.float32)
        e2 = tl.exp(-2.0 * tl.abs(g_in))
        gate = tl.where(g_in >= 0.0, (1.0 - e2) / (1.0 + e2), (e2 - 1.0) / (1.0 + e2))
        ctx = tl.load(CTX + b * s_ctx_b + h * s_ctx_h + r, mask=rm, other=0.0).to(tl.float32)
        out = (ctx + blk_read * gate).to(tl.bfloat16)
        tl.store(MIX_OUT + b * s_out_b + h * s_out_h + r, out, mask=rm)


# ------------------------------------------------------------------ Python wrappers

def mm_big(a: torch.Tensor, b: torch.Tensor, bj: int | None = None, bi_bf16: int = 128, bi_fp32: int = 128,
           out_bf16: bool = False) -> torch.Tensor:
    """`K_.mm` with larger M-tile (`BI=16/64/128`), J-fastest grid order, and optional bf16 output (0-bit diff)."""
    Bn, I, K = a.shape
    NB, Kb, J = b.shape
    if Kb != K or Bn % NB:
        raise ValueError(f"mm_big: {tuple(a.shape)} @ {tuple(b.shape)}")
    out = torch.empty(Bn, I, J, dtype=torch.bfloat16 if out_bf16 else torch.float32, device=a.device)
    if Bn == 0 or I == 0 or J == 0:
        return out
    BJ = bj or (16 if J <= 16 else 32 if J <= 32 else 64)
    both16 = a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
    if both16:
        BI = bi_bf16 if I >= bi_bf16 else (64 if I >= 64 else (32 if I >= 32 else 16))
        stages = 3
    else:
        BI = bi_fp32 if I >= bi_fp32 else (64 if I >= 64 else (32 if I >= 32 else 16))
        stages = 2
    _mm_big_kernel[(triton.cdiv(J, BJ), Bn, triton.cdiv(I, BI))](
        a, b, out, I, J, K, NB, a.stride(0), a.stride(1), a.stride(2), b.stride(0), b.stride(1), b.stride(2),
        out.stride(0), out.stride(1), out.stride(2), BI=BI, BJ=BJ, BK_=BK, BF16=both16, OUT_BF16=out_bf16,
        num_warps=4, num_stages=stages,
    )
    return out


def heads_mm_bf16(a: torch.Tensor, w: torch.Tensor, bi: int | None = None) -> torch.Tensor:
    """Zero-copy, bf16-out `a [T, H, K] @ w [H, K, J] -> contiguous [T, H, J] bf16` (0-ULP vs `K_.mm` + `.to(bf16)`).
    Eliminates the 537 MB fp32 intermediate, non-contiguous `.to(bf16)` read, and `.contiguous()` transpose copy."""
    T, H, K = a.shape
    Hw, Kb, J = w.shape
    if Hw != H or Kb != K:
        raise ValueError(f"heads_mm_bf16: {tuple(a.shape)} @ {tuple(w.shape)}")
    out = torch.empty(T, H, J, dtype=torch.bfloat16, device=a.device)
    if T == 0 or H == 0 or J == 0:
        return out
    BJ = 16 if J <= 16 else (32 if J <= 32 else 64)
    both16 = a.dtype == torch.bfloat16 and w.dtype == torch.bfloat16
    bi_cap = bi if bi is not None else 128
    BI = bi_cap if T >= bi_cap else (64 if T >= 64 else (32 if T >= 32 else 16))
    stages = 3 if both16 else 2
    _mm_big_kernel[(triton.cdiv(J, BJ), H, triton.cdiv(T, BI))](
        a, w, out, T, J, K, H,
        a.stride(1), a.stride(0), a.stride(2),
        w.stride(0), w.stride(1), w.stride(2),
        out.stride(1), out.stride(0), out.stride(2),
        BI=BI, BJ=BJ, BK_=BK, BF16=both16, OUT_BF16=True,
        num_warps=4, num_stages=stages,
    )
    return out


_MLA_Q_OOR: set = set()


def mla_rows_opt(qa: torch.Tensor, qr: torch.Tensor, lat: torch.Tensor, ctl: torch.Tensor, sel: torch.Tensor,
                 sink: torch.Tensor, scale: float, *, L0: int = -1, Wn: int = 0, qt: int = 3,
                 stages: int | None = None) -> torch.Tensor:
    """Bit-equal `_mla_rows` with L2-friendly `(head_block, row)` grid order and stride-32 `QT=3/2` tiling."""
    T, H, R = qa.shape
    RP = qr.shape[2]
    assert lat.shape[1] == R + RP and lat.stride(1) == 1 and qa.stride(2) == 1 and qr.stride(2) == 1
    assert ctl.dtype == torch.int32 and ctl.is_contiguous() and sel.dtype == torch.int32 and sel.stride(1) == 1
    out = torch.empty(T, H, R, dtype=torch.bfloat16, device=qa.device)
    if T == 0:
        return out
    sink_c = sink.contiguous()
    nh = triton.cdiv(H, MLA_HB)

    def _run_swapped(t_off: int, count: int) -> None:
        if count <= 0:
            return
        _mla_rows_swapped[(nh, count)](
            qa, qr, lat, ctl, sel, sink_c, out, H, float(scale),
            qa.stride(0), qa.stride(1), qr.stride(0), qr.stride(1), lat.stride(0), sel.stride(0),
            out.stride(0), out.stride(1), t_off, R=R, RP=RP, HB=MLA_HB, BN=MLA_BN,
            num_warps=MLA_WARPS, num_stages=MLA_STAGES,
        )

    st_ = stages if stages is not None else MLA_STAGES
    if Wn > 0 and L0 >= 0 and qt >= 2 and Wn % MLA_BN == 0 and Wn >= 2 * MLA_BN:
        t_warm = min(T, max(0, Wn - 1 - L0))
        cur = t_warm
        ran_tiled = False
        if qt >= 3 and (3, st_, R, RP) not in _MLA_Q_OOR:
            n3 = (T - cur) // (MLA_BN * 3)
            if n3 > 0:
                try:
                    _mla_win_q3_exact[(nh, n3 * MLA_BN)](
                        qa, qr, lat, ctl, sink_c, out, H, float(scale),
                        qa.stride(0), qa.stride(1), qr.stride(0), qr.stride(1), lat.stride(0),
                        out.stride(0), out.stride(1), cur,
                        MLA_BN, 2 * MLA_BN, Wn, Wn + MLA_BN, Wn + 2 * MLA_BN,
                        R=R, RP=RP, HB=MLA_HB, BN=MLA_BN, num_warps=MLA_WARPS, num_stages=st_,
                    )
                    cur += n3 * MLA_BN * 3
                    ran_tiled = True
                except triton.OutOfResources:
                    _MLA_Q_OOR.add((3, st_, R, RP))
        if qt >= 2 and (2, st_, R, RP) not in _MLA_Q_OOR:
            n2 = (T - cur) // (MLA_BN * 2)
            if n2 > 0:
                try:
                    _mla_win_q2_exact[(nh, n2 * MLA_BN)](
                        qa, qr, lat, ctl, sink_c, out, H, float(scale),
                        qa.stride(0), qa.stride(1), qr.stride(0), qr.stride(1), lat.stride(0),
                        out.stride(0), out.stride(1), cur,
                        MLA_BN, Wn, Wn + MLA_BN,
                        R=R, RP=RP, HB=MLA_HB, BN=MLA_BN, num_warps=MLA_WARPS, num_stages=st_,
                    )
                    cur += n2 * MLA_BN * 2
                    ran_tiled = True
                except triton.OutOfResources:
                    _MLA_Q_OOR.add((2, st_, R, RP))
        if ran_tiled:
            _run_swapped(0, t_warm)
            _run_swapped(cur, T - cur)
            return out

    _run_swapped(0, T)
    return out


def gather_1slot(by_slot: torch.Tensor, scratch: torch.Tensor, q: torch.Tensor, Lt: torch.Tensor, anc: torch.Tensor,
                 block: int = 32) -> torch.Tensor:
    R, n = q.shape
    C = by_slot.shape[1]
    out = torch.empty(R, n, C, dtype=torch.bfloat16, device=q.device)
    if R and n:
        q_c = q.contiguous()
        anc_c = anc.contiguous()
        BN = 8 if C > 256 else 32
        _gather_1slot_kernel[(R, triton.cdiv(n, BN))](
            out, by_slot, scratch, q_c, Lt, anc_c, by_slot.shape[0], C, n,
            by_slot.stride(0), scratch.stride(0), anc_c.stride(0),
            BLOCK_=block, BN=BN, CB=_pow2(C), num_warps=4,
        )
    return out


def lse_top2(logits: torch.Tensor, return_z: bool = False):
    """Single-pass softmax top-2 over `[B, V]` fp32 logits -> `(indices [B, 2] int64, probs [B, 2] fp32)`
    (plus `gz [B]` fp32 softmax denominator when `return_z=True`)."""
    logits = logits.contiguous()
    B, V = logits.shape
    BLOCK_V = 2048
    nc = triton.cdiv(V, BLOCK_V)
    dev = logits.device
    pm = torch.empty(B * nc, dtype=torch.float32, device=dev)
    pz = torch.empty(B * nc, dtype=torch.float32, device=dev)
    pv1 = torch.empty(B * nc, dtype=torch.float32, device=dev)
    pi1 = torch.empty(B * nc, dtype=torch.int64, device=dev)
    pv2 = torch.empty(B * nc, dtype=torch.float32, device=dev)
    pi2 = torch.empty(B * nc, dtype=torch.int64, device=dev)
    _lse_top2_pass1[(B, nc)](logits, pm, pz, pv1, pi1, pv2, pi2, V, logits.stride(0), BLOCK_V=BLOCK_V, num_warps=8)
    tok = torch.empty(B, 2, dtype=torch.int64, device=dev)
    prob = torch.empty(B, 2, dtype=torch.float32, device=dev)
    z_out = torch.empty(B, dtype=torch.float32, device=dev) if return_z else prob
    _lse_top2_pass2[(B,)](pm, pz, pv1, pi1, pv2, pi2, tok, prob, z_out, nc,
                          NC_P2=_pow2(nc), SAVE_Z=return_z, num_warps=4)
    if return_z:
        return tok, prob, z_out
    return tok, prob


def coupled_pick(lg: torch.Tensor, hids: torch.Tensor | None, keys: torch.Tensor, par: torch.Tensor,
                 z: torch.Tensor, tok: torch.Tensor, prob: torch.Tensor, V: int, kp: int = 64) -> None:
    """Overwrite `tok`/`prob` `[R, 2]` with Gumbel-max coupled draws for keyed rows (`par[:, 4] != 0.0`)."""
    from engine import keyed_noise as KN
    R = lg.shape[0]
    v, i = torch.topk(lg, kp, dim=-1, sorted=True)
    t = hids.index_select(0, i.reshape(-1)).view(i.shape) if hids is not None else i
    S, _ = KN.policy(V, lg.device)
    zf = z.reshape(R, -1)
    _hy4_coupled_pick[(R,)](v, t, keys, keys.stride(0), par, par.stride(0), zf, zf.stride(0),
                            tok, tok.stride(0), prob, prob.stride(0), S, KP=kp, num_warps=2)


@torch.no_grad()
def coupled_pick_ref(lg: torch.Tensor, hids: torch.Tensor | None, keys: list[int], par: torch.Tensor,
                     V: int, tok: torch.Tensor, prob: torch.Tensor, kp: int = 64) -> None:
    """CPU/PyTorch reference for `coupled_pick` matching `engine/sample.py::pick_at` noise draws."""
    import math
    R = lg.shape[0]
    for r in range(R):
        tau, top_k, top_p, sib_m, on = [float(x) for x in par[r, :5]]
        if on == 0.0:
            continue
        row = lg[r].float()
        k_use = min(kp, row.numel())
        v, i = torch.topk(row, k_use, sorted=True)
        ids = hids[i] if hids is not None else i
        x = v / tau
        keep = torch.isfinite(x)
        kk = int(top_k)
        if 0 < kk <= int(keep.sum()):
            keep &= x >= x[kk - 1]
        if top_p < 1.0:
            lse = torch.logsumexp(x.masked_fill(~keep, float("-inf")), 0)
            cum = torch.cumsum(torch.exp(x - lse).masked_fill(~keep, 0.0), 0)
            drop = cum > top_p
            shifted = torch.zeros_like(drop)
            shifted[1:] = drop[:-1]
            keep &= ~shifted
        logq = torch.log_softmax(x.masked_fill(~keep, float("-inf")), 0)
        g = torch.Generator(device=lg.device)
        g.manual_seed(int(keys[r]))
        u = torch.rand(V, generator=g, device=lg.device)[ids.to(lg.device)].cpu()
        gum = -torch.log(-torch.log(u.clamp_min(1e-20)))
        sc = (logq.cpu() + gum).masked_fill(~keep.cpu(), float("-inf"))
        s2, o2 = torch.topk(sc, min(2, k_use))
        has2 = k_use >= 2 and bool(torch.isfinite(s2[1]))
        i1 = int(o2[0])
        i2 = int(o2[1]) if has2 else (1 if i1 == 0 and k_use > 1 else 0)
        m = float(s2[0] - s2[1]) if has2 else math.inf
        p = torch.softmax(row, 0)
        q1 = float(p[i[i1]])
        q2 = float(p[i[i2]])
        sp1 = q1
        sp2 = min(q2 / max(1.0 - q1, 1e-6), 1.0) if (has2 and sib_m >= 0.0 and m <= sib_m) else 0.0
        tok[r, 0], tok[r, 1] = int(ids[i1]), int(ids[i2])
        prob[r, 0], prob[r, 1] = sp1, sp2


def dfly_blk_mix(qa: torch.Tensor, qr: torch.Tensor, ctx_read: torch.Tensor, blk: torch.Tensor,
                 rel_all: torch.Tensor, sink_b: torch.Tensor, gate_lin: torch.Tensor, gbias: torch.Tensor,
                 slot: int, depth: int, scale: float) -> torch.Tensor:
    """Single-launch DFly2 attentive-correction block attention + gate + ctx blend -> `[B, H, R]` bf16."""
    B, H, R = qa.shape
    RP = qr.shape[2]
    s_p2 = 8
    while s_p2 < slot + 1:
        s_p2 *= 2
    out = torch.empty(B, H, R, dtype=torch.bfloat16, device=qa.device)
    _dfly_blk_mix[(B, H)](
        qa, qr, ctx_read, blk, rel_all, sink_b, gate_lin, gbias, out,
        H, R, RP, slot, depth, float(scale),
        qa.stride(0), qa.stride(1), qr.stride(0), qr.stride(1),
        ctx_read.stride(0), ctx_read.stride(1), blk.stride(0), blk.stride(1),
        rel_all.stride(0), gate_lin.stride(0), gbias.stride(0), out.stride(0), out.stride(1),
        R_P2=_pow2(R), RP_P2=_pow2(RP), S_P2=s_p2, num_warps=4,
    )
    return out
