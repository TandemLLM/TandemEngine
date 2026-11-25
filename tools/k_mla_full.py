"""Latent attention over a row's visible keys in fixed chunks of keys (ENG-605 D3, path.md WP16): Triton, a torch twin.

    split(qa [M, heads, R] bf16, qr [M, heads, RP] bf16, lat [N, R + RP] bf16, ctl int32 [M, >= 2], anc int32 [M, A]
          or None, ns, sink fp32 [heads], scale, bufs=None, tile=0) -> the weighted latents [M, heads, R] bf16, the
          sink dropped (`tile`: rows a program of the query-tiled program for rows that read ranges, 0 the row program)
    classes(max_len), class_of(keys, max_len)       the context classes: CHUNK programs a row spreads over
    split_reference(qa, qr, lat, ctl, anc, sink, scale, chunk=CHUNK, bn=BN)
                                                    the same arithmetic in plain torch, fp32, one row a call
    split_tiled_reference(qa, qr, lat, ctl, sink, scale, tile, chunk=CHUNK, bn=BN)
                                                    the query-tiled program's schedule in plain torch (rows by range)
    group(chunk=CHUNK, device=True, bn=BN, tile=0)  what `attn.mla`'s full kind takes as its group's `split`,
                                                    `class_of` and `anc` (the host's: the reference), with `tile` its
                                                    `chunk_launch` too

A row's visible keys are virtual columns 0..n-1 (ctl[t] = (n, L), the standard staged "ctl"): column c < L, the block's
start, is latent row c; column c >= L is the row's ancestor at depth c - L (`anc`, a latent row). A decode step is one
row at L = its position; a verify block's rows see the committed rows and their own path, whatever the tree. With `anc`
None every column is latent row c (a prompt chunk's rows, written in place before they are read).

The keys go in fixed chunks of CHUNK, one program a row, a tile of HB heads and a chunk. Each program is the serial
row kernel's body (engine/models/hy4_flash/kernels.py `_mla_rows`): steps of BN keys, the scores
(qa . k[:R] + qr . k[R:]) * scale on the tensor cores in fp32, a running softmax over the steps, the weights rounded to
bf16 times k[:R], summed in fp32. It stores its running max, sum and weighted latents. Then one program a row, head
tile and tile of RB latent columns combines the row's chunks in chunk order and joins the sink as one more logit with
`_mla_rows`' expression. The pattern is the dense row attention's (engine/models/qwen3_5_moe/kernels.py `attn_rows`).

What the bits depend on:
  * a row's own query and visible keys in their order, never the other rows of the call: a row of an M-row call is
    the one-row call's row bit for bit;
  * never the class `ns` (the programs a row spreads over): the combine reads the row's own chunks, cdiv(n, CHUNK)
    (at least one), and the programs past them store nothing;
  * up to CHUNK keys a row is one chunk: its program is `_mla_rows`' body on the same tiles and launch shape (HB, BN,
    warps, stages); its combine multiplies by exp(0) = 1 and joins the sink as `_mla_rows` does, so the row has the
    serial kernel's bits (design B1; proven on the device in window C, round4/D3/device-todo.txt);
  * past CHUNK keys the sums run in another order: within WP12's P3 rule of `mla_rows_reference`.

Buffers: a call site's partials and output by (class, rows) in `bufs`, made at their first use and kept (a captured
graph of one class keeps its buffers when another is captured). A prompt chunk's call (`bufs` None) runs its rows in
groups whose partials fit PARTIAL_BYTES.

The query-tiled program (round 4 design P4, ENG-605; `tile` > 0, rows that read ranges: `anc` None, a prompt chunk's
call): one program takes `tile` consecutive rows, a head tile and a key chunk. The steps every one of its rows takes in
full (from the chunk's start to the shortest row's last whole step) load their keys once and run each row's own step on
them: the row program's body on the row's own [HB, R] query tile, the same shapes, the same expression, the same order.
Each row then takes the rest of its steps alone, its keys loaded under its own mask as the row program loads them. So
every row runs exactly the row program's steps in the row program's order on the same values, its partials are stored
where the row program stores them and the same combine joins them: a row's bits are the row program's (the claim the
device proves, round4/P4/device-todo.txt; it is rejected otherwise). The tile never joins rows into one dot: a wider
dot is another tile of the tensor cores and of the sums (`tl.sum`'s order follows its layout), so not the row's bits.
The decode steps and blocks (`anc` given) never take it.

`split_reference` is the torch twin for the CPU: the same chunks, steps, roundings and combine in torch's sums (its bits
are not the kernel's); with chunk >= n it is the serial kernel's arithmetic.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:          # noqa: BLE001  (a Mac, a CPU venv: the reference only)
    HAVE_TRITON = False

#: keys a program reads (fixed: a row's bits do not depend on the class)
CHUNK = 512
#: the serial kernel's launch shape (engine/models/hy4_flash/kernels.py MLA_HB, MLA_BN, MLA_WARPS, MLA_STAGES; not
#: imported, that file is Hy4-flash's; tests/test_k_mla_full.py holds them equal): heads a program, keys a step
HB = 16
BN = 32
WARPS = 8
STAGES = 2
#: latent columns a combine program takes
RB = 64
#: the ancestors' width: a block's longest path (32 rows) and its root
ANC = 33
#: a prompt chunk's partials at most (its rows in groups past it)
PARTIAL_BYTES = 1 << 28
#: the query-tiled program's rows a program (`tile`): each row its own query tile, accumulator and running softmax.
#: 4 is not one: at this launch shape (HB 16, BN 32, 8 warps, 2 stages) `_split_q` needs 111,616 B of shared memory a
#: program against the GB10's 101,376 B (18,432 B a row of the tile; round 4 R4-D-1)
TILES = (1, 2, 3)


def classes(max_len: int, chunk: int = CHUNK) -> list[int]:
    """The classes: `chunk` programs a call launches, doubling from 4 to what covers `max_len`."""
    out, n = [], 4
    while True:
        out.append(n)
        if n * chunk >= max_len:
            return out
        n *= 2


def class_of(keys: int, max_len: int, chunk: int = CHUNK) -> int:
    """The smallest class whose programs cover `keys` visible keys."""
    for n in classes(max(max_len, keys), chunk):
        if n * chunk >= keys:
            return n
    raise ValueError(f"{keys} keys")


if HAVE_TRITON:

    @triton.jit
    def _split(QA, QR, LAT, CTL, ANC_, PM, PL, PACC, heads, scale, s_qa_t, s_qa_h, s_qr_t, s_qr_h, s_lat, s_ctl, s_anc,
               NS, NH, R: tl.constexpr, RP: tl.constexpr, HB_: tl.constexpr, BN_: tl.constexpr, CH: tl.constexpr,
               PATH: tl.constexpr):
        t = tl.program_id(0).to(tl.int64)
        ht = tl.program_id(1)
        sp = tl.program_id(2)
        hs = ht * HB_ + tl.arange(0, HB_)
        hm = hs < heads
        n = tl.load(CTL + t * s_ctl)
        L = tl.load(CTL + t * s_ctl + 1)
        r = tl.arange(0, R)
        rp = tl.arange(0, RP)
        qa = tl.load(QA + t * s_qa_t + hs[:, None].to(tl.int64) * s_qa_h + r[None, :], mask=hm[:, None], other=0.0)
        qr = tl.load(QR + t * s_qr_t + hs[:, None].to(tl.int64) * s_qr_h + rp[None, :], mask=hm[:, None], other=0.0)
        m_i = tl.full([HB_], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([HB_], dtype=tl.float32)
        acc = tl.zeros([HB_, R], dtype=tl.float32)
        c_lo = sp * CH
        c_hi = tl.minimum(c_lo + CH, n)
        # `_mla_rows`' loop over this chunk's keys, its arithmetic unchanged
        for c0 in range(c_lo, c_hi, BN_):
            cols = c0 + tl.arange(0, BN_)
            cm = cols < c_hi
            if PATH:
                a = tl.load(ANC_ + t * s_anc + (cols - L), mask=cm & (cols >= L), other=0)
                pos = tl.where(cols >= L, a, cols).to(tl.int64)
            else:
                pos = cols.to(tl.int64)
            k = tl.load(LAT + pos[:, None] * s_lat + r[None, :], mask=cm[:, None], other=0.0)
            kr = tl.load(LAT + pos[:, None] * s_lat + R + rp[None, :], mask=cm[:, None], other=0.0)
            s = tl.dot(qa, tl.trans(k)) + tl.dot(qr, tl.trans(kr))
            s = tl.where(cm[None, :], s * scale, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            p = tl.exp(s - m_new[:, None])
            alpha = tl.exp(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), k)
            m_i = m_new
        # a chunk past the row's keys stores nothing (the combine never reads it); chunk 0 always stores
        rows = tl.arange(0, HB_)
        keep = (rows >= 0) & ((c_lo < n) | (sp == 0))
        base = ((t * NH + ht) * NS + sp) * HB_ + rows
        tl.store(PM + base, m_i, mask=keep)
        tl.store(PL + base, l_i, mask=keep)
        tl.store(PACC + base[:, None] * R + r[None, :], acc, mask=keep[:, None])

    @triton.jit
    def _combine(PM, PL, PACC, SINK, CTL, OUT, heads, s_ctl, s_o_t, s_o_h, NS, NH, R: tl.constexpr, HB_: tl.constexpr,
                 RB_: tl.constexpr, CH: tl.constexpr):
        t = tl.program_id(0).to(tl.int64)
        ht = tl.program_id(1)
        rc = tl.program_id(2) * RB_ + tl.arange(0, RB_)
        rows = tl.arange(0, HB_)
        hs = ht * HB_ + rows
        hm = hs < heads
        n = tl.load(CTL + t * s_ctl)
        nc = tl.maximum((n + CH - 1) // CH, 1)
        b0 = (t * NH + ht) * NS * HB_ + rows
        m_0 = tl.load(PM + b0)
        mx = m_0
        for c in range(1, nc):
            mx = tl.maximum(mx, tl.load(PM + b0 + c * HB_))
        # a row with no key: every weight 0 (exp(-inf)), never exp(-inf + inf)
        ms = tl.where(mx == -float("inf"), 0.0, mx)
        w = tl.exp(m_0 - ms)
        num = tl.load(PACC + b0[:, None] * R + rc[None, :]) * w[:, None]
        den = tl.load(PL + b0) * w
        for c in range(1, nc):
            bc = b0 + c * HB_
            w = tl.exp(tl.load(PM + bc) - ms)
            num = num + tl.load(PACC + bc[:, None] * R + rc[None, :]) * w[:, None]
            den = den + tl.load(PL + bc) * w
        # the sink as one more logit, `_mla_rows`' expression (num, den, mx in place of its acc, l_i, m_i)
        sink = tl.load(SINK + hs, mask=hm, other=0.0)
        top = tl.maximum(mx, sink)
        a = tl.exp(mx - top)
        o = num * (a / (den * a + tl.exp(sink - top)))[:, None]
        tl.store(OUT + t * s_o_t + hs[:, None].to(tl.int64) * s_o_h + rc[None, :], o.to(tl.bfloat16),
                 mask=hm[:, None])


    # ---------------------------------------------------------------- the query-tiled program (design P4)
    @triton.jit
    def _rows_step(qa, qr, k, kr, cm, m_i, l_i, acc, scale):
        """One step of one row: `_mla_rows`' (and `_split`'s) loop body, its arithmetic unchanged."""
        s = tl.dot(qa, tl.trans(k)) + tl.dot(qr, tl.trans(kr))
        s = tl.where(cm[None, :], s * scale, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), k)
        return m_new, l_i, acc

    @triton.jit
    def _row_open(QA, QR, CTL, t, M, hs, hm, r, rp, s_qa_t, s_qa_h, s_qr_t, s_qr_h, s_ctl, c_lo, CH: tl.constexpr):
        """A row of the tile: in the call (rows past it read no key and store nothing), its keys n, its chunk's end,
        its query tiles (`_split`'s loads)."""
        ok = t < M
        n = tl.load(CTL + t * s_ctl, mask=ok, other=0)
        qa = tl.load(QA + t * s_qa_t + hs[:, None].to(tl.int64) * s_qa_h + r[None, :], mask=hm[:, None] & ok,
                     other=0.0)
        qr = tl.load(QR + t * s_qr_t + hs[:, None].to(tl.int64) * s_qr_h + rp[None, :], mask=hm[:, None] & ok,
                     other=0.0)
        return ok, n, tl.minimum(c_lo + CH, n), qa, qr

    @triton.jit
    def _row_rest(LAT, s_lat, c_from, c_hi, qa, qr, m_i, l_i, acc, scale, r, rp, R: tl.constexpr,
                  BN_: tl.constexpr):
        """A row's steps from c_from to its chunk's end alone: `_split`'s loop (anc None), its loads and mask."""
        for c0 in range(c_from, c_hi, BN_):
            cols = c0 + tl.arange(0, BN_)
            cm = cols < c_hi
            pos = cols.to(tl.int64)
            k = tl.load(LAT + pos[:, None] * s_lat + r[None, :], mask=cm[:, None], other=0.0)
            kr = tl.load(LAT + pos[:, None] * s_lat + R + rp[None, :], mask=cm[:, None], other=0.0)
            m_i, l_i, acc = _rows_step(qa, qr, k, kr, cm, m_i, l_i, acc, scale)
        return m_i, l_i, acc

    @triton.jit
    def _row_store(PM, PL, PACC, t, ok, n, ht, sp, c_lo, NS, NH, m_i, l_i, acc, r, HB_: tl.constexpr,
                   R: tl.constexpr):
        """`_split`'s store: a chunk past the row's keys stores nothing; chunk 0 always stores."""
        rows = tl.arange(0, HB_)
        keep = (rows >= 0) & ok & ((c_lo < n) | (sp == 0))
        base = ((t * NH + ht) * NS + sp) * HB_ + rows
        tl.store(PM + base, m_i, mask=keep)
        tl.store(PL + base, l_i, mask=keep)
        tl.store(PACC + base[:, None] * R + r[None, :], acc, mask=keep[:, None])

    @triton.jit
    def _split_q(QA, QR, LAT, CTL, PM, PL, PACC, M, heads, scale, s_qa_t, s_qa_h, s_qr_t, s_qr_h, s_lat, s_ctl, NS,
                 NH, R: tl.constexpr, RP: tl.constexpr, HB_: tl.constexpr, BN_: tl.constexpr, CH: tl.constexpr,
                 QT: tl.constexpr):
        t0 = tl.program_id(0).to(tl.int64) * QT
        ht = tl.program_id(1)
        sp = tl.program_id(2)
        hs = ht * HB_ + tl.arange(0, HB_)
        hm = hs < heads
        r = tl.arange(0, R)
        rp = tl.arange(0, RP)
        c_lo = sp * CH
        # the tile's rows (row 0 is in the call: the grid is cdiv(M, QT)); lo the shortest row's chunk end
        ok0, n0, h0, qa0, qr0 = _row_open(QA, QR, CTL, t0, M, hs, hm, r, rp, s_qa_t, s_qa_h, s_qr_t, s_qr_h, s_ctl,
                                          c_lo, CH)
        m0 = tl.full([HB_], -float("inf"), dtype=tl.float32)
        l0 = tl.zeros([HB_], dtype=tl.float32)
        a0 = tl.zeros([HB_, R], dtype=tl.float32)
        lo = h0
        if QT > 1:
            ok1, n1, h1, qa1, qr1 = _row_open(QA, QR, CTL, t0 + 1, M, hs, hm, r, rp, s_qa_t, s_qa_h, s_qr_t, s_qr_h,
                                              s_ctl, c_lo, CH)
            m1 = tl.full([HB_], -float("inf"), dtype=tl.float32)
            l1 = tl.zeros([HB_], dtype=tl.float32)
            a1 = tl.zeros([HB_, R], dtype=tl.float32)
            lo = tl.where(ok1, tl.minimum(lo, h1), lo)
        if QT > 2:
            ok2, n2, h2, qa2, qr2 = _row_open(QA, QR, CTL, t0 + 2, M, hs, hm, r, rp, s_qa_t, s_qa_h, s_qr_t, s_qr_h,
                                              s_ctl, c_lo, CH)
            m2 = tl.full([HB_], -float("inf"), dtype=tl.float32)
            l2 = tl.zeros([HB_], dtype=tl.float32)
            a2 = tl.zeros([HB_, R], dtype=tl.float32)
            lo = tl.where(ok2, tl.minimum(lo, h2), lo)
        if QT > 3:
            ok3, n3, h3, qa3, qr3 = _row_open(QA, QR, CTL, t0 + 3, M, hs, hm, r, rp, s_qa_t, s_qa_h, s_qr_t, s_qr_h,
                                              s_ctl, c_lo, CH)
            m3 = tl.full([HB_], -float("inf"), dtype=tl.float32)
            l3 = tl.zeros([HB_], dtype=tl.float32)
            a3 = tl.zeros([HB_, R], dtype=tl.float32)
            lo = tl.where(ok3, tl.minimum(lo, h3), lo)
        # the steps every row of the tile takes in full: their keys loaded once (every column is below each row's
        # end, so the row program's mask holds everywhere), each row's own step on them
        c_full = c_lo + tl.maximum(lo - c_lo, 0) // BN_ * BN_
        for c0 in range(c_lo, c_full, BN_):
            cols = c0 + tl.arange(0, BN_)
            pos = cols.to(tl.int64)
            k = tl.load(LAT + pos[:, None] * s_lat + r[None, :])
            kr = tl.load(LAT + pos[:, None] * s_lat + R + rp[None, :])
            m0, l0, a0 = _rows_step(qa0, qr0, k, kr, cols < h0, m0, l0, a0, scale)
            if QT > 1:
                m1, l1, a1 = _rows_step(qa1, qr1, k, kr, cols < h1, m1, l1, a1, scale)
            if QT > 2:
                m2, l2, a2 = _rows_step(qa2, qr2, k, kr, cols < h2, m2, l2, a2, scale)
            if QT > 3:
                m3, l3, a3 = _rows_step(qa3, qr3, k, kr, cols < h3, m3, l3, a3, scale)
        # each row's remaining steps alone, then its partials where the row program stores them
        m0, l0, a0 = _row_rest(LAT, s_lat, c_full, h0, qa0, qr0, m0, l0, a0, scale, r, rp, R, BN_)
        _row_store(PM, PL, PACC, t0, ok0, n0, ht, sp, c_lo, NS, NH, m0, l0, a0, r, HB_, R)
        if QT > 1:
            m1, l1, a1 = _row_rest(LAT, s_lat, c_full, h1, qa1, qr1, m1, l1, a1, scale, r, rp, R, BN_)
            _row_store(PM, PL, PACC, t0 + 1, ok1, n1, ht, sp, c_lo, NS, NH, m1, l1, a1, r, HB_, R)
        if QT > 2:
            m2, l2, a2 = _row_rest(LAT, s_lat, c_full, h2, qa2, qr2, m2, l2, a2, scale, r, rp, R, BN_)
            _row_store(PM, PL, PACC, t0 + 2, ok2, n2, ht, sp, c_lo, NS, NH, m2, l2, a2, r, HB_, R)
        if QT > 3:
            m3, l3, a3 = _row_rest(LAT, s_lat, c_full, h3, qa3, qr3, m3, l3, a3, scale, r, rp, R, BN_)
            _row_store(PM, PL, PACC, t0 + 3, ok3, n3, ht, sp, c_lo, NS, NH, m3, l3, a3, r, HB_, R)


def _bufs(dev, M: int, H: int, R: int, ns: int) -> dict:
    nh = -(-H // HB)
    n = M * nh * ns * HB
    return {"pm": torch.empty(n, dtype=torch.float32, device=dev), "pl": torch.empty(n, dtype=torch.float32, device=dev),
            "pacc": torch.empty(n, R, dtype=torch.float32, device=dev),
            "out": torch.empty(M, H, R, dtype=torch.bfloat16, device=dev)}


def _launch(qa, qr, lat, ctl, anc, ns, sink, scale, b, out, chunk, tile=0) -> None:
    M, H, R = qa.shape
    RP = qr.shape[2]
    nh = -(-H // HB)
    path = anc is not None
    a_ = anc if path else ctl
    if tile and not path:
        # the query-tiled program (rows by range): the row program's launch shape, `tile` rows a program
        _split_q[(-(-M // tile), nh, ns)](qa, qr, lat, ctl, b["pm"], b["pl"], b["pacc"], M, H, float(scale),
                                          qa.stride(0), qa.stride(1), qr.stride(0), qr.stride(1), lat.stride(0),
                                          ctl.stride(0), ns, nh, R=R, RP=RP, HB_=HB, BN_=BN, CH=chunk, QT=int(tile),
                                          num_warps=WARPS, num_stages=STAGES)
    else:
        _split[(M, nh, ns)](qa, qr, lat, ctl, a_, b["pm"], b["pl"], b["pacc"], H, float(scale), qa.stride(0),
                            qa.stride(1), qr.stride(0), qr.stride(1), lat.stride(0), ctl.stride(0), a_.stride(0), ns,
                            nh, R=R, RP=RP, HB_=HB, BN_=BN, CH=chunk, PATH=path, num_warps=WARPS, num_stages=STAGES)
    _combine[(M, nh, R // min(RB, R))](b["pm"], b["pl"], b["pacc"], sink, ctl, out, H, ctl.stride(0), out.stride(0),
                                       out.stride(1), ns, nh, R=R, HB_=HB, RB_=min(RB, R), CH=chunk, num_warps=4)


def split(qa: torch.Tensor, qr: torch.Tensor, lat: torch.Tensor, ctl: torch.Tensor, anc: torch.Tensor | None, ns: int,
          sink: torch.Tensor, scale: float, bufs: dict | None = None, chunk: int = CHUNK, tile: int = 0) -> torch.Tensor:
    """Every row over its own keys in chunks (see the module's docstring). `ns` the call's class (`class_of` of its
    longest row's keys at least); `bufs` the call site's buffers by class and rows (None: a prompt chunk's call, its
    partials made for the call, its rows in groups that fit PARTIAL_BYTES); `tile` (TILES, or 0: the row program) the
    rows a program of the query-tiled program, taken only by rows that read ranges (`anc` None)."""
    M, H, R = qa.shape
    RP = qr.shape[2]
    assert lat.shape[1] == R + RP and lat.stride(1) == 1 and qa.stride(2) == 1 and qr.stride(2) == 1
    assert ctl.dtype == torch.int32 and ctl.stride(1) == 1 and ctl.shape[1] >= 2 and ctl.shape[0] == M
    assert anc is None or (anc.dtype == torch.int32 and anc.stride(1) == 1 and anc.shape[0] == M)
    assert sink.dtype == torch.float32 and sink.is_contiguous() and sink.numel() == H
    assert chunk % BN == 0 and R % min(RB, R) == 0 and int(ns) >= 1
    assert int(tile) == 0 or int(tile) in TILES, f"tile {tile}: 0 or one of {TILES}"
    q = int(tile) if anc is None else 0
    if bufs is not None:
        b = bufs.setdefault(("mla", int(ns), M), {})
        if not b:
            b.update(_bufs(qa.device, M, H, R, int(ns)))
        if M:
            _launch(qa, qr, lat, ctl, anc, int(ns), sink, scale, b, b["out"], chunk, q)
        return b["out"]
    out = torch.empty(M, H, R, dtype=torch.bfloat16, device=qa.device)
    per = max(1, PARTIAL_BYTES // (-(-H // HB) * HB * int(ns) * (R + 2) * 4))
    if q and per >= q:
        per -= per % q                 # whole tiles a group (a row's bits never depend on its group)
    for r0 in range(0, M, per):
        r1 = min(r0 + per, M)
        b = _bufs(qa.device, r1 - r0, H, R, int(ns))
        _launch(qa[r0:r1], qr[r0:r1], lat, ctl[r0:r1], None if anc is None else anc[r0:r1], int(ns), sink, scale, b,
                out[r0:r1], chunk, q)
    return out


def split_reference(qa: torch.Tensor, qr: torch.Tensor, lat: torch.Tensor, ctl: torch.Tensor, anc: torch.Tensor | None,
                    sink: torch.Tensor, scale: float, chunk: int = CHUNK, bn: int = BN) -> torch.Tensor:
    """`split` in plain torch, one row a call, fp32: the row's keys in chunks of `chunk`, each in steps of `bn` with
    the running softmax and the weights rounded to bf16 times the key half; the chunks combined in order; the sink as
    one more logit -> qa's dtype. Its sums are torch's, so its bits are not the kernel's."""
    if chunk % bn:
        raise ValueError(f"a chunk of {chunk} keys in steps of {bn}")
    M, H, R = qa.shape
    out = torch.empty(M, H, R, dtype=qa.dtype, device=qa.device)
    dev = qa.device
    sk = sink.float().reshape(-1).to(dev)
    inf = torch.tensor(float("inf"), device=dev)
    for t in range(M):
        n, L = int(ctl[t, 0]), int(ctl[t, 1])
        pos = torch.arange(n, device=lat.device)
        if anc is not None and n > L:
            pos[L:] = anc[t, :n - L].long()
        k = lat[pos].float()
        qa_t, qr_t = qa[t].float(), qr[t].float()
        parts = []
        for c_lo in range(0, max(n, 1), chunk):
            c_hi = min(c_lo + chunk, n)
            m = torch.full((H,), -float("inf"), device=dev)
            l = torch.zeros(H, device=dev)
            acc = torch.zeros(H, R, device=dev)
            for c0 in range(c_lo, c_hi, bn):
                kk = k[c0:min(c0 + bn, c_hi)]
                s = (qa_t @ kk[:, :R].T + qr_t @ kk[:, R:].T) * scale
                m_new = torch.maximum(m, s.max(1).values)
                p = torch.exp(s - m_new[:, None])
                alpha = torch.exp(m - m_new)
                l = l * alpha + p.sum(1)
                acc = acc * alpha[:, None] + p.to(torch.bfloat16).float() @ kk[:, :R]
                m = m_new
            parts.append((m, l, acc))
        mx = parts[0][0]
        for m, _, _ in parts[1:]:
            mx = torch.maximum(mx, m)
        ms = torch.where(mx == -inf, torch.zeros((), device=dev), mx)
        w = torch.exp(parts[0][0] - ms)
        num, den = parts[0][2] * w[:, None], parts[0][1] * w
        for m, l, acc in parts[1:]:
            w = torch.exp(m - ms)
            num, den = num + acc * w[:, None], den + l * w
        top = torch.maximum(mx, sk)
        a = torch.exp(mx - top)
        out[t] = (num * (a / (den * a + torch.exp(sk - top)))[:, None]).to(qa.dtype)
    return out


def _ref_combine(parts, sk, dev, dtype):
    """`split_reference`'s combine of one row's chunks in order and its sink, the same expressions."""
    inf = torch.tensor(float("inf"), device=dev)
    mx = parts[0][0]
    for m, _, _ in parts[1:]:
        mx = torch.maximum(mx, m)
    ms = torch.where(mx == -inf, torch.zeros((), device=dev), mx)
    w = torch.exp(parts[0][0] - ms)
    num, den = parts[0][2] * w[:, None], parts[0][1] * w
    for m, l, acc in parts[1:]:
        w = torch.exp(m - ms)
        num, den = num + acc * w[:, None], den + l * w
    top = torch.maximum(mx, sk)
    a = torch.exp(mx - top)
    return (num * (a / (den * a + torch.exp(sk - top)))[:, None]).to(dtype)


def split_tiled_reference(qa: torch.Tensor, qr: torch.Tensor, lat: torch.Tensor, ctl: torch.Tensor, sink: torch.Tensor,
                          scale: float, tile: int, chunk: int = CHUNK, bn: int = BN) -> torch.Tensor:
    """The query-tiled program's schedule in plain torch (rows by range, `anc` None): `tile` consecutive rows a
    program; in each chunk the steps all of them take in full run on keys read once for the tile, each row's own step
    (`split_reference`'s expressions on the same shapes), then each row's remaining steps alone; a row keeps the
    chunks `split_reference` keeps and the same combine joins them. Its bits are `split_reference`'s (the test of the
    schedule on the host, tests/test_k_mla_tiled.py); the kernel's are the device's."""
    if chunk % bn:
        raise ValueError(f"a chunk of {chunk} keys in steps of {bn}")
    if int(tile) not in TILES:
        raise ValueError(f"tile {tile}: one of {TILES}")
    M, H, R = qa.shape
    out = torch.empty(M, H, R, dtype=qa.dtype, device=qa.device)
    dev = qa.device
    sk = sink.float().reshape(-1).to(dev)
    for t0 in range(0, M, int(tile)):
        ts = list(range(t0, min(t0 + int(tile), M)))
        ns_ = {t: int(ctl[t, 0]) for t in ts}
        top = max(ns_.values())
        k = lat[torch.arange(top, device=lat.device)].float()          # the tile's keys, read once
        q = {t: (qa[t].float(), qr[t].float()) for t in ts}
        parts: dict = {t: [] for t in ts}

        def step(t, kk, st):
            m, l, acc = st
            s = (q[t][0] @ kk[:, :R].T + q[t][1] @ kk[:, R:].T) * scale
            m_new = torch.maximum(m, s.max(1).values)
            p = torch.exp(s - m_new[:, None])
            alpha = torch.exp(m - m_new)
            return m_new, l * alpha + p.sum(1), acc * alpha[:, None] + p.to(torch.bfloat16).float() @ kk[:, :R]
        for c_lo in range(0, max(top, 1), chunk):
            hi = {t: min(c_lo + chunk, ns_[t]) for t in ts}
            c_full = c_lo + max(min(hi.values()) - c_lo, 0) // bn * bn
            st = {t: (torch.full((H,), -float("inf"), device=dev), torch.zeros(H, device=dev),
                      torch.zeros(H, R, device=dev)) for t in ts}
            for c0 in range(c_lo, c_full, bn):
                kk = k[c0:c0 + bn]
                for t in ts:
                    st[t] = step(t, kk, st[t])
            for t in ts:
                for c0 in range(c_full, hi[t], bn):
                    st[t] = step(t, k[c0:min(c0 + bn, hi[t])], st[t])
                if c_lo < ns_[t] or c_lo == 0:
                    parts[t].append(st[t])
        for t in ts:
            out[t] = _ref_combine(parts[t], sk, dev, qa.dtype)
    return out


class _Host:
    """The host's `split`: the reference, the class checked to cover each row's keys (with `tile`, rows by range on
    the query-tiled schedule's reference)."""

    def __init__(self, chunk: int, bn: int, tile: int = 0):
        self.chunk, self.bn, self.tile = int(chunk), int(bn), int(tile)
        self.__qualname__ = f"k_mla_full.split_reference.{self.chunk}.{self.bn}" + (f".t{self.tile}" if tile else "")

    def __call__(self, qa, qr, lat, ctl, anc, ns, sink, scale, bufs=None):
        if qa.shape[0] and int(ctl[:, 0].max()) > int(ns) * self.chunk:
            raise ValueError(f"class {ns} covers {int(ns) * self.chunk} keys, a row reads {int(ctl[:, 0].max())}")
        if self.tile and anc is None:
            return split_tiled_reference(qa, qr, lat, ctl, sink, scale, self.tile, self.chunk, self.bn)
        return split_reference(qa, qr, lat, ctl, anc, sink, scale, self.chunk, self.bn)


class _Device:
    def __init__(self, chunk: int, tile: int = 0):
        self.chunk, self.tile = int(chunk), int(tile)
        self.__qualname__ = f"k_mla_full.split.{self.chunk}" + (f".t{self.tile}" if tile else "")

    def __call__(self, qa, qr, lat, ctl, anc, ns, sink, scale, bufs=None):
        return split(qa, qr, lat, ctl, anc, ns, sink, scale, bufs, self.chunk, self.tile)


class _ClassOf:
    def __init__(self, chunk: int):
        self.chunk = int(chunk)
        self.__qualname__ = f"k_mla_full.class_of.{self.chunk}"

    def __call__(self, keys: int, max_len: int) -> int:
        return class_of(keys, max_len, self.chunk)


def group(chunk: int = CHUNK, device: bool = True, bn: int = BN, tile: int = 0):
    """`attn.mla`'s full kind's path members: `split` (the kernel, or on the host the reference in steps of `bn`),
    `class_of` and `anc` (the ancestors' width), for keys in chunks of `chunk` (CHUNK served; a test's smaller chunk
    crosses chunks on a short prompt). `tile` (TILES; 0, the default, the row program): a prompt chunk's rows on the
    query-tiled program, and the group's `chunk_launch` names it (the op's prompt step records it, so the plan digest
    does); decode steps and blocks are unchanged."""
    import types
    if int(tile) and int(tile) not in TILES:
        raise ValueError(f"tile {tile}: 0 or one of {TILES}")
    g = types.SimpleNamespace(split=_Device(chunk, tile) if device else _Host(chunk, bn, tile),
                              class_of=_ClassOf(chunk), anc=ANC)
    if int(tile):
        g.chunk_launch = f"split_q{int(tile)}"
    return g
