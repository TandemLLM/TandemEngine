"""ENG-605 round 4 P4: tools/k_mla_full.py's query-tiled program (a prompt chunk's rows, `tile` rows a program over one
key chunk, each row's own sums in the row program's order) against its row program (D3's `split` at T rows).

Thresholds, written before any run (round 4 design, section 2 P4, "EQ against D3"): every check is equality of the
bits (bf16 outputs compared as int16 words, so a -0.0 against a +0.0 is a difference). The tiled program equals the
row program at T = 1, 2, 16, 33 and 2,048 rows, or it is rejected.

The reference (any host, no Triton):
  1  the tiles and the group: TILES, `group(tile=)` names its program (`chunk_launch`), the default group has none,
     an unknown tile refused; the host's `split` takes the tiled schedule only for rows that read ranges
  2  the tiled schedule's reference equals `split_reference` to the bit: a prompt chunk's rows (T = 1, 2, 16, 33,
     2,048 at several starts, across chunk borders in small chunks) and rows of any keys (0 keys, fewer than the
     chunk's start, falling, equal), every tile, learned and finite sinks
The kernel (the Triton interpreter: TRITON_INTERPRET=1 on a CPU; compiled on a CUDA device; skipped without Triton):
  3  the tiled program equals the row program to the bit at T = 1, 2, 16, 33, 2,048, every tile of TILES, the release's
     shapes (32 heads, R 512, rope 64; the interpreter: 16 heads at T = 2,048), a prompt chunk's rows at starts 0, 600
     (a chunk border inside the call) and, compiled, 30,720 (the 32k prompt's last chunk, class 64); the query's rope
     half a strided view as the op hands it; learned and finite sinks
  4  the same on rows of any keys, with the call site's buffers and in row groups (partials too small for one group,
     a group not a whole number of tiles); rows read through `anc` (a decode step's, a block's) never take the tile

Run: python tests/test_k_mla_tiled.py (the reference); TRITON_INTERPRET=1 python tests/test_k_mla_tiled.py (the kernel
in the interpreter); python tests/test_k_mla_tiled.py on a CUDA device (the kernel compiled).
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from tools import k_mla_full as KF  # noqa: E402

#: the release's latent shapes (LingSante-3.1-air-VL: 32 heads, kv_lora_rank 512, rope 64, qk 192)
H, R, RP, NOPE = 32, 512, 64, 128
SCALE = (128 + 64) ** -0.5
INTERP = os.environ.get("TRITON_INTERPRET") == "1"
#: written before any run (design P4)
T_ROWS = (1, 2, 16, 33, 2048)


def _skip(why):
    from scriptmode import Skip
    raise Skip(why)


def _dev() -> str:
    if not KF.HAVE_TRITON:
        _skip("no Triton (the kernel runs in the interpreter on the Spark CPU and compiled on its GPU)")
    if torch.cuda.is_available() and not INTERP:
        return "cuda"
    if INTERP:
        return "cpu"
    _skip("Triton without a CUDA device: run with TRITON_INTERPRET=1")


def _bits(a, b, what):
    assert a.shape == b.shape and a.dtype == b.dtype, (what, a.shape, b.shape, a.dtype, b.dtype)
    wa, wb = a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)
    if not torch.equal(wa, wb):
        bad = (wa != wb).flatten(1).sum(1)
        rows = torch.nonzero(bad).flatten().tolist()
        raise AssertionError(f"{what}: rows differ {rows[:8]} ({len(rows)} rows), max |d| "
                             f"{(a.float() - b.float()).abs().max().item()}")


def _call(ns_list, N, h=H, r=R, rp=RP, seed=0, sharp=(), strided=False):
    """Rows by range with the keys `ns_list` (one a row): (qa, qr, lat, ctl int32 [M, 2] (n, L = n), sink). With
    `strided` qr is the rope half of a [M, h, NOPE + rp] query, as `attn.mla` hands it (q[..., nope:])."""
    g = torch.Generator().manual_seed(seed)
    M = len(ns_list)
    qa = torch.randn(M, h, r, generator=g) * 0.5
    for i in sharp:
        qa[i % M] *= 6.0
    qa = qa.to(torch.bfloat16)
    if strided:
        q = (torch.randn(M, h, NOPE + rp, generator=g) * 0.5).to(torch.bfloat16)
        qr = q[..., NOPE:]
    else:
        qr = (torch.randn(M, h, rp, generator=g) * 0.5).to(torch.bfloat16)
    lat = (torch.randn(N, r + rp, generator=g) * 0.5).to(torch.bfloat16)
    sink = torch.randn(h, generator=g).float()
    ctl = torch.tensor([[n, n] for n in ns_list], dtype=torch.int32).reshape(M, 2)
    return qa, qr, lat, ctl, sink


def _prompt(T, start):
    """A prompt chunk's rows: T rows at positions start .. start + T - 1, each over the keys up to itself."""
    return [start + i + 1 for i in range(T)]


#: rows of any keys: none, fewer than a chunk's start, falling, equal, around the step and chunk borders
ODD = [0, 1, 700, 3, 512, 513, 0, 31, 32, 33, 1100, 1100, 1099, 64, 2, 600, 511, 1024, 1025, 5, 0]


def _to(dev, *ts):
    return [t.to(dev) if torch.is_tensor(t) else t for t in ts]


# ------------------------------------------------------------------ 1
def test_the_tiles_and_the_group():
    assert KF.TILES == (1, 2, 3, 4), KF.TILES
    g0 = KF.group()
    assert not hasattr(g0, "chunk_launch") and g0.split.tile == 0 and g0.split.__qualname__ == "k_mla_full.split.512"
    for t in KF.TILES:
        g = KF.group(tile=t)
        assert g.chunk_launch == f"split_q{t}" and g.split.tile == t, (t, vars(g))
        assert g.split.__qualname__ == f"k_mla_full.split.512.t{t}"
        h = KF.group(device=False, tile=t)
        assert h.split.tile == t and h.split.__qualname__ == f"k_mla_full.split_reference.512.32.t{t}"
    assert KF.group(device=False).split.__qualname__ == "k_mla_full.split_reference.512.32"
    for bad in (5, -1, 8):
        try:
            KF.group(tile=bad)
        except ValueError as e:
            assert "tile" in str(e)
        else:
            raise AssertionError(f"tile {bad} was taken")
    # the host's split: rows by range on the tiled schedule, rows through anc on split_reference (a stand-in counts)
    seen = []
    real_t, real_s = KF.split_tiled_reference, KF.split_reference
    KF.split_tiled_reference = lambda *a, **k: seen.append("tiled") or real_t(*a, **k)
    KF.split_reference = lambda *a, **k: seen.append("rows") or real_s(*a, **k)
    try:
        qa, qr, lat, ctl, sink = _call([3, 4], 8, 2, 16, 8)
        h = KF.group(device=False, tile=2).split
        h(qa, qr, lat, ctl, None, 4, sink, SCALE)
        h(qa, qr, lat, ctl, torch.zeros(2, KF.ANC, dtype=torch.int32), 4, sink, SCALE)
        KF.group(device=False).split(qa, qr, lat, ctl, None, 4, sink, SCALE)
    finally:
        KF.split_tiled_reference, KF.split_reference = real_t, real_s
    assert seen == ["tiled", "rows", "rows"], seen
    return f"tiles {KF.TILES}; the program named split_q<tile>; the host's tile only for rows by range"


# ------------------------------------------------------------------ 2
def test_the_tiled_schedule_is_split_reference():
    h, r, rp = 4, 64, 16
    out = []
    cases = []
    # T = 1, 2, 16, 33 in the served chunk and in small chunks (several borders inside the call), at several starts
    for T in (1, 2, 16, 33):
        for start in (0, 5, 30, 600):
            cases.append((f"T {T} at {start}", _prompt(T, start), 512, 32))
            cases.append((f"T {T} at {start}, chunk 64", _prompt(T, start), 64, 16))
    cases.append(("T 2048 at 0, chunk 512", _prompt(2048, 0), 512, 32))
    cases.append(("T 2048 at 100, chunk 256", _prompt(2048, 100), 256, 32))
    cases.append(("odd rows", ODD, 512, 32))
    cases.append(("odd rows, chunk 64", ODD, 64, 16))
    for name, ns_list, chunk, bn in cases:
        N = max(ns_list) + 3
        qa, qr, lat, ctl, sink = _call(ns_list, N, h, r, rp, seed=len(ns_list) + chunk, sharp=(1, 7))
        want = KF.split_reference(qa, qr, lat, ctl, None, sink, SCALE, chunk, bn)
        for sk in ("learned", "finite"):
            s_ = sink if sk == "learned" else torch.full((h,), -1e30)
            if sk == "finite":
                want = KF.split_reference(qa, qr, lat, ctl, None, s_, SCALE, chunk, bn)
            for t in KF.TILES if len(ns_list) < 2048 else (2, 4):
                got = KF.split_tiled_reference(qa, qr, lat, ctl, s_, SCALE, t, chunk, bn)
                _bits(got, want, f"{name}, {sk} sink, tile {t}")
        out.append(name)
    return f"{len(out)} calls (T 1, 2, 16, 33, 2,048; odd rows), every tile, both sinks: equal to the bit"


# ------------------------------------------------------------------ 3
def test_the_kernel_tiled_equals_the_row_program():
    dev = _dev()
    out = []
    for T in T_ROWS:
        h = 16 if (INTERP and T == 2048) else H
        starts = (0,) if (INTERP and T == 2048) else (0, 600) + ((30720,) if (dev == "cuda" and T == 2048) else ())
        for start in starts:
            ns_list = _prompt(T, start)
            N = max(ns_list) + 7
            qa, qr, lat, ctl, sink = _call(ns_list, N, h, seed=T + start, sharp=(0, 5), strided=True)
            qa, qr, lat, ctl, sink = _to(dev, qa, qr, lat, ctl, sink)
            ns = KF.class_of(int(ctl[:, 0].max()), max(N, 4096))
            for sk in ("learned", "finite"):
                s_ = sink if sk == "learned" else torch.full((h,), -1e30, device=dev)
                want = KF.split(qa, qr, lat, ctl, None, ns, s_, SCALE)
                for t in KF.TILES:
                    got = KF.split(qa, qr, lat, ctl, None, ns, s_, SCALE, tile=t)
                    _bits(got, want, f"T {T} at {start} (class {ns}), {sk} sink, tile {t}")
            out.append(f"T {T} at {start} (h {h}, class {ns})")
    return f"{dev}: " + "; ".join(out) + f": tiles {KF.TILES} equal the row program, both sinks"


# ------------------------------------------------------------------ 4
def test_the_kernel_tiled_on_any_rows_buffers_groups_and_paths():
    dev = _dev()
    h = 16
    qa, qr, lat, ctl, sink = _call(ODD, max(ODD) + 9, h, seed=21, sharp=(2, 10), strided=True)
    qa, qr, lat, ctl, sink = _to(dev, qa, qr, lat, ctl, sink)
    ns = KF.class_of(int(ctl[:, 0].max()), 4096)
    want = KF.split(qa, qr, lat, ctl, None, ns, sink, SCALE)
    alone = torch.stack([KF.split(qa[i:i + 1], qr[i:i + 1], lat, ctl[i:i + 1], None, ns, sink, SCALE)[0]
                         for i in range(len(ODD))])
    _bits(want, alone, "the row program: rows of any keys against their one-row calls")
    for t in KF.TILES:
        _bits(KF.split(qa, qr, lat, ctl, None, ns, sink, SCALE, tile=t), want, f"any rows, tile {t}")
        _bits(KF.split(qa, qr, lat, ctl, None, 2 * ns, sink, SCALE, tile=t), want, f"any rows, class {2 * ns}, tile {t}")
        bufs: dict = {}
        _bits(KF.split(qa, qr, lat, ctl, None, ns, sink, SCALE, bufs=bufs, tile=t).clone(), want,
              f"any rows, the call site's buffers, tile {t}")
        assert sorted(bufs) == [("mla", ns, len(ODD))], sorted(bufs)
    # row groups: partials for 5 rows a group (not a whole number of tiles of 2, 3 or 4)
    old = KF.PARTIAL_BYTES
    try:
        KF.PARTIAL_BYTES = 5 * (h * ns * (R + 2) * 4)
        for t in KF.TILES:
            _bits(KF.split(qa, qr, lat, ctl, None, ns, sink, SCALE, tile=t), want, f"rows in groups of 5, tile {t}")
        KF.PARTIAL_BYTES = 1
        _bits(KF.split(qa, qr, lat, ctl, None, ns, sink, SCALE, tile=4), want, "one row a group, tile 4")
    finally:
        KF.PARTIAL_BYTES = old
    # rows through anc (a block's chain at a chunk border): the tile is not taken, the bits are tile 0's
    L = 600
    chain = [L + d + 1 for d in range(17)]
    qa2, qr2, lat2, ctl2, sink2 = _call(chain, L + 40, h, seed=22)
    ctl2[:, 1] = L
    anc = torch.zeros(17, KF.ANC, dtype=torch.int32)
    for i in range(17):
        anc[i, :i + 1] = torch.arange(L, L + i + 1, dtype=torch.int32)
    qa2, qr2, lat2, ctl2, sink2, anc = _to(dev, qa2, qr2, lat2, ctl2, sink2, anc)
    ns2 = KF.class_of(L + 17, 4096)
    base = KF.split(qa2, qr2, lat2, ctl2, anc, ns2, sink2, SCALE, bufs={}).clone()
    for t in KF.TILES:
        _bits(KF.split(qa2, qr2, lat2, ctl2, anc, ns2, sink2, SCALE, bufs={}, tile=t), base, f"through anc, tile {t}")
    return (f"{dev}: {len(ODD)} rows of 0 .. {max(ODD)} keys, classes {ns} and {2 * ns}, buffers, groups of 5 and 1; "
            f"a chain through anc: tile 0's bits at every tile")


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
