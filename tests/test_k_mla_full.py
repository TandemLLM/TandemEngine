"""ENG-605 D3 (path.md WP16): tools/k_mla_full.py, the latent attention in fixed 512-key chunks, against the serial
row kernel (engine/models/hy4_flash/kernels.py `mla_rows`) and its torch reference (`mla_rows_reference`).

Thresholds, written before any run (round 4 design, section 2 D3; WP12's P3 rule, ling3-serve/wp12/rules.md): past one
chunk a row's output against `mla_rows_reference`, rel = l2(got - ref) / l2(ref) over the row's [heads, R]: worst
<= 5e-2, median <= 1e-2. Every other check is torch.equal.

The reference (any host, no Triton):
  1  the launch shape is the serial kernel's (HB, BN, warps, stages), the classes double from 4 chunks
  2  up to one chunk the reference's rows are its serial form's (chunk >= n) bit for bit: the combine of one chunk
     is exact; a row read through `anc` is the row read by range over the same keys laid out in place
  3  past one chunk, within the P3 rule of `mla_rows_reference`
The kernel (the Triton interpreter: TRITON_INTERPRET=1 on a CPU; compiled on a CUDA device; skipped without Triton):
  4  up to 512 keys every row equals `mla_rows` to the bit: chains (through `anc` and by range) and a tree's rows
     (through `anc`; `mla_rows` by its list of the same keys), learned and finite sinks, at the release's shapes
     (32 heads, R 512, rope 64)
  5  past 512 keys within the P3 rule of `mla_rows_reference` (and its distance from `mla_rows` printed)
  6  the class never moves a row: the same call in its class and in classes 2x and 4x wider
  7  twins, M = 1..32: every row of an M-row block (a tree across a chunk border) is its one-row call's, with the
     call site's buffers and in a prompt chunk's row groups; a prompt chunk's range rows equal the chain's `anc` rows;
     the buffers are kept by (class, rows)

Run: python tests/test_k_mla_full.py (the reference); TRITON_INTERPRET=1 python tests/test_k_mla_full.py (the kernel
in the interpreter); python tests/test_k_mla_full.py on a CUDA device (the kernel compiled).
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from engine.models.hy4_flash import kernels as K  # noqa: E402
from tools import k_mla_full as KF  # noqa: E402

#: written before any run (WP12's P3 rule)
RULE = {"worst": 5e-2, "median": 1e-2}
#: the release's latent shapes (LingSante-3.1-air-VL: 32 heads, kv_lora_rank 512, rope 64, qk 192)
H, R, RP = 32, 512, 64
SCALE = (128 + 64) ** -0.5
INTERP = os.environ.get("TRITON_INTERPRET") == "1"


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


def _rows(spec, N, h=H, r=R, rp=RP, seed=0, sharp=()):
    """Rows from spec [(n, L, path)]: path None (a chain: its ancestors L .. n - 1) or the latent rows of its path
    (n - L of them, past every committed row). -> (qa, qr, lat, ctl int32 [M, 2], anc int32 [M, ANC], sink, list
    form (ctl3, sel) of the same keys for `mla_rows`)."""
    g = torch.Generator().manual_seed(seed)
    M = len(spec)
    qa = torch.randn(M, h, r, generator=g) * 0.5
    for i in sharp:
        qa[i] *= 6.0
    qa, qr = qa.to(torch.bfloat16), (torch.randn(M, h, rp, generator=g) * 0.5).to(torch.bfloat16)
    lat = (torch.randn(N, r + rp, generator=g) * 0.5).to(torch.bfloat16)
    sink = torch.randn(h, generator=g).float()
    ctl = torch.zeros(M, 2, dtype=torch.int32)
    anc = torch.zeros(M, KF.ANC, dtype=torch.int32)
    width = max(n for n, _, _ in spec)
    ctl3 = torch.zeros(M, 3, dtype=torch.int32)
    sel = torch.zeros(M, max(width, 1), dtype=torch.int32)
    for i, (n, L, path) in enumerate(spec):
        d = n - L
        assert 0 <= d <= KF.ANC
        pa = list(range(L, n)) if path is None else list(path)
        assert len(pa) == d and all(p >= L and p < N for p in pa)
        ctl[i] = torch.tensor([n, L])
        anc[i, :d] = torch.tensor(pa, dtype=torch.int32)
        ctl3[i] = torch.tensor([0, n, 0 if path is None else 1])
        sel[i, :n] = torch.tensor(list(range(L)) + pa, dtype=torch.int32)
    return qa, qr, lat, ctl, anc, sink, (ctl3, sel)


def _to(dev, *ts):
    return [t.to(dev) if torch.is_tensor(t) else t for t in ts]


def _rel(got, want) -> list:
    return [((got[i].float() - want[i].float()).norm() / want[i].float().norm()).item() for i in range(got.shape[0])]


def _rule(rels, what):
    s = sorted(rels)
    worst, median = s[-1], s[len(s) // 2]
    assert worst <= RULE["worst"] and median <= RULE["median"], (what, worst, median)
    return worst, median


def _same(a, b, what):
    assert a.shape == b.shape and a.dtype == b.dtype, (what, a.shape, b.shape, a.dtype, b.dtype)
    if not torch.equal(a, b):
        bad = (a.float() - b.float()).abs().flatten(1).amax(1)
        raise AssertionError(f"{what}: rows differ {torch.nonzero(bad).flatten().tolist()[:8]}, max {bad.max().item()}")


def _spec_one_chunk(N0=600):
    """Rows up to 512 keys: chains and tree rows at several lengths, around the step and chunk borders."""
    out = []
    for n in (1, 2, 31, 32, 33, 64, 255, 480, 511, 512):
        out.append((n, n - 1, None))                      # a decode step: one ancestor, itself
        if n >= 6:
            L = n - 5
            out.append((n, L, [L + 3, L + 7, L + 9, L + 20, L + 21]))  # a tree's row: its path in the block's rows
            out.append((n, L, None))                      # a chain's row at depth 4
    return out


# ------------------------------------------------------------------ 1
def test_the_launch_shape_and_the_classes():
    assert (KF.HB, KF.BN, KF.WARPS, KF.STAGES) == (K.MLA_HB, K.MLA_BN, K.MLA_WARPS, K.MLA_STAGES)
    assert KF.CHUNK == 512 and KF.CHUNK % KF.BN == 0 and KF.ANC == 33
    assert KF.classes(131072) == [4, 8, 16, 32, 64, 128, 256], KF.classes(131072)
    assert [KF.class_of(k, 131072) for k in (1, 2048, 2049, 32768, 32769, 131072)] == [4, 4, 8, 64, 128, 256]
    assert KF.class_of(5000, 1024) == 16
    g = KF.group()
    assert g.class_of(2049, 131072) == 8 and g.anc == KF.ANC
    return f"HB {KF.HB}, BN {KF.BN}, warps {KF.WARPS}, stages {KF.STAGES}; classes {KF.classes(131072)}"


# ------------------------------------------------------------------ 2
def test_the_reference_one_chunk_is_its_serial_form():
    h, r, rp = 4, 64, 16
    spec = _spec_one_chunk()
    qa, qr, lat, ctl, anc, sink, _ = _rows(spec, 640, h, r, rp, seed=1, sharp=(3, 7))
    got = KF.split_reference(qa, qr, lat, ctl, anc, sink, SCALE)
    serial = KF.split_reference(qa, qr, lat, ctl, anc, sink, SCALE, chunk=1 << 30)
    _same(got, serial, "one chunk against the serial form")
    # the same keys laid out in place (the path's latents at L .. n - 1): read by range, the same bits
    for i, (n, L, path) in enumerate(spec):
        lat2 = lat.clone()
        lat2[L:n] = lat[anc[i, :n - L].long()]
        one = KF.split_reference(qa[i:i + 1], qr[i:i + 1], lat2, ctl[i:i + 1], None, sink, SCALE)
        _same(one, got[i:i + 1], f"row {i} through anc against its keys by range")
    # a finite sink is no sink
    fin = torch.full((h,), -1e30)
    a = KF.split_reference(qa, qr, lat, ctl, anc, fin, SCALE)
    b = KF.split_reference(qa, qr, lat, ctl, anc, fin, SCALE, chunk=1 << 30)
    _same(a, b, "the finite sink: one chunk against the serial form")
    return f"{len(spec)} rows of 1 .. 512 keys: equal; through anc = by range"


# ------------------------------------------------------------------ 3
def test_the_reference_past_a_chunk_within_the_rule():
    h, r, rp = 4, 64, 16
    spec = [(n, n - 1, None) for n in (513, 700, 1024, 1025, 1500, 2048, 2049, 3000)]
    spec += [(1100, 1095, [1096, 1099, 1150, 1151, 1160]), (2100, 2090, list(range(2200, 2210)))]
    qa, qr, lat, ctl, anc, sink, (ctl3, sel) = _rows(spec, 3100, h, r, rp, seed=2, sharp=(2,))
    got = KF.split_reference(qa, qr, lat, ctl, anc, sink, SCALE)
    ref = K.mla_rows_reference(qa, qr, lat, ctl3, sel, sink, SCALE)
    worst, median = _rule(_rel(got, ref), "the reference against mla_rows_reference")
    return f"{len(spec)} rows of 513 .. 3000 keys: worst {worst:.2e}, median {median:.2e} (rule 5e-2, 1e-2)"


# ------------------------------------------------------------------ 4
def test_the_kernel_equals_mla_rows_up_to_a_chunk():
    dev = _dev()
    spec = _spec_one_chunk()
    out = []
    for sink_kind in ("learned", "finite"):
        qa, qr, lat, ctl, anc, sink, (ctl3, sel) = _rows(spec, 640, seed=3, sharp=(4, 9))
        if sink_kind == "finite":
            sink = torch.full((H,), -1e30)
        qa, qr, lat, ctl, anc, sink, ctl3, sel = _to(dev, qa, qr, lat, ctl, anc, sink, ctl3, sel)
        want = K.mla_rows(qa, qr, lat, ctl3, sel, sink, SCALE)
        ns = KF.class_of(int(ctl[:, 0].max()), 4096)
        got = KF.split(qa, qr, lat, ctl, anc, ns, sink, SCALE, bufs={})
        _same(got, want, f"{sink_kind} sink: split against mla_rows")
        # chains also by range (a prompt chunk's read): the same bits
        ch = [i for i, (_, _, p) in enumerate(spec) if p is None]
        g2 = KF.split(qa[ch], qr[ch], lat, ctl[ch].contiguous(), None, ns, sink, SCALE)
        _same(g2, want[ch], f"{sink_kind} sink: chains by range against mla_rows")
        out.append(f"{sink_kind}: {len(spec)} rows equal")
    return f"{dev}: " + "; ".join(out)


# ------------------------------------------------------------------ 5
def test_the_kernel_past_a_chunk_within_the_rule():
    dev = _dev()
    spec = [(n, n - 1, None) for n in (513, 544, 1024, 1025, 1500, 2048, 2049, 4100)]
    spec += [(1100, 1095, [1096, 1099, 1150, 1151, 1160]), (2100, 2090, list(range(4200, 4210)))]
    qa, qr, lat, ctl, anc, sink, (ctl3, sel) = _rows(spec, 4300, seed=4, sharp=(1, 6))
    ref = K.mla_rows_reference(qa, qr, lat, ctl3, sel, sink, SCALE)
    qa, qr, lat, ctl, anc, sink, ctl3, sel = _to(dev, qa, qr, lat, ctl, anc, sink, ctl3, sel)
    ns = KF.class_of(int(ctl[:, 0].max()), 4096)
    got = KF.split(qa, qr, lat, ctl, anc, ns, sink, SCALE, bufs={})
    worst, median = _rule(_rel(got.cpu(), ref), "split against mla_rows_reference")
    serial = K.mla_rows(qa, qr, lat, ctl3, sel, sink, SCALE)
    sw = max(_rel(serial.cpu(), ref))
    d = max(_rel(got.cpu(), serial.cpu()))
    return (f"{dev}: {len(spec)} rows of 513 .. 4100 keys: worst {worst:.2e}, median {median:.2e} (rule 5e-2, 1e-2); "
            f"mla_rows' worst {sw:.2e}; split against mla_rows worst {d:.2e}")


# ------------------------------------------------------------------ 6
def test_the_class_never_moves_a_row():
    dev = _dev()
    spec = [(n, n - 1, None) for n in (1, 300, 512, 513, 1030, 2000)] + [(900, 895, [896, 899, 1500, 1501, 1502])]
    qa, qr, lat, ctl, anc, sink, _ = _rows(spec, 2100, seed=5)
    qa, qr, lat, ctl, anc, sink = _to(dev, qa, qr, lat, ctl, anc, sink)
    ns = KF.class_of(2000, 2048)
    base = KF.split(qa, qr, lat, ctl, anc, ns, sink, SCALE, bufs={}).clone()
    for wide in (2 * ns, 4 * ns):
        _same(KF.split(qa, qr, lat, ctl, anc, wide, sink, SCALE, bufs={}), base, f"class {wide} against {ns}")
        _same(KF.split(qa, qr, lat, ctl, anc, wide, sink, SCALE), base, f"class {wide}, no buffers")
    return f"{dev}: classes {ns}, {2 * ns}, {4 * ns} equal"


# ------------------------------------------------------------------ 7
def test_twins_m_1_to_32():
    dev = _dev()
    h = 16                                               # one head tile: the twins property does not see the heads
    L = 600                                              # a block across the chunk border at 512 keys
    g = torch.Generator().manual_seed(6)
    # a tree of 32 rows: row i's parent a random earlier row, depth by its path
    parents = [-1] + [int(torch.randint(0, i, (1,), generator=g)) for i in range(1, 32)]
    paths = []
    for i, p in enumerate(parents):
        paths.append([i] if p < 0 else paths[p] + [i])
    spec_all = [(L + len(pa), L, [L + x for x in pa]) for pa in paths]
    qa, qr, lat, ctl, anc, sink, _ = _rows(spec_all, L + 40, h=h, seed=7)
    qa, qr, lat, ctl, anc, sink = _to(dev, qa, qr, lat, ctl, anc, sink)
    ns = KF.class_of(L + 32, 4096)
    alone = torch.stack([KF.split(qa[i:i + 1], qr[i:i + 1], lat, ctl[i:i + 1], anc[i:i + 1], ns, sink, SCALE,
                                  bufs={})[0].clone() for i in range(32)])
    bufs: dict = {}
    for M in range(1, 33):
        got = KF.split(qa[:M], qr[:M], lat, ctl[:M], anc[:M], ns, sink, SCALE, bufs=bufs)
        _same(got, alone[:M], f"M {M}: rows of the block against their one-row calls")
    assert sorted(bufs) == [("mla", ns, M) for M in range(1, 33)], sorted(bufs)
    kept = bufs[("mla", ns, 32)]["pacc"]
    KF.split(qa, qr, lat, ctl, anc, ns, sink, SCALE, bufs=bufs)
    assert bufs[("mla", ns, 32)]["pacc"] is kept, "a call site's buffers are kept"
    # a prompt chunk's row groups (partials too small for one group): the same rows
    old = KF.PARTIAL_BYTES
    try:
        KF.PARTIAL_BYTES = 5 * (h * ns * (R + 2) * 4)
        _same(KF.split(qa, qr, lat, ctl, anc, ns, sink, SCALE), alone, "rows in groups of 5")
    finally:
        KF.PARTIAL_BYTES = old
    # a chain's rows by range equal the same rows through `anc` (the prompt chunk's read and the block's)
    chain = [(L + d + 1, L, None) for d in range(32)]
    qa2, qr2, lat2, ctl2, anc2, sink2, _ = _rows(chain, L + 40, h=h, seed=8)
    qa2, qr2, lat2, ctl2, anc2, sink2 = _to(dev, qa2, qr2, lat2, ctl2, anc2, sink2)
    _same(KF.split(qa2, qr2, lat2, ctl2, None, ns, sink2, SCALE),
          KF.split(qa2, qr2, lat2, ctl2, anc2, ns, sink2, SCALE, bufs={}), "a chain by range against through anc")
    return f"{dev}: M = 1..32 at length {L} (class {ns}): every row its one-row call's; row groups; range = anc"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
