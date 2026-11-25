"""ENG-605 D3, rule B1-R part X (round 4, ling3-serve/round4/rulings-windowC.md R4-C-2): the exact-sum twin of
tools/k_mla_full.py `split` against the serial row kernel (engine/models/hy4_flash/kernels.py `mla_rows`) and the
integer answer.

The inputs make every sum exact, so no order of the sums can change a bit (the ruling's set, written before any run):
  * the release's shapes: 32 heads, R 512, rope 64;
  * qa is 0; qr is 0 but rope channel 0, which holds 64;
  * a latent row's rope channel 0 holds 0 (a selected row) or -64 (an unselected one), its other rope channels 0: a
    selected key scores exactly 0, an unselected one 64 x -64 x scale (about -295.6), whose weight is exactly 0 in fp32;
  * a latent row's value half: channels 0 .. 17 the binary digits of the row's index, 18 .. 511 seeded integers in
    -8 .. 8; the latent rows past a row's keys are selected rows with values, so a read past n shows;
  * every weight is 0 or 1 and every sum an integer below 2^24.

The set: lengths LENGTHS (class `class_of(n, 131072)`); patterns: all selected, a seeded half, one selected key at
ONE_AT, only the last chunk's keys; read forms: a decode step (L = n - 1, through `anc`), a tree row whose 5 path rows
sit out of order past L (`anc`; `mla_rows` by its list), a range row (`anc` None), one 32-row tree block at L = 2,040
and one at L = 130,000; sinks: finite (-1e30) and learned (seeded).

The integer answer of a row: the value halves of its keys with the highest score (its selected keys; all its keys when
none is selected) summed in int64, then bf16(fp32(sum) x (1 / fp32(count))) in torch on the CPU.

  1  the twin (any host, no Triton): k_mla_full.split_reference (512-key chunks) equals its serial form (one chunk)
     on every row of the set, both sinks, and the integer answer with the finite sink (skipped on a CUDA host unless
     LINGSANTE_X_TWIN=1: it is torch on the CPU, the same there)
  2  X1 (compiled on a CUDA device only): `split` equals `mla_rows` on every row, both sinks
  3  X2 (compiled on a CUDA device only): with the finite sink, `split` equals the integer answer; `mla_rows` against
     the integer answer is recorded, not gated

Gates 2 and 3 are torch.equal. They count from the compiled run only (R4-S3-1: the interpreter's bf16 tl.dot is wrong),
so they skip without Triton, without a CUDA device and under TRITON_INTERPRET=1. Each collects every row and reports
the first that differs. LINGSANTE_X_OUT=PATH writes the record (counts, the differing rows) as JSON.

Run: python tests/test_k_mla_exact.py
"""

from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from engine.models.hy4_flash import kernels as K  # noqa: E402
from tools import k_mla_full as KF  # noqa: E402

H, R, RP = 32, 512, 64
SCALE = (128 + 64) ** -0.5
MAX_LEN = 131072
#: written before any run (rulings-windowC.md R4-C-2 part X)
LENGTHS = (513, 1024, 1025, 2047, 2048, 2049, 4096, 4097, 8192, 8193, 16384, 16385, 32768, 32769, 65536, 65537,
           130560, 131071, 131072)
BLOCK_LS = (2040, 130000)
FINITE = -1e30
#: rope channel 0 of a selected and an unselected latent row; the query's rope channel 0
SEL, UNSEL, QR0 = 0.0, -64.0, 64.0
#: latent rows past the longest row's keys (decoys: selected rows with values)
PAST = 48
#: a tree row's path past L: 5 cache rows, out of order
TREE_PATH = (7, 3, 20, 9, 21)
SEED = 20261125
INTERP = os.environ.get("TRITON_INTERPRET") == "1"


def _skip(why):
    from scriptmode import Skip
    raise Skip(why)


def _device() -> str:
    if not KF.HAVE_TRITON:
        _skip("no Triton: part X counts from the compiled run on a CUDA device only (R4-S3-1)")
    if INTERP:
        _skip("TRITON_INTERPRET=1: part X counts from the compiled run only (R4-S3-1, the interpreter's bf16 tl.dot)")
    if not torch.cuda.is_available():
        _skip("no CUDA device: part X counts from the compiled run only")
    return "cuda"


def one_at(n: int) -> list:
    """The one-key pattern's positions (virtual columns) at length n."""
    return sorted({p for p in (0, 31, 32, 511, 512, 513, n - 513, n - 512, n - 33, n - 32, n - 1) if 0 <= p < n})


def patterns(n: int) -> list:
    """(name, flags over the n virtual columns, bool [n])."""
    g = torch.Generator().manual_seed(SEED + n)
    out = [("all", torch.ones(n, dtype=torch.bool)), ("half", torch.rand(n, generator=g) < 0.5)]
    for p in one_at(n):
        f = torch.zeros(n, dtype=torch.bool)
        f[p] = True
        out.append((f"one@{p}", f))
    last = torch.zeros(n, dtype=torch.bool)
    last[(-(-n // KF.CHUNK) - 1) * KF.CHUNK:] = True
    out.append(("last_chunk", last))
    return out


def values(N: int, device) -> torch.Tensor:
    """The latents' value halves [N, R] (int64): row r's binary digits in channels 0 .. 17, seeded integers in -8 .. 8
    in 18 .. 511."""
    g = torch.Generator().manual_seed(SEED)
    v = torch.randint(-8, 9, (N, R), generator=g, dtype=torch.int64)
    r = torch.arange(N, dtype=torch.int64)
    for b in range(18):
        v[:, b] = (r >> b) & 1
    return v.to(device)


class Lat:
    """One latent buffer [N, R + RP] bf16 of the largest length: the value half fixed, rope channel 0 set per case."""

    def __init__(self, N: int, device):
        self.N = N
        self.v = values(N, device)
        self.lat = torch.zeros(N, R + RP, dtype=torch.bfloat16, device=device)
        self.lat[:, :R] = self.v.to(torch.bfloat16)

    def flags(self, rows: torch.Tensor) -> None:
        """rope channel 0 of every latent row: selected where `rows` (bool [N]) says so."""
        self.lat[:, R] = torch.where(rows.to(self.lat.device), SEL, UNSEL).to(torch.bfloat16)


def queries(M: int, device):
    qa = torch.zeros(M, H, R, dtype=torch.bfloat16, device=device)
    qr = torch.zeros(M, H, RP, dtype=torch.bfloat16, device=device)
    qr[:, :, 0] = QR0
    return qa, qr


def sinks(device) -> dict:
    g = torch.Generator().manual_seed(SEED + 1)
    return {"finite": torch.full((H,), FINITE, dtype=torch.float32, device=device),
            "learned": torch.randn(H, generator=g).float().to(device)}


def integer_answer(v: torch.Tensor, pos: torch.Tensor, sel: torch.Tensor) -> torch.Tensor:
    """bf16 [H, R] of one row: its keys' latent rows `pos` (int64 [n]) with their flags `sel` (bool [n])."""
    keep = pos[sel.to(pos.device)] if bool(sel.any()) else pos
    s = torch.zeros(R, dtype=torch.int64, device=v.device)
    for a in range(0, keep.numel(), 16384):                     # int64, exact in any order
        s += v.index_select(0, keep[a:a + 16384]).sum(0)
    s = s.cpu()
    c = torch.tensor(float(keep.numel()), dtype=torch.float32)
    row = (s.to(torch.float32) * (torch.tensor(1.0, dtype=torch.float32) / c)).to(torch.bfloat16)
    return row.unsqueeze(0).expand(H, R).contiguous()


def cases(N_of=None):
    """Every single-row case of the set: (n, pattern name, form, the row's latent rows pos int64 [n], its flags over
    the virtual columns, the latent rows' flags bool [N], L, its path past L or None, N)."""
    for n in LENGTHS:
        N = n + PAST
        for pname, f in patterns(n):
            for form in ("decode", "range", "tree"):
                rows = torch.ones(N, dtype=torch.bool)               # decoys: selected
                if form == "tree":
                    L = n - len(TREE_PATH)
                    path = [L + d for d in TREE_PATH]
                    pos = torch.tensor(list(range(L)) + path, dtype=torch.int64)
                    rows[L:] = True
                else:
                    L, path = n - 1, None
                    pos = torch.arange(n, dtype=torch.int64)
                rows[pos] = f
                yield n, pname, form, pos, f, rows, L, path, N


def block_cases():
    """The 32-row tree blocks: (L, pattern name, latent rows' flags bool [N], parents, paths (block rows), N)."""
    for L in BLOCK_LS:
        g = torch.Generator().manual_seed(SEED + L)
        parents = [-1] + [int(torch.randint(0, i, (1,), generator=g)) for i in range(1, 32)]
        paths = []
        for i, p in enumerate(parents):
            paths.append([i] if p < 0 else paths[p] + [i])
        N = L + 32 + PAST
        pats = [("all", torch.ones(N, dtype=torch.bool))]
        h = torch.ones(N, dtype=torch.bool)
        h[:L + 32] = torch.rand(L + 32, generator=g) < 0.5
        pats.append(("half", h))
        for p in sorted({x for x in (0, 31, 32, 511, 512, 513, L - 513, L - 512, L - 33, L - 32, L - 1, L + 3)
                         if 0 <= x < L + 32}):
            f = torch.ones(N, dtype=torch.bool)
            f[:L + 32] = False
            f[p] = True
            pats.append((f"one@{p}", f))
        last = torch.ones(N, dtype=torch.bool)
        last[:(L // KF.CHUNK) * KF.CHUNK] = False
        pats.append(("last_chunk", last))
        for pname, rows in pats:
            yield L, pname, rows, parents, paths, N


def _row_inputs(n, L, path, form, device):
    """split's ctl and anc, mla_rows' ctl3 and sel, for one row."""
    ctl = torch.tensor([[n, L]], dtype=torch.int32, device=device)
    anc = torch.zeros(1, KF.ANC, dtype=torch.int32, device=device)
    if form == "decode":
        anc[0, 0] = n - 1
    elif form == "tree":
        anc[0, :len(path)] = torch.tensor(path, dtype=torch.int32)
    ctl3 = torch.tensor([[0, n, 1 if form == "tree" else 0]], dtype=torch.int32, device=device)
    if form == "tree":
        sel = torch.tensor([list(range(L)) + list(path)], dtype=torch.int32, device=device)
    else:
        sel = torch.zeros(1, 1, dtype=torch.int32, device=device)
    return ctl, (None if form == "range" else anc), ctl3, sel


def _block_inputs(L, paths, device):
    M = len(paths)
    ctl = torch.tensor([[L + len(pa), L] for pa in paths], dtype=torch.int32, device=device)
    anc = torch.zeros(M, KF.ANC, dtype=torch.int32, device=device)
    width = L + max(len(pa) for pa in paths)
    ctl3 = torch.tensor([[0, L + len(pa), 1] for pa in paths], dtype=torch.int32, device=device)
    sel = torch.zeros(M, width, dtype=torch.int32, device=device)
    pos = []
    for i, pa in enumerate(paths):
        rows = [L + x for x in pa]
        anc[i, :len(rows)] = torch.tensor(rows, dtype=torch.int32)
        p = list(range(L)) + rows
        sel[i, :len(p)] = torch.tensor(p, dtype=torch.int32)
        pos.append(torch.tensor(p, dtype=torch.int64))
    return ctl, anc, ctl3, sel, pos


def _first_diff(got, want):
    d = (got.float() - want.float()).abs()
    i = int(d.flatten().argmax())
    h, c = divmod(i, got.shape[-1])
    return {"max_abs": float(d.max()), "elements": int((d > 0).sum()), "head": h, "channel": c,
            "got": float(got.flatten()[i]), "want": float(want.flatten()[i])}


def _record(rec):
    path = os.environ.get("LINGSANTE_X_OUT")
    if path:
        with open(path, "w") as f:
            json.dump(rec, f, indent=1)


# ------------------------------------------------------------------ 1
def test_the_twin_equals_the_integer_answer():
    """split_reference in 512-key chunks = its serial form = the integer answer (finite sink), every row of the set."""
    if torch.cuda.is_available() and os.environ.get("LINGSANTE_X_TWIN") != "1":
        _skip("a CUDA host: the twin is the CPU's (about 11 minutes of torch on 2 threads); LINGSANTE_X_TWIN=1 runs it")
    dev = "cpu"
    lat = Lat(max(LENGTHS) + PAST, dev)
    blat = Lat(max(BLOCK_LS) + 32 + PAST, dev)
    qa, qr = queries(1, dev)
    sk = sinks(dev)
    rows = bad = 0
    first = None
    for n, pname, form, pos, f, flags, L, path, N in cases():
        lat.flags(torch.cat([flags, torch.ones(lat.N - N, dtype=torch.bool)]))
        ctl, anc, _, _ = _row_inputs(n, L, path, form, dev)
        want = integer_answer(lat.v, pos, f)
        for kind, s in sk.items():
            a = KF.split_reference(qa, qr, lat.lat, ctl, anc, s, SCALE)
            b = KF.split_reference(qa, qr, lat.lat, ctl, anc, s, SCALE, chunk=1 << 30)
            rows += 1
            ok = torch.equal(a, b) and (kind != "finite" or torch.equal(a[0], want))
            if not ok:
                bad += 1
                first = first or {"n": n, "pattern": pname, "form": form, "sink": kind,
                                  "serial": _first_diff(a[0], b[0]), "integer": _first_diff(a[0], want)}
    for L, pname, flags, parents, paths, N in block_cases():
        blat.flags(torch.cat([flags, torch.ones(blat.N - N, dtype=torch.bool)]))
        ctl, anc, _, _, pos = _block_inputs(L, paths, dev)
        q2a, q2r = queries(len(paths), dev)
        for kind, s in sk.items():
            a = KF.split_reference(q2a, q2r, blat.lat, ctl, anc, s, SCALE)
            b = KF.split_reference(q2a, q2r, blat.lat, ctl, anc, s, SCALE, chunk=1 << 30)
            for i in range(len(paths)):
                rows += 1
                f = flags[pos[i]]
                ok = torch.equal(a[i], b[i]) and (kind != "finite" or torch.equal(a[i], integer_answer(blat.v, pos[i], f)))
                if not ok:
                    bad += 1
                    first = first or {"block": L, "pattern": pname, "row": i, "sink": kind,
                                      "serial": _first_diff(a[i], b[i])}
    assert not bad, f"the twin: {bad} of {rows} rows differ; first {first}"
    return f"cpu twin: {rows} rows, split_reference = its serial form = the integer answer (finite sink)"


# ------------------------------------------------------------------ 2, 3
def _device_run():
    dev = _device()
    lat = Lat(max(LENGTHS) + PAST, dev)
    blat = Lat(max(BLOCK_LS) + 32 + PAST, dev)
    qa, qr = queries(1, dev)
    sk = sinks(dev)
    rec = {"rows": 0, "x1_bad": [], "x2_rows": 0, "x2_bad": [], "rows_vs_integer_bad": 0,
           "set": {"lengths": list(LENGTHS), "blocks": list(BLOCK_LS), "forms": ["decode", "range", "tree", "block32"],
                   "sinks": list(sk), "max_len": MAX_LEN, "chunk": KF.CHUNK, "seed": SEED}}

    def check(where, got, serial, want):
        rec["rows"] += 1
        if not torch.equal(got, serial):
            rec["x1_bad"].append({**where, **_first_diff(got, serial)})
        if want is not None:
            rec["x2_rows"] += 1
            w = want.to(got.device)
            if not torch.equal(got, w):
                rec["x2_bad"].append({**where, **_first_diff(got, w)})
            if not torch.equal(serial, w):
                rec["rows_vs_integer_bad"] += 1
    for n, pname, form, pos, f, flags, L, path, N in cases():
        lat.flags(torch.cat([flags, torch.ones(lat.N - N, dtype=torch.bool)]))
        ctl, anc, ctl3, sel = _row_inputs(n, L, path, form, dev)
        ns = KF.class_of(n, MAX_LEN)
        want = integer_answer(lat.v, pos.to(dev), f)
        for kind, s in sk.items():
            got = KF.split(qa, qr, lat.lat, ctl, anc, ns, s, SCALE, bufs=None if anc is None else {})
            serial = K.mla_rows(qa, qr, lat.lat, ctl3, sel, s, SCALE)
            torch.cuda.synchronize()
            check({"n": n, "class": ns, "pattern": pname, "form": form, "sink": kind}, got[0], serial[0],
                  want if kind == "finite" else None)
    for L, pname, flags, parents, paths, N in block_cases():
        blat.flags(torch.cat([flags, torch.ones(blat.N - N, dtype=torch.bool)]))
        ctl, anc, ctl3, sel, pos = _block_inputs(L, paths, dev)
        q2a, q2r = queries(len(paths), dev)
        ns = KF.class_of(int(ctl[:, 0].max()), MAX_LEN)
        for kind, s in sk.items():
            got = KF.split(q2a, q2r, blat.lat, ctl, anc, ns, s, SCALE, bufs={})
            serial = K.mla_rows(q2a, q2r, blat.lat, ctl3, sel, s, SCALE)
            torch.cuda.synchronize()
            for i in range(len(paths)):
                want = integer_answer(blat.v, pos[i].to(dev), flags[pos[i]]) if kind == "finite" else None
                check({"block": L, "class": ns, "pattern": pname, "row": i, "n": L + len(paths[i]), "sink": kind},
                      got[i], serial[i], want)
    return rec


_RUN: dict = {}


def _run_once():
    if "rec" not in _RUN:
        _RUN["rec"] = _device_run()
        _record(_RUN["rec"])
    return _RUN["rec"]


def test_x1_split_equals_mla_rows():
    rec = _run_once()
    bad = rec["x1_bad"]
    assert not bad, f"X1: {len(bad)} of {rec['rows']} rows differ from mla_rows; first {bad[0]}"
    return f"cuda: X1 {rec['rows']} rows, split = mla_rows on every row (both sinks)"


def test_x2_split_equals_the_integer_answer():
    rec = _run_once()
    bad = rec["x2_bad"]
    assert not bad, (f"X2: {len(bad)} of {rec['x2_rows']} finite-sink rows differ from the integer answer; first "
                     f"{bad[0]} (mla_rows against it: {rec['rows_vs_integer_bad']} rows differ, recorded)")
    return (f"cuda: X2 {rec['x2_rows']} finite-sink rows, split = the integer answer; mla_rows against it: "
            f"{rec['rows_vs_integer_bad']} rows differ (recorded, not gated)")


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
