"""ENG-605 round 4 P2: tools/k_gemv_tile.py, a weight read as stored times a chunk's rows in tiles, against the row
kernel (engine/models/hy4_flash/kernels.py `gemv`, one program an element).

Threshold, written before any run (round 4 design, section 2 P2, class EQ): every element equal to `gemv`'s to the
bit (the fp32 words compared as int32, so a -0.0 against a +0.0 is a difference).

Any host (no Triton):
  1  the block shape is the row kernel's: the step width min(pow2(K), 4096) from 16, 8 warps; the program body of an
     element is `_gemv`'s, line for line
  2  the torch twin (`reference`): a row of an M-row call is its one-row call's
The kernel (the Triton interpreter: TRITON_INTERPRET=1 on a CPU; compiled on a CUDA device; skipped without Triton):
  3  every element equals `gemv`'s to the bit on K of at most one step of the K loop (K_ONE_STEP: 7, 100, 2,560 and
     4,096; LingSante's describe.TILE_MAX_K sends a wider call to `gemv`): a step's tail and a full step; M and N not
     multiples of the tile; the weight in fp16, bf16 and fp32; tiles 1x1, 8x8, 4x8, 16x4 and 3x5; zero rows (+0.0),
     negative zeros, large values; on a CUDA device also the release's shapes (2,048 rows x 512 router outputs and x 32
     head gates, K 2,560). Every case is compared and every differing one listed (round 4 rulings after window C,
     R4-C-3: T1')
  4  twins: an element does not depend on M, N or the tile: row i of an M-row call is its one-row call's (tile and
     `gemv`), a slice of the weight's outputs is the same slice of the whole call's
  5  collect-all (R4-C-3: T1 first): test 3's cases on K_ALL (window C's K 7, 100, 2,560, 4,097, 5,000 and K 4,096) and
     the release shapes, every case compared and recorded (env GEMV_TILE_COLLECT=PATH: every case to that JSON file;
     every differing one printed). Passes when no differing case has K of at most KB_MAX (where the K loop takes one
     step); a differing case past it is recorded, not a failure (those calls are `gemv`'s in the family)

Run: python tests/test_k_gemv_tile.py (1, 2); TRITON_INTERPRET=1 python tests/test_k_gemv_tile.py (all, the interpreter);
python tests/test_k_gemv_tile.py on a CUDA device (all, compiled).
"""

from __future__ import annotations

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import torch  # noqa: E402

from engine.models.hy4_flash import kernels as K  # noqa: E402
from tools import k_gemv_tile as KT  # noqa: E402

INTERP = os.environ.get("TRITON_INTERPRET") == "1"
TILES = ((1, 1), (8, 8), (4, 8), (16, 4), (3, 5))
DTYPES = (torch.float16, torch.bfloat16, torch.float32)
SHAPES = ((1, 1), (3, 5), (33, 17), (64, 32), (65, 33), (130, 9))
#: K of one step of the K loop (test 3), and test 5's: window C's K list with 4,096 added
K_ONE_STEP = (7, 100, 2560, 4096)
K_ALL = (7, 100, 2560, 4096, 4097, 5000)
RELEASE = ((2048, 512, torch.float16), (2048, 32, torch.float16), (2047, 512, torch.float16),
           (2048, 512, torch.bfloat16), (2048, 512, torch.float32))


def _skip(why):
    from scriptmode import Skip
    raise Skip(why)


def _dev() -> str:
    if not KT.HAVE_TRITON:
        _skip("no Triton (the kernel runs in the interpreter on the Spark CPU and compiled on its GPU)")
    if torch.cuda.is_available() and not INTERP:
        return "cuda"
    if INTERP:
        return "cpu"
    _skip("Triton without a CUDA device: run with TRITON_INTERPRET=1")


def _bits_equal(a, b) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype == torch.float32 and torch.equal(a.view(torch.int32),
                                                                                      b.view(torch.int32))


def _first(a, b):
    d = (a.view(torch.int32) != b.view(torch.int32)).nonzero()
    if not d.numel():
        return None
    i, j = (int(v) for v in d[0])
    return (i, j, float(a[i, j]), float(b[i, j]), int(d.shape[0]))


def _src(path, name) -> list[str]:
    """The stripped lines of a jit function's body in `path`."""
    lines = open(os.path.join(ROOT, path), encoding="utf-8").read().splitlines()
    start = next(i for i, ln in enumerate(lines) if re.match(rf"\s*def {name}\(", ln))
    ind = len(lines[start]) - len(lines[start].lstrip())
    body = []
    for ln in lines[start + 1:]:
        if ln.strip() and len(ln) - len(ln.lstrip()) <= ind:
            break
        if ln.strip() and not ln.strip().startswith("#"):
            body.append(ln.strip())
    return body


def _data(M, N, Kc, wdt, seed=0, dev="cpu"):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(M, Kc, generator=g)
    w = torch.randn(N, Kc, generator=g) * 0.05
    if M > 1:
        x[1] = 0.0                                       # a zero row: +0.0 sums
    if M > 2:
        x[2] = -0.0                                      # negative zeros: +0.0 + (-0.0) = +0.0
    if M > 3:
        x[3] *= 3000.0                                   # large values, cancellation
    if N > 2:
        w[2] = 0.0
    return x.to(torch.bfloat16).to(dev), w.to(wdt).to(dev)


def test_1_the_block_shape_is_the_row_kernels():
    launch = open(os.path.join(ROOT, "engine/models/hy4_flash/kernels.py"), encoding="utf-8").read()
    line = next(ln for ln in launch.splitlines() if ln.strip().startswith("_gemv[(B, N)]"))
    assert "KB=min(_pow2(K), 4096)" in line and "num_warps=8" in line, line
    assert (KT.KB_MAX, KT.WARPS, KT.KB_MIN) == (4096, 8, K._pow2(1))
    for k in (1, 7, 16, 17, 100, 2047, 2048, 2560, 4095, 4096, 4097, 5000, 1 << 14):
        assert KT.kb_of(k) == min(K._pow2(k), 4096), k
    row = _src("engine/models/hy4_flash/kernels.py", "_gemv")
    a, b = row.index("acc = tl.zeros([1], dtype=tl.float32)"), row.index("acc += tl.sum(x * w, axis=0)")
    body = row[a:b + 1]
    tile = _src("tools/k_gemv_tile.py", "_tile")
    at = tile.index(body[0])
    assert tile[at:at + len(body)] == body, (tile[at:at + len(body)], body)
    return f"step width and warps are gemv's; the element body is _gemv's {len(body)} lines"


def test_2_the_reference_is_row_invariant():
    for wdt in DTYPES:
        x, w = _data(9, 13, 300, wdt, seed=1)
        y = KT.reference(x, w)
        for i in range(x.shape[0]):
            assert _bits_equal(y[i:i + 1], KT.reference(x[i:i + 1], w)), (wdt, i)
        assert KT.reference(x[:0], w).shape == (0, 13)
    return "the twin's rows are its one-row calls'"


def _case(kind, Kc, wdt, M, N, tile, got, want) -> dict:
    """One compared case: its shape and, when it differs, how many elements, the first and the widest gap in ulps
    (the fp32 words as int32)."""
    c = {"kind": kind, "K": Kc, "dtype": str(wdt).replace("torch.", ""), "M": M, "N": N, "tile": list(tile),
         "elements": got.numel(), "steps": -(-Kc // KT.kb_of(Kc))}
    if got.shape != want.shape or got.dtype != want.dtype:
        c.update(equal=False, differ=got.numel(), first=f"shape/dtype {tuple(got.shape)} {got.dtype}")
        return c
    d = got.view(torch.int32).long() - want.view(torch.int32).long()
    nd = int((d != 0).sum())
    c.update(equal=nd == 0, differ=nd)
    if nd:
        c.update(first=list(_first(got, want)[:4]), max_ulps=int(d.abs().max()))
    return c


def _sweep(dev, ks) -> list[dict]:
    """Every case of test 3's set on K `ks` (and the release shapes on a CUDA device), each compared, none skipped."""
    cases = []
    for Kc in ks:
        for wdt in DTYPES:
            for M, N in SHAPES:
                x, w = _data(M, N, Kc, wdt, seed=Kc + M, dev=dev)
                want = K.gemv(x, w)
                for tile in TILES:
                    cases.append(_case("random", Kc, wdt, M, N, tile, KT.gemv(x, w, *tile), want))
    if dev == "cuda":
        for M, N, wdt in RELEASE:
            x, w = _data(M, N, 2560, wdt, seed=M + N, dev=dev)
            want = K.gemv(x, w)
            for tile in TILES:
                cases.append(_case("release", 2560, wdt, M, N, tile, KT.gemv(x, w, *tile), want))
    return cases


def _line(c) -> str:
    return (f"{c['kind']} K {c['K']} ({c['steps']} steps) {c['dtype']} M {c['M']} N {c['N']} tile {c['tile']}: "
            f"{c['differ']} of {c['elements']} differ, first {c.get('first')}, max {c.get('max_ulps')} ulps")


def test_3_the_kernel_equals_gemv_to_the_bit():
    dev = _dev()
    cases = _sweep(dev, K_ONE_STEP)
    bad = [c for c in cases if not c["equal"]]
    assert not bad, f"{len(bad)} of {len(cases)} cases differ: " + "; ".join(_line(c) for c in bad)
    n = sum(c["elements"] for c in cases if c["kind"] == "random")
    big = sum(c["elements"] for c in cases if c["kind"] == "release")
    return (f"{len(cases)} cases, K {K_ONE_STEP}: {n} elements equal ({dev}); release shapes {big} elements"
            + ("" if big else " (CUDA only)"))


def test_4_twins():
    dev = _dev()
    for wdt in DTYPES:
        x, w = _data(70, 40, 2560, wdt, seed=7, dev=dev)
        whole = KT.gemv(x, w)
        for i in (0, 1, 2, 3, 31, 63, 64, 69):
            one = x[i:i + 1].contiguous()
            assert _bits_equal(whole[i:i + 1], K.gemv(one, w)), (wdt, i, "gemv")
            assert _bits_equal(whole[i:i + 1], KT.gemv(one, w)), (wdt, i, "tile")
        for a, b in ((0, 1), (3, 11), (8, 16), (33, 40)):
            assert _bits_equal(whole[:, a:b], KT.gemv(x, w[a:b].contiguous(), 4, 8)), (wdt, a, b)
        assert _bits_equal(whole[5:68], KT.gemv(x[5:68].contiguous(), w, 16, 4)), wdt
    assert KT.gemv(x[:0], w).shape == (0, 40)
    return "an element is its one-row call's and its slice's, at every tile"


def test_5_collect_all():
    dev = _dev()
    cases = _sweep(dev, K_ALL)
    bad = [c for c in cases if not c["equal"]]
    inside = [c for c in bad if c["K"] <= KT.KB_MAX]
    for c in bad:
        print("  differs:", _line(c))
    path = os.environ.get("GEMV_TILE_COLLECT")
    if path:
        import json
        rec = {"kind": "k_gemv_tile_collect", "device": dev,
               "name": torch.cuda.get_device_name() if dev == "cuda" else "interpreter", "torch": torch.__version__,
               "triton": getattr(__import__("triton"), "__version__", "?"), "K": list(K_ALL), "kb_max": KT.KB_MAX,
               "cases": len(cases), "differing": len(bad), "differing_k_le_kb_max": len(inside),
               "differing_k": sorted({c["K"] for c in bad}), "all": cases}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
    assert not inside, (f"{len(inside)} differing cases at K <= {KT.KB_MAX}: "
                        + "; ".join(_line(c) for c in inside))
    ks = sorted({c["K"] for c in bad})
    return (f"{len(cases)} cases ({dev}), " + (f"{len(bad)} differ, all past K {KT.KB_MAX} (K {ks})" if bad else
                                                 "none differ") + (f"; recorded in {path}" if path else ""))


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
