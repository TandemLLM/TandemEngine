"""ENG-496 (R21, R22): the formats and the `linear`, `head`, `embed` and `pick` ops against each family's own
products, on the CPU references, at 1, 2, 16, 32, 33, 127, 128, 129 and 4,096 rows.

Each family's rule is handed to the formats as its description will hand it (the row limit, the row kernel, the
rates it decodes, what a CPU takes, the chunk regime's rule), and the op's output equals the family's own `lin`
(`mm` for NemotronH's prompt chunk) and `head` bit for bit, on every weight kind the family holds: EXL3 blocks (a
padded and cut one for Hy4-flash), plain bf16 weights, int8 rows and fp16 matrices, packed weights with their own
product, and Ornith's split groups (parts side by side). The families' methods are called on bare objects carrying
only what they read. The row kernels of the Triton families run in the interpreter.

  1  each family's `lin` (and NemotronH's `mm`) equals `linear` at every row count
  2  each family's `head` equals `head`, into a given fp32 buffer and without one
  3  `embed` is the table's rows; `pick` is argmax, its host copy too
  4  the products' properties: row kernels R and block-invariant, a chunk on them X; the slab and the library
     GEMM G; the plan digest's scalars name the rule

Run: python tests/test_ops_linear.py
"""

from __future__ import annotations

import os
import sys
import unittest
import types

os.environ.setdefault("TRITON_INTERPRET", "1")         # the families' row kernels in the interpreter, on the CPU

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import torch  # noqa: E402

from engine.methods.formats.base import pick  # noqa: E402
from engine.methods.formats.bf16 import Plain  # noqa: E402
from engine.methods.formats.exl3 import Exl3  # noqa: E402
from engine.methods.formats.int8_rows import Int8Rows  # noqa: E402
from engine.methods.formats.nvfp4 import Nvfp4  # noqa: E402
from engine.methods.ops.embed import Embed  # noqa: E402
from engine.methods.ops.head import Head  # noqa: E402
from engine.methods.ops.linear import Linear  # noqa: E402
from engine.methods.ops.pick import Pick  # noqa: E402

ROWS = (1, 2, 16, 32, 33, 127, 128, 129, 4096)
#: rows for a rule that takes a CPU's EXL3 rows one call a row (each call decodes the weight again)
HEAD_ROWS = (1, 32, 33, 129)
K_, N_ = 256, 128


def _triton() -> bool:
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


def _x(M: int, K: int = K_, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed * 7919 + M)
    return torch.randn(M, K, generator=g).to(torch.bfloat16)


def _exl3(N=N_, K=K_, kb=4, seed=1, out_fp32=False):
    from tools import exl3_linear as X
    w = X.random_block(N, K, kb, device="cpu", seed=seed)
    return X.EXL3Block(w.t, w.suh, w.svh, out_fp32=True) if out_fp32 else w


def _plain(N=N_, K=K_, seed=2, dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(N, K, generator=g) * 0.05).to(dtype)


class _Packed:
    """A packed weight's interface (tools/nvfp4_relu2, tools/iq2_linear): `matmul(x, out=None, f32=False)`."""

    def __init__(self, w):
        self.w, self.shape = w, tuple(w.shape)
        self.N, self.K = self.shape

    def matmul(self, x, out=None, f32=False):
        y = torch.nn.functional.linear(x, self.w)
        y = y.float() if f32 else y
        return y if out is None else out.copy_(y)


def _same(a, b, what):
    assert a.dtype == b.dtype and a.shape == b.shape, (what, a.dtype, b.dtype, a.shape, b.shape)
    assert torch.equal(a, b), (what, (a.float() - b.float()).abs().max().item())


def _check(name, formats, family, weights, rows=ROWS, regime="block"):
    """Every weight (all K_ wide) at every row count: the op's step equals the family's product."""
    n = 0
    for wname, w in weights:
        step = Linear(w, formats).bind(regime)[0]
        for M in rows:
            x = _x(M)
            _same(step(None, x), family(x, w), f"{name} {wname} {regime} M={M}")
            n += 1
    return n


# ------------------------------------------------------------------ each family's rule, as its description hands it
def lfm():
    from engine.models.lfm2_moe import engine as E
    from engine.models.lfm2_moe import kernels as K
    return [Exl3(rows_max=E.ROWS_MAX, kernel="dense", rates=E.DENSE_K), Plain(rows=K.linear_rows, rows_max=E.ROWS_MAX)]


def flint():
    from engine.models.flint import engine as E
    return [Exl3(rows_max=E.ROWS_MAX, kernel="dense_rows", rates=E.DENSE_K, host="each"), Nvfp4(),
            Plain(rows=E.LK.linear_rows, rows_max=E.ROWS_MAX)]


def nemotron_h():
    from engine.models.nemotron_h import engine as E
    return [Exl3(rows_max=E.BLOCK_ROWS, kernel="dense_rows" if E.DENSE_ROWS else "dense", rates=E.DENSE_K,
                 calls=E.ROWS_MAX, host="each", chunk="method"), Nvfp4(),
            Plain(rows=E.K.linear_rows, rows_max=E.BLOCK_ROWS, chunk="linear")]


def flashnext():
    from engine.models.flashnext import engine as E
    return [Exl3(rows_max=E.DENSE_MAX, kernel="dense"), Int8Rows(), Plain(cast=True), Nvfp4()]


def hy4(cuts):
    from engine.models.hy4_flash import engine as E
    return [Exl3(rows_max=E.BLOCK, kernel="dense", small=("dense_rows", 1, 16), host="dequant", pad=True, cuts=cuts),
            Plain(cast=True, cuts=cuts)]


def test_lfm2_moe_lin_and_head():
    if not _triton():
        raise unittest.SkipTest("no Triton (the row kernels run in its interpreter here)")
    from engine.models.lfm2_moe.engine import Lfm2MoeEngine as E
    fmts = lfm()
    n = _check("lfm2_moe", fmts, lambda x, w: E.lin(None, x, w), [("exl3", _exl3()), ("exl3.k25", _exl3(kb=25)),
                                                                   ("bf16", _plain())])
    n += _check("lfm2_moe", fmts, lambda x, w: E.lin(None, x, w), [("bf16", _plain())], regime="chunk")
    n += _heads("lfm2_moe", fmts, lambda n_, w, out: E.head(types.SimpleNamespace(head_weight=lambda: w), n_, out=out))
    return f"{n} products equal"


def test_flint_lin_and_head():
    if not _triton():
        raise unittest.SkipTest("no Triton (the row kernels run in its interpreter here)")
    from engine.models.flint.engine import FlintEngine as E
    fmts = flint()
    n = _check("flint", fmts, lambda x, w: E.lin(None, x, w),
               [("exl3", _exl3()), ("packed", _Packed(_plain())), ("bf16", _plain())])
    n += _heads("flint", fmts, lambda n_, w, out: E.head(types.SimpleNamespace(head_weight=lambda: w), n_, out=out),
                packed=True)
    return f"{n} products equal"


def test_nemotron_h_lin_mm_and_head():
    if not _triton():
        raise unittest.SkipTest("no Triton (the row kernels run in its interpreter here)")
    from engine.models.nemotron_h.engine import NemotronHEngine as E
    fmts = nemotron_h()
    ws = [("exl3", _exl3()), ("packed", _Packed(_plain())), ("bf16", _plain())]
    n = _check("nemotron_h", fmts, lambda x, w: E.lin(None, x, w), ws)
    n += _check("nemotron_h", fmts, lambda x, w: E.mm(x, w), ws, rows=(1, 33, 129, 4096), regime="chunk")
    n += _heads("nemotron_h", fmts, lambda n_, w, out: E.head(types.SimpleNamespace(head_weight=lambda: w), n_, out=out),
                packed=True)
    return f"{n} products equal (the rows' rule and the prompt's)"


def test_flashnext_and_ornith_lin():
    from engine.models.flashnext.engine import FlashNextEngine
    from engine.models.qwen3_5_moe.engine import Qwen35MoeEngine
    from engine.models.qwen3_5_moe.load import SplitGroup
    fmts = flashnext()
    bare = object.__new__(FlashNextEngine)
    q8 = types.SimpleNamespace(q=(torch.randn(N_, K_) * 30).round().clamp(-127, 127).to(torch.int8),
                               s=torch.rand(N_) * 0.01 + 0.001)
    q8.dequant = lambda: q8.q.float() * q8.s[:, None]
    ws = [("exl3", _exl3()), ("int8", q8), ("fp16", _plain(dtype=torch.float16)), ("bf16", _plain()),
          ("fp32", _plain(dtype=torch.float32)), ("packed", _Packed(_plain()))]
    n = _check("flashnext", fmts, lambda x, w: FlashNextEngine.lin(bare, x, w), ws)
    orn = object.__new__(Qwen35MoeEngine)
    sg = SplitGroup([_exl3(N=128, seed=3), _exl3(N=256, kb=3, seed=4)], ["a", "b"])
    for M in ROWS:
        x = _x(M)
        _same(Linear(None, fmts, parts=sg.blocks).bind("block")[0](None, x), Qwen35MoeEngine.lin(orn, x, sg),
              f"ornith split M={M}")
        n += 1
    return f"{n} products equal (Ornith's split groups as parts)"


def test_hy4_lin_with_padding_and_cuts():
    from engine.models.hy4_flash.engine import Hy4FlashEngine
    cuts = {}
    fmts = hy4(cuts)
    bare = object.__new__(Hy4FlashEngine)
    bare.kernels, bare.cuts, bare.block_rows = False, cuts, True
    padded, plain = _exl3(N=256, K=256, seed=5), _plain(N=96, K=200)
    cuts[id(padded)], cuts[id(plain)] = 200, 90
    n = 0
    for wname, w, K in (("exl3", _exl3(), K_), ("exl3.padded", padded, 200), ("bf16.cut", plain, 200)):
        step = Linear(w, fmts).bind("block")[0]
        for M in ROWS:
            x = _x(M, K=K)
            got, want = step(None, x), Hy4FlashEngine.lin(bare, x, w)
            _same(got, want, f"hy4 {wname} M={M}")
            n += 1
    assert step(None, _x(3, K=200)).shape == (3, 90)
    return f"{n} products equal, the padded weight cut to 200 columns"


def _heads(name, fmts, family, packed=False):
    n = 0
    weights = [("exl3", _exl3(out_fp32=True), HEAD_ROWS), ("bf16", _plain(), ROWS)]
    if packed:
        weights.append(("packed", _Packed(_plain()), HEAD_ROWS))
    for wname, w, rows in weights:
        step = Head(w, fmts).bind("block")[0]
        for M in rows:
            x = _x(M)
            _same(step(None, x), family(x, w, None), f"{name} head {wname} M={M}")
            a, b = torch.zeros(M, N_), torch.zeros(M, N_)
            step(None, x, a)
            family(x, w, b)
            _same(a, b, f"{name} head {wname} M={M} into a buffer")
            n += 2
    return n


def test_embed_and_pick():
    W = _plain(N=64, K=32, dtype=torch.float32)
    tok = torch.tensor([3, 0, 63, 3])
    st = Embed(W).bind("row")[0]
    assert torch.equal(st(None, tok), W[tok]) and Embed(W).columns() == ("tok",)
    lanes = types.SimpleNamespace(parts=[types.SimpleNamespace(d={"tok": tok[:2]}), types.SimpleNamespace(d={"tok": tok[2:]})])
    assert torch.equal(st(lanes), W[tok])
    lg = torch.tensor([[0.0, 2.0, 2.0], [5.0, -1.0, 4.0]])
    nxt, host = torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long)
    Pick().bind("block")[0](None, lg, nxt, host)
    assert nxt.tolist() == [1, 0] and host.tolist() == [1, 0]


def test_the_products_properties():
    from tools.exl3_linear import CHUNK_UNTIL
    w = _exl3()
    f = Exl3(rows_max=32, kernel="dense")
    assert f.bind(w, "row").props.as_dict() == {"block_invariant": True, "cut": "R", "chunk_equals_row": False}
    assert f.bind(w, "chunk", rows=16).props.chunk_equals_row
    big = f.bind(w, "chunk", rows=4096)
    assert big.props.cut == ("G" if 4096 > CHUNK_UNTIL else "R") and "exl3_linear.exl3_matmul" in big.launches
    assert f.bind(_exl3(kb=25), "chunk", rows=64).props.cut == "G"          # a half-integer rate: the slab
    p = Plain(rows=lambda x, w, out=None, f32=False: x, rows_max=32, chunk="linear")
    assert p.bind(_plain(), "block", rows=33).props.cut == "G" and p.bind(_plain(), "block", rows=32).props.cut == "R"
    assert p.bind(_plain(), "chunk", rows=16).props.cut == "G"
    assert Int8Rows().bind(_plain(dtype=torch.float16), "chunk").props.chunk_equals_row
    s = f.bind(w, "block").scalars
    assert s["rows_max"] == 32 and s["kernel"] == "dense" and s["kb"] == 4 and s["host"] == "kernel"
    try:
        pick([Exl3()], _plain())
    except TypeError as e:
        assert "Tensor" in str(e)
    else:
        raise AssertionError("an EXL3 format took a tensor")


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
