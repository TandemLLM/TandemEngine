"""ENG-498 (R23, and `mlp.dense` with it): the MLP ops against the families' own code, on the CPU (LFM2.5's tiny
model, its row kernels in the Triton interpreter).

  1  `mlp.moe` as LFM2.5's description builds it (engine/models/lfm2_moe/describe.py): its rows equal the engine's
     `moe_rows` at 1 to 33 rows, and a prompt chunk equals the engine's prompt lines (the router on the library
     GEMM, the experts each once over their rows, the combine), bit for bit
  2  twins: an M-row call's rows are the M one-row calls' rows
  3  `mlp.dense` equals the engine's dense MLP lines, rows and chunk
  4  `mlp.combine`'s host rule is LFM2.5's and Flint's `combine_reference` and Hy4-flash's host combine, bit for bit
  5  `route.topk`'s reference is LFM2.5's router rule (bf16 scores) and Flint's (fp32 scores), bit for bit
  6  experts not in a bank take the family's row kernel; without one the bind says so

Run: python tests/test_ops_mlp.py
"""

from __future__ import annotations

import os
import sys
import unittest
import types

os.environ.setdefault("TRITON_INTERPRET", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from engine.methods.ops.mlp_combine import Combine, combine_reference  # noqa: E402
from engine.methods.ops.mlp_moe import Experts  # noqa: E402
from engine.methods.ops.route_topk import RouteTopK  # noqa: E402

SKIP = None


def _skip():
    try:
        import triton  # noqa: F401
    except ImportError:
        raise unittest.SkipTest("no Triton (LFM2.5's row kernels run in its interpreter here)")
    return None


def _tiny():
    from engine.models.lfm2_moe.describe import Parts
    from tests.test_lfm2_moe_engine import tiny
    cfg, eng, _ = tiny()
    return cfg, eng, Parts(cfg, eng.W, eng.experts, device="cpu", max_len=eng.max_len)


def _n(M, H, seed=0):
    g = torch.Generator().manual_seed(1000 * seed + M)
    return torch.randn(M, H, generator=g).to(torch.bfloat16)


def _same(a, b, what):
    if isinstance(a, tuple):
        for x, y in zip(a, b):
            _same(x, y, what)
        return
    assert a.dtype == b.dtype and a.shape == b.shape, (what, a.dtype, b.dtype, a.shape, b.shape)
    assert torch.equal(a, b), (what, (a.float() - b.float()).abs().max().item())


def test_moe_rows_and_chunk_are_the_engines():
    if _skip():
        return _skip()
    from engine.models.lfm2_moe import kernels as K
    cfg, eng, P = _tiny()
    li = cfg.moe_layers[0]
    moe = P.moe(li)
    rows, chunk = moe.bind("block", "cpu")[0], moe.bind("chunk", "cpu")[0]
    for M in (1, 2, 5, 16, 32, 33):
        n = _n(M, cfg.hidden_size)
        _same(rows(None, n), eng.moe_rows(n, li), f"rows M={M}")
    for T in (3, 40, 129):
        n = _n(T, cfg.hidden_size, 1)
        logits = F.linear(n, eng._gate[li]).float()
        ids, wts = K.router(logits, eng._bias.get(li), cfg.num_experts_per_tok, cfg.routed_scaling_factor)
        want = K.combine_reference(eng._moe_bf16_chunk(n, ids, li), ids, wts)
        _same(chunk(None, n), want, f"chunk T={T}")
    return "rows at 1..33 and chunks of 3, 40, 129 equal the engine's"


def test_moe_twins():
    if _skip():
        return _skip()
    cfg, eng, P = _tiny()
    rows = P.moe(cfg.moe_layers[-1]).bind("block", "cpu")[0]
    for M in (2, 7, 32):
        n = _n(M, cfg.hidden_size, 2)
        block = rows(None, n)
        lone = torch.cat([rows(None, n[i:i + 1]) for i in range(M)])
        _same(block, lone, f"twin M={M}")


def test_dense_rows_and_chunk_are_the_engines():
    if _skip():
        return _skip()
    cfg, eng, P = _tiny()
    li = next(i for i in range(cfg.num_hidden_layers) if not cfg.is_moe(i))
    f, I = f"layers.{li}.feed_forward.", cfg.intermediate_size
    dense = P.dense(li)
    for regime, Ms in (("block", (1, 3, 32)), ("chunk", (3, 40, 129))):
        step = dense.bind(regime, "cpu")[0]
        for M in Ms:
            n = _n(M, cfg.hidden_size, 3)
            gu = eng._fused(n, f, "w13", ("w1", "w3"))
            want = eng.lin(F.silu(gu[:, :I]) * gu[:, I:], eng.W[f + "w2.weight"])
            _same(step(None, n), want, f"dense {regime} M={M}")


def test_the_combine_rule_is_every_familys_host_combine():
    from engine.models.hy4_flash.engine import Hy4FlashEngine
    from engine.models.lfm2_moe import kernels as LK
    g = torch.Generator().manual_seed(4)
    M, S, H = 9, 3, 16
    yd = torch.randn(M * S, H, generator=g)
    ids = torch.stack([torch.randperm(8, generator=g)[:S] for _ in range(M)]).to(torch.int32)
    wts = torch.rand(M, S, generator=g)
    bf = Combine().bind("block")[0](None, yd, ids, wts)
    _same(bf, LK.combine_reference(yd, ids, wts), "LFM2.5 / Flint combine_reference")
    bare = object.__new__(Hy4FlashEngine)
    bare.kernels, bare.dtype = False, torch.float32
    _same(Combine(torch.float32).bind("row")[0](None, yd, ids, wts), Hy4FlashEngine.combine(bare, yd, ids, wts),
          "Hy4-flash's host combine")
    _same(combine_reference(yd, ids, wts), bf, "the reference")


def test_the_router_rule_is_lfm_and_flints():
    from engine.models.flint import kernels as FK
    from engine.models.lfm2_moe import kernels as LK
    g = torch.Generator().manual_seed(5)
    logits = torch.randn(11, 8, generator=g) * 3
    bias = torch.randn(8, generator=g) * 0.1
    lfm = RouteTopK(None, k=2, rule="sigmoid", bias=bias, renorm=True, scale=2.5, eps=1e-6, score_dtype=torch.bfloat16)
    _same(lfm.reference(None, logits), LK.router_reference(logits, bias, 2, 2.5), "LFM2.5's rule")
    fl = RouteTopK(None, k=3, rule="sigmoid", bias=bias, renorm=True, scale=4.0, eps=1e-20)
    _same(fl.reference(None, logits), FK.router_reference(logits, bias, 3, 1e-20, scale=4.0), "Flint's rule")
    sel = RouteTopK(lambda x: (x[:, :2].to(torch.int32), x[:, :2]), k=2).bind("row")[0]
    ids, w = sel(None, logits)
    assert ids.shape == (11, 2) and torch.equal(w, logits[:, :2])


def test_experts_of_another_form_take_the_familys_kernel():
    e = types.SimpleNamespace(w13=torch.zeros(4, 8, 16), w2=torch.zeros(4, 16, 4), E=4)
    try:
        Experts(e).bind("row")
    except ValueError as err:
        assert "row kernel is handed in" in str(err)
    else:
        raise AssertionError("plain experts bound rows without a kernel")
    got = Experts(e, rows=lambda n, ids, b: n + 1).bind("block")[0](None, torch.zeros(2, 16), None)
    assert torch.equal(got, torch.ones(2, 16))
    yd = Experts(e).bind("chunk")[0](None, torch.ones(3, 16), torch.tensor([[0, 1], [1, 2], [3, 0]]))
    assert yd.shape == (6, 16) and yd.dtype == torch.float32


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
