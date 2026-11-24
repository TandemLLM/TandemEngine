"""ENG-504 (R29d): the self-check (engine/methods/passes/selfcheck.py) on the CPU.

  1  on tests/families/toy.py's model it passes every case: chains of every width up to the widest block the runtime
     admits (its defaults), a tree, two lanes in one pass, a state rebuilt from the sequence's image; with the prompt
     fed by decode steps (the row pass alone) and by the prompt pass (its default)
  2  on LFM2.5's description (its row kernels in the Triton interpreter) it passes
  3  a block regime that is not the decode step's (one ulp added to a block's logits) fails at the first chain's first
     row, and the result says where (the prompt fed by decode steps: the row pass alone)
  4  `graphs`: every decode step and lone verify of the check goes through it (a CPU's stand-in that runs each pass as
     it comes), and the result is the check's without it

Run: python tests/test_passes_selfcheck.py
"""

from __future__ import annotations

import os
import sys
import unittest

os.environ.setdefault("TRITON_INTERPRET", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from engine.methods.passes.runtime import Runtime  # noqa: E402
from engine.methods.passes.selfcheck import self_check  # noqa: E402
from families import toy  # noqa: E402

PROMPT = [5, 9, 31, 17, 22, 3, 40, 41, 12, 7]


def test_every_case_passes_on_a_model_of_library_ops():
    rt = Runtime(toy.model(layers=1, block_rows=12), "cpu", 128)
    for feed in ("decode", None):
        res = self_check(rt, PROMPT, feed=feed, log=None)
        assert res["ok"], (feed, res)
        kinds = {c for c, _ in res["cases"]}
        assert kinds == {"chain", "tree", "lanes", "image"} and res["rows"] == 12, res
        assert sorted(w for c, w in res["cases"] if c == "chain") == list(range(2, 13)), "every width to the widest"
    return f"{len(res['cases'])} cases over {res['rows']} rows"


def test_it_passes_on_lfm():
    try:
        import triton  # noqa: F401
    except ImportError:
        raise unittest.SkipTest("no Triton (LFM2.5's row kernels run in its interpreter here)")
    from engine.models.lfm2_moe.describe import describe
    from tests.test_lfm2_moe_engine import tiny
    cfg, eng, _ = tiny()
    rt = Runtime(describe(cfg, eng.W, eng.experts, device="cpu", max_len=eng.max_len), "cpu", eng.max_len)
    res = self_check(rt, PROMPT, steps=8, widths=(2, 4, 8), log=None)
    assert res["ok"], res
    return f"{len(res['cases'])} cases"


def test_a_block_that_is_not_the_decode_step_fails():
    rt = Runtime(toy.model(layers=1), "cpu", 128)
    pl = rt.plans["block"]
    head = pl.head

    def off(ctx, n):
        head(ctx, n)
        for p in ctx.parts:
            p.rb["logits"].view(-1)[:1].view(torch.int32).add_(1)
    pl.head = off
    res = self_check(rt, PROMPT, steps=6, widths=(2, 4), feed="decode", log=None)
    assert not res["ok"] and res["first_diff"] == ("chain", 2, 0), res


class _Eager:
    """GraphCache's interface on a CPU: each pass run as it comes, its key kept."""

    def __init__(self):
        self.keys = []

    def run(self, k, fn, states=()):
        self.keys.append(k)
        fn()


def test_the_graphs_are_handed_to_the_passes():
    rt = Runtime(toy.model(layers=1, block_rows=6), "cpu", 128)
    g = _Eager()
    res = self_check(rt, PROMPT, feed="decode", log=None, graphs=g)
    assert res == self_check(rt, PROMPT, feed="decode", log=None), res
    chains = sum(1 for c, _ in res["cases"] if c == "chain")
    regimes = [k[1] for k in g.keys]
    # the decode steps of the prompt (fed twice: the second lane's state too) and of the recorded steps; every chain,
    # the tree and the image (the lanes' joint pass takes no graphs)
    assert regimes.count("row") == 2 * len(PROMPT) + res["rows"] and regimes.count("block") == chains + 2, regimes
    return f"{len(g.keys)} passes through the graphs"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
