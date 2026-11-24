"""ENG-601 (WP9): tools/k_route_groups.py, the grouped router select, in the Triton interpreter (or on a device).

  1  the choice is `route.topk`'s grouped rule on the kernel's own scores (sigmoid=False, the scores given): ids equal
     on every row, and the weights to the bit against the rule with its sum taken in choice order; on near-tie
     scores, on a bias that makes every kept score negative (out-of-group experts never chosen), on exact ties
     between experts and between group scores (the lower id wins)
  2  from fp32 logits (sigmoid in the kernel) against the op's reference (`RouteTopK.reference`, fp32 logits, the
     grouped rule): ids equal on every row; weights within WTOL
  3  M rows are M one-row calls, to the bit; the op binds it as its select; wrong shapes and dtypes refused

Run: python tests/test_k_route_groups.py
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

from engine.methods.ops.route_topk import RouteTopK  # noqa: E402
from tools import k_route_groups as KR  # noqa: E402

#: the router's shape (512 experts in 8 groups, 4 kept, a group scored by its 2 best, 8 chosen, times 2.5)
E, GROUPS, K, SCALE, EPS = 512, (8, 4, 2), 8, 2.5, 1e-20
#: from logits: the weights against the reference, written before the run (the scores' sigmoid and the sum's order)
WTOL = 1e-6


def _need():
    try:
        import triton  # noqa: F401
    except ImportError:
        raise unittest.SkipTest("no Triton (the select runs in its interpreter here)")
    if not KR.HAVE_TRITON:
        raise unittest.SkipTest("k_route_groups found no Triton")
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def _op(bias):
    return RouteTopK(None, k=K, rule="sigmoid", bias=bias, renorm=True, scale=SCALE, eps=EPS,
                     score_dtype=torch.float32, groups=GROUPS, logits_dtype=torch.float32)


def _rule(s, bias):
    """The grouped rule on given scores: the op's group mask and stable sort; the weights' sum in choice order."""
    rt = _op(bias)
    sc = rt._in_groups(s.float() + bias.float())
    order = torch.sort(sc, dim=-1, descending=True, stable=True).indices[:, :K]
    w = torch.gather(s, 1, order)
    tot = w[:, 0].clone()
    for j in range(1, K):
        tot = tot + w[:, j]
    return order.to(torch.int32), (w / (tot.unsqueeze(1) + EPS)) * SCALE


def _same(a, b, what):
    assert a.dtype == b.dtype and a.shape == b.shape, (what, a.dtype, b.dtype, a.shape, b.shape)
    assert torch.equal(a, b), (what, int((a != b).any(-1).sum()) if a.dim() == 2 else None)


def _scores(M, seed, near=False):
    g = torch.Generator().manual_seed(seed)
    if near:   # near ties: scores on a grid of 4e-5 around 0.5 (gate 0's margins)
        return 0.5 + torch.randint(-6, 7, (M, E), generator=g).float() * 4e-5
    return torch.rand(M, E, generator=g)


# ------------------------------------------------------------------ 1
def test_the_choice_is_the_grouped_rule_on_its_scores():
    dev = _need()
    g = torch.Generator().manual_seed(7)
    cases = []
    bias = (torch.randn(E, generator=g) * 0.02)
    cases.append(("random", _scores(64, 1), bias))
    cases.append(("near ties", _scores(64, 2, near=True), bias * 0.001))
    cases.append(("all kept scores negative", _scores(16, 3), torch.full((E,), -3.0)))
    tie = torch.full((4, E), 0.25)
    tie[:, 70] = tie[:, 71] = 0.9                  # two experts tied in group 1
    tie[:, 200] = tie[:, 201] = 0.9                # group 3 tied with group 1
    tie[1] = 0.5                                   # every expert and group tied
    cases.append(("exact ties", tie, torch.zeros(E)))
    for name, s, b in cases:
        ids, wts = KR.select(s.to(dev), b.to(dev), K, GROUPS, SCALE, True, EPS, sigmoid=False)
        wid, wwt = _rule(s, b)
        _same(ids.cpu(), wid, f"{name}: ids")
        _same(wts.cpu(), wwt, f"{name}: weights")
        if name == "all kept scores negative":
            sc = _op(b)._in_groups(s + b)
            assert bool(torch.isfinite(sc.gather(1, ids.cpu().long())).all()), "an out-of-group expert chosen"
        if name == "exact ties":
            assert ids[0, :2].tolist() == [70, 71] and ids[1].tolist() == list(range(K)), ids[:2].tolist()
    return f"{len(cases)} cases: ids and weights the rule's bits"


# ------------------------------------------------------------------ 2
def test_from_logits_against_the_ops_reference():
    dev = _need()
    g = torch.Generator().manual_seed(11)
    logits = torch.randn(96, E, generator=g) * 2.0
    bias = torch.randn(E, generator=g) * 0.02
    ids, wts = KR.select(logits.to(dev), bias.to(dev), K, GROUPS, SCALE, True, EPS)
    rid, rwt = _op(bias).reference(None, logits)
    _same(ids.cpu(), rid, "ids against the op's reference")
    err = (wts.cpu() - rwt).abs().max().item()
    assert err <= WTOL, err
    return f"96 rows: ids equal, weights within {err:.1e}"


# ------------------------------------------------------------------ 3
def test_rows_are_one_row_calls_and_the_op_binds_it():
    dev = _need()
    g = torch.Generator().manual_seed(5)
    logits, bias = (torch.randn(33, E, generator=g) * 2.0).to(dev), (torch.randn(E, generator=g) * 0.02).to(dev)
    ids, wts = KR.select(logits, bias, K, GROUPS, SCALE, True, EPS)
    for i in range(logits.shape[0]):
        a, b = KR.select(logits[i:i + 1], bias, K, GROUPS, SCALE, True, EPS)
        _same(a, ids[i:i + 1], f"row {i} ids")
        _same(b, wts[i:i + 1], f"row {i} weights")
    rt = _op(bias)
    rt.select = KR.bound(bias, K, GROUPS, SCALE, True, EPS)
    step = rt.bind("block", dev)[0]
    assert "k_route_groups.select" in step.launches, step.launches
    got = step(None, logits)
    _same(got[0], ids, "bound select ids")
    for bad in (dict(logits=logits.half()), dict(groups=(7, 4, 2)), dict(groups=(8, 9, 2)), dict(k=6)):
        kw = dict(logits=logits, bias=bias, k=K, groups=GROUPS)
        kw.update(bad)
        try:
            KR.select(kw["logits"], kw["bias"], kw["k"], kw["groups"])
        except ValueError:
            continue
        raise AssertionError(f"accepted {sorted(bad)}")
    empty = KR.select(logits[:0], bias, K, GROUPS)
    assert empty[0].shape == (0, K)
    return "33 rows = 33 one-row calls; bound as the op's select; 4 refusals"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
