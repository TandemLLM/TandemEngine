"""ENG-500 (R42): `residual.gated_hc`, `attn.mla`, `index.blocks` (the groups rule) and `lookup.rows` on the CPU,
with a stand-in group that records each call: the ops call the family's group in the order its row pass calls it
(engine/models/hy4_flash/engine.py `_run_fused`, `attention_fused`), with the values flowing as there. The group's
own kernels run in R82's whole-pass check.

  1  the gated streams: the start is the row as S streams; the open passes the pending inject to the kernel and
     hands back the input, the post gates and the streams; the close launches nothing and hands the output on as the
     pending inject; the flush puts it back only when there is one; the head is the kernel's head form
  2  a window layer's attention and a sparse layer's (with its indexer) call the group in `attention_fused`'s order,
     write the block's latents and keys to the lane's scratch, and read what the group gathers
  3  a sparse layer needs an indexer and a window layer has none; the pooled indexer runs on a device only
  4  `lookup.rows` adds what its apply makes of the rows its read gives, a lane at a time

Run: python tests/test_ops_gated_mla.py
"""

from __future__ import annotations

import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from engine.methods.formats.base import Format, Product  # noqa: E402
from engine.methods.ops.attn_mla import AttnMLA  # noqa: E402
from engine.methods.ops.base import Props  # noqa: E402
from engine.methods.ops.index_blocks import IndexBlocks  # noqa: E402
from engine.methods.ops.linear import Linear  # noqa: E402
from engine.methods.ops.lookup_rows import LookupRows  # noqa: E402
from engine.methods.ops.residual_gated_hc import ResidualGatedHC  # noqa: E402
from families.lanes import Ctx, Part  # noqa: E402

LOG: list = []


class _Rec(Format):
    """A product that records its weight's label and multiplies by it."""
    name = "rec"

    def handles(self, w):
        return isinstance(w, tuple)

    def bind(self, w, regime, device=None, rows=None):
        label, t = w

        def run(x2, out=None, f32=False):
            LOG.append(f"lin:{label}")
            return x2 @ t.T
        return Product(run, Props(), launches=("rec",), scalars={"label": label})


def _lin(label, n, k, seed):
    g = torch.Generator().manual_seed(seed)
    return Linear((label, torch.randn(n, k, generator=g) * 0.1), [_Rec()], label=label)


def _group():
    def rec(name, fn):
        def run(*a, **k):
            LOG.append(name)
            return fn(*a, **k)
        return run

    def norm(x, w, eps, out=None):
        y = x * 1.0
        if out is not None:
            out.copy_(y)
            return out
        return y
    return types.SimpleNamespace(
        hc=rec("hc", lambda h, pend, fn, base, scale, w, eps, he, mag, head=False:
               (h.sum(1), None if head else torch.ones(h.shape[0], h.shape[1]), h + (0 if pend is None else 1))),
        inject=rec("inject", lambda h, y, post: h + 2),
        norm=rec("norm", norm),
        rot=rec("rot", lambda x, cos, sin, d0: None),
        gemv=rec("gemv", lambda x, w, bf16=False: x @ w.T),
        gather=rec("gather", lambda by_slot, scratch, q, Lt, anc: scratch[:q.shape[0]].unsqueeze(1).expand(-1, q.shape[1], -1)),
        group_keys=rec("group_keys", lambda tks, li: tks[:, 0]),
        select=rec("select", lambda li, st, iq, hw, cos, sin, c: torch.zeros(iq.shape[0], 8, dtype=torch.long)),
        attend=rec("attend", lambda q, K, valid, li: q[..., :V]),
        picks=rec("picks", lambda li, part, pq, valid: None),
        ar=lambda n: torch.arange(n))


def test_the_gated_streams_seam():
    G = _group()
    res = ResidualGatedHC(G, 1e-6, 1e-6, 1.0, 4)
    e = torch.randn(3, 8)
    h = res.start("block")(None, e)
    assert h.shape == (3, 4, 8) and h.is_contiguous() and all(torch.equal(h[:, k], e) for k in range(4))
    w = (torch.zeros(8, 32), torch.zeros(8), torch.zeros(2))
    LOG.clear()
    x, post, h2 = res.open("block", weights=w, norm=torch.ones(8))(None, h, None)
    assert torch.equal(h2, h) and LOG == ["hc"]
    pend = res.close("block")(None, x, post)
    assert pend[0] is x and pend[1] is post and LOG == ["hc"], "a close launches nothing"
    _, _, h3 = res.open("block", weights=w, norm=torch.ones(8))(None, h, pend)
    assert torch.equal(h3, h + 1), "the pending inject goes into the next open"
    assert res.flush("block")(None, h, None) is h and LOG == ["hc", "hc"]
    assert torch.equal(res.flush("block")(None, h, pend), h + 2) and LOG[-1] == "inject"
    head = res.head("block", weights=w, norm=torch.ones(8))(None, h, pend)
    assert torch.equal(head, h.sum(1)) and LOG[-1] == "hc"
    for bad, why in ((lambda: res.close("row", absorb=object()), "nothing to absorb"), (lambda: res.bind("row"), "at a site")):
        try:
            bad()
        except (ValueError, TypeError) as err:
            assert why in str(err), (why, str(err))
        else:
            raise AssertionError(why)


H, R, ROPE, HEADS, QK, NOPE, V, D = 16, 6, 4, 2, 8, 4, 4, 6


def _mla(kind, li=1):
    G = _group()
    index = None
    if kind == "sparse":
        index = IndexBlocks(li, "groups", G, eps=1e-6, token_key=torch.randn(D, H), token_norm=torch.ones(D),
                            head_weight=torch.randn(2, H), query=_lin("query", 2 * D, R, 7), key_dim=D, rope=2,
                            topk=8, group_topk=2)
    return AttnMLA(li, kind, _lin("gate", HEADS * V, H, 1), _lin("q_a", R, H, 2), torch.ones(R), _lin("q_b", HEADS * QK, R, 3),
                   _lin("kv_a", R + ROPE, H, 4), torch.ones(R), _lin("o_proj", H, HEADS * V, 5), torch.ones(H), HEADS, QK,
                   NOPE, ROPE, V, R, 1e-6, G, index=index, window=4), G


def _part(kind, M, li=1):
    st = {f"blat.{li}": torch.zeros(8, R + ROPE), f"bik.{li}": torch.zeros(8, D), f"bgk.{li}": torch.zeros(8, D),
          f"ik.{li}": torch.zeros(32, D), f"lat.{li}": torch.zeros(32, R + ROPE), f"win.{li}": torch.zeros(4, R + ROPE)}
    cos, sin = torch.ones(M, 2), torch.zeros(M, 2)
    d = {"rope": {"sparse": (cos, sin), "window": (cos, sin)}, "grope": (cos[:, :1], sin[:, :1]), "Lt": torch.tensor(10),
         "anc": torch.zeros(M, 32, dtype=torch.long), "gq": torch.zeros(M, 2, dtype=torch.long),
         "qg": torch.tensor([0] + [5] * (M - 1)), "p": torch.arange(10, 10 + M), "select": True,
         "wsrc": torch.zeros(M, 4, dtype=torch.long), "wval": torch.ones(M, 4, dtype=torch.bool)}
    return Part(st, d, {}, M, slice(0, M))


def test_attention_calls_the_group_in_the_row_passs_order():
    M = 3
    for kind, want in (
        ("window", ["lin:gate", "lin:q_a", "norm", "lin:q_b", "lin:kv_a", "rot", "norm", "rot", "attend", "lin:o_proj",
                    "norm"]),
        ("sparse", ["lin:gate", "lin:q_a", "norm", "lin:q_b", "lin:kv_a", "rot", "norm", "rot",
                    "gemv", "norm", "gather", "group_keys", "rot", "lin:query", "gemv", "select", "picks", "gather",
                    "attend", "lin:o_proj", "norm"])):
        op, _ = _mla(kind)
        p = _part(kind, M)
        LOG.clear()
        y = op.bind("block")[0](Ctx("block", [p]), torch.randn(M, H))
        assert LOG == want, (kind, LOG)
        assert y.shape == (M, H)
        assert p.state["blat.1"][:M].abs().sum() > 0, "the block's latents are in the lane's scratch"
        if kind == "sparse":
            assert p.state["bik.1"][:M].abs().sum() > 0 and p.state["bgk.1"][:M].abs().sum() > 0
    return "window and sparse layers: attention_fused's order"


def test_the_layer_kinds_and_indexers():
    G = _group()
    for kind, index, why in (("sparse", None, "indexer"), ("window", IndexBlocks(1, "groups", G), "indexer"),
                             ("dense", None, "kind")):
        try:
            AttnMLA(1, kind, *([None] * 8), 1, 1, 1, 1, 1, 1, 1e-6, G, index=index)
        except ValueError as err:
            assert why in str(err), (why, str(err))
        else:
            raise AssertionError(kind)
    pooled = IndexBlocks(1, "pooled", G)
    for f in (pooled.keys, pooled.select):
        try:
            f("block", "cpu")
        except ValueError as err:
            assert "on a device" in str(err)
        else:
            raise AssertionError("the pooled indexer bound on a host")
    d = _mla("sparse")[0].state(32)
    assert [v.name for v in d.views] == ["lat.1", "ik.1"] and [s[0] for s in d.scratch] == ["blat.1", "bik.1", "bgk.1"]
    assert [s.name for s in _mla("window")[0].state(32).sections] == ["win.1"]


def test_lookup_rows_adds_its_apply():
    rows = {0: torch.full((2, 3), 2.0), 1: torch.full((1, 3), 5.0)}
    op = LookupRows(4, read=lambda ctx, p: rows[p.M % 2], apply=lambda ctx, p, h, r: h * 0 + r.sum(1, keepdim=True),
                    contiguous=True)
    st = op.bind("block")[0]
    h = torch.zeros(3, 3)
    one = st(Ctx("block", [Part({}, {}, {}, 2, slice(0, 2))]), h[:2])
    assert torch.equal(one, torch.full((2, 3), 6.0))
    two = st(Ctx("block", [Part({}, {}, {}, 2, slice(0, 2)), Part({}, {}, {}, 1, slice(2, 3))]), h)
    assert torch.equal(two, torch.tensor([[6.0] * 3, [6.0] * 3, [15.0] * 3])) and two.is_contiguous()


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
