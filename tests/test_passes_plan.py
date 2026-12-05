"""ENG-504 (R28b): the plan (engine/methods/passes/plan.py) on the CPU, on tests/families/toy.py's model.

  1  a compiled plan's steps are the forward in order: the embedding, the residual's begin, each site's open, op and
     close, the end, the head's outputs, the pick's
  2  the digest is the same for the same model and for one built again (no address in it), and moves with the regime
     and with a bound scalar
  3  D9: a step whose kernels are block-invariant and R runs once over every lane's rows; a product that is not (a
     library GEMM past its row kernel's limit) makes its op (or the head) run a lane at a time in the same pass; the
     plan is joint while some op that reads weights still runs once
  4  the model's ops, their declared state in order, and their scratch rows

Run: python tests/test_passes_plan.py
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from engine.methods.formats.bf16 import Plain  # noqa: E402
from engine.methods.passes import plan as P  # noqa: E402
from families import toy  # noqa: E402


def test_the_plan_is_the_forward_in_order():
    m = toy.model(layers=2)
    pl = P.compile(m, "block")
    names = [s.name for s in pl.steps()]
    want = ["embed/block", "residual.add.open/block"]
    for op in ("mix.gdn/block", "mlp.dense/block") * 2:
        want += ["residual.add.site/block", op, "residual.add.close/block"]
    want += ["residual.add.end/block", "head.outputs/block", "pick.outputs/block"]
    assert names == want, names
    assert pl.joint and pl.rows == 32
    return f"{len(names)} steps"


def test_the_digest():
    m = toy.model(layers=1)
    a, b = P.compile(m, "block").digest(), P.compile(m, "block").digest()
    assert a == b and len(a) == 64
    assert P.compile(toy.model(layers=1), "block").digest() == a, "a model built again has the same digest"
    assert P.compile(m, "row").digest() != a, "the regime is in the digest"
    m.residual.eps = 1e-3
    assert P.compile(m, "block").digest() != a, "a bound scalar is in the digest"
    d = P.compile(m, "block").describe()
    assert d["regime"] == "block" and d["steps"][2]["op"] == "residual.add" and "props" in d["steps"][3]


def test_lane_modes():
    m = toy.model(layers=1, block_rows=16)
    small = (Plain(rows=toy.rowwise, rows_max=8),)
    mlp, mix = m.sites[1].op, m.sites[0].op
    for lin in (mlp.gate_up, mlp.down):
        lin.formats = small
    pl = P.compile(m, "block")
    ops = [b.op for b in pl.sites]
    assert ops[0].name == "mix.gdn/block" and ops[1].name == "lanes/mlp.dense/block", [o.name for o in ops]
    assert P.lane_mode(ops[1].subs[0]) == "each" and P.lane_mode(ops[0]) == "once"
    assert pl.joint, "the mixer's projections and the head still run once over every lane's rows"
    assert pl.head.name == "head.outputs/block" and pl.embed.name == "embed/block"
    m.head.formats = small
    for lin in (mix.qkvz, mix.outp):
        lin.formats = small
    pl = P.compile(m, "block")
    assert [b.op.name for b in pl.sites] == ["lanes/mix.gdn/block", "lanes/mlp.dense/block"]
    assert pl.head.name == "lanes/head.outputs/block" and not pl.joint, "nothing that reads weights runs once"
    pl = P.compile(m, "block", rows=8)
    assert pl.joint and not any(s.name.startswith("lanes/") for s in pl.steps()), "within the row kernels' limit"


def test_ops_state_and_scratch():
    m = toy.model(layers=2)
    kinds = [type(op).__name__ for op in m.ops()]
    assert kinds == ["Embed", "MixGDN", "DenseMLP", "MixGDN", "DenseMLP", "Head"], kinds
    names = [n for d in m.state_decls(64) for n in d.names()]
    assert names == ["gdn.S.0", "gdn.conv.0", "gdn.S.1", "gdn.conv.1"], names
    gdn = m.ops()[1]
    # one tile buffer for both layers (intra-call scratch, one shape), each layer's block records its own
    assert [s[0] for s in m.scratch(64)] == [f"gdn.tiles.{gdn.Hv}.{gdn.Dk}.{gdn.Dv}"] + [
        f"gdn.rec.{k}.{li}" for li in (0, 1) for k in ("y", "g", "beta", "x")], [s[0] for s in m.scratch(64)]
    assert m.rows_for("row") == 1 and m.rows_for("chunk") == 4096 * 8, "a pass of 8 chunks at most"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
