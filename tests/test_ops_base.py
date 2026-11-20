"""ENG-496 (R20): the op interface (engine/methods/ops/base.py) and the registry, on the CPU.

  1  D4's properties: R or G only, X only with R; a step of several kernels has the weakest
  2  the state declaration: a view names its token axis once and is sized at the capacity; sections and views keep
     the order the ops list them in
  3  a step runs inside the recorder's step region when its call is traced, and describes itself for the digest
  4  the registry: an op found by name once imported, a second class under a taken name refused, an unknown name
     says which are known; the residual's default bind is its open and its close

Run: python tests/test_ops_base.py
"""

from __future__ import annotations

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from engine.methods.ops import base as B  # noqa: E402
from engine.methods.ops import registry as REG  # noqa: E402


def _raises(kind, fn, *needles):
    try:
        fn()
    except kind as e:
        for n in needles:
            assert n in str(e), (n, str(e))
        return
    raise AssertionError(f"no {kind.__name__}")


def test_properties():
    _raises(ValueError, lambda: B.Props(True, "X"), "R or G")
    _raises(ValueError, lambda: B.Props(True, "G", True), "stronger than R")
    a, b = B.Props(True, "R", True), B.Props(False, "G", False)
    assert a.weakest(b) == b and a.weakest(a) == a
    assert B.Props(True, "R", True).weakest(B.Props(True, "R", False)) == B.Props(True, "R", False)
    assert a.as_dict() == {"block_invariant": True, "cut": "R", "chunk_equals_row": True}


def test_the_state_declaration():
    v = B.View("k.3", (2, B.ROWS, 64), torch.bfloat16)
    assert v.axis == 1 and v.sized(128) == (2, 128, 64)
    _raises(ValueError, lambda: B.View("bad", (2, 4), torch.float32).axis, "names the token axis")
    s = B.Section("conv.0", (2, 256), torch.bfloat16)
    d = B.StateDecl(sections=(s,), views=(v,)) + B.StateDecl(views=(B.View("v.3", (2, B.ROWS, 64), torch.bfloat16),))
    assert d.names() == ["conv.0", "k.3", "v.3"]
    assert B.EMPTY.names() == [] and B.check_regime("chunk") == "chunk"
    _raises(ValueError, lambda: B.check_regime("prefill"), "one of")


def test_a_step_runs_in_its_region_and_describes_itself():
    from engine.methods.passes import trace as T
    st = B.Step("toy", "toy/row", lambda ctx, x: x * 2, B.Props(True, "R", False), launches=("mul",),
                scalars={"eps": 1e-6, "k": 2})
    x = torch.ones(3)
    assert torch.equal(st(None, x), x * 2)
    with T.Recorder() as rec:
        y = st(types.SimpleNamespace(trace=rec), x)
    assert torch.equal(y, x * 2)
    mul = [e for e in rec.events if e["name"] == "aten.mul.Tensor"]
    assert len(mul) == 1 and mul[0]["step"] == "toy/row" and rec.outside() == []
    d = st.describe()
    assert d == {"op": "toy", "name": "toy/row", "launches": ["mul"], "scalars": {"eps": "1e-06", "k": 2},
                 "props": {"block_invariant": True, "cut": "R", "chunk_equals_row": False}, "stateful": False,
                 "lanes": "once"}, d


def test_the_registry():
    from engine.methods.ops import embed, head, linear, pick  # noqa: F401  (each registers itself)
    assert {"embed", "head", "linear", "pick"} <= set(REG.names())
    assert REG.get("linear") is linear.Linear

    @REG.register
    class Toy(B.Op):
        name = "toy.registry"

    assert REG.get("toy.registry") is Toy

    class Other(B.Op):
        name = "toy.registry"
    _raises(ValueError, lambda: REG.register(Other), "already")
    _raises(KeyError, lambda: REG.get("nope"), "known")
    _raises(TypeError, lambda: REG.register(int), "Op subclass")

    class Res(B.Residual):
        name = "toy.res"

        def open(self, regime, device):
            return "open"

        def close(self, regime, device, absorb=None):
            return "close"
    assert Res().bind("row", None) == ["open", "close"]
    assert B.Op().state(8) is B.EMPTY and B.Op().columns() == () and B.Op().read_floor() == 0


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
