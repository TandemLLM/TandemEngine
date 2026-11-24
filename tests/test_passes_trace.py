"""ENG-494 (R2): the launch recorder (engine/methods/passes/trace.py) on a toy plan, on the CPU.

  1  the record: every operation with its shapes, strides, dtypes and scalars; an argument's producer is the
     event that wrote it, else its given name, else the order of first sight; two runs record the same
  2  a changed scalar, a changed shape and one more operation are each a difference
  3  D49: outside a step only views, allocations, host reads and copies into or out of a control buffer pass;
     an operation, a launch or a call outside a step is listed
  4  launches: a wrapped function is one event (nothing inside it is recorded) and writes what it returns and
     the fresh buffers it was handed; a native module's functions and their stand-ins are recorded by name
  5  flags and backend contexts are events where they change; everything wrapped is undone when the record closes
  6  the CPU form's profile: `shim` answers as the box's GPU and gives the CPU's back after
  7  Triton launches (the interpreter here) are events with their kernel, grid and constexprs

Run: python tests/test_passes_trace.py
"""

from __future__ import annotations

import os
import sys
import unittest
import types

os.environ.setdefault("TRITON_INTERPRET", "1")         # before triton is imported: test 7 runs on the CPU

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from engine.methods.passes import trace as T  # noqa: E402


class _Kern:
    """A toy kernel group: a 'launch' that writes into its out argument, as a kernel wrapper does."""

    @staticmethod
    def scale(x, s, out):
        out.copy_(x * s)
        return out


def _toy(rec, W, tok, eps=1e-6, wrong_shape=False, extra=False):
    rec.control(tok)
    with rec.step("embed"):
        h = W["emb"].index_select(0, tok)
    with rec.step("norm.rms/row"):
        n = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps) * W["norm"]
    with rec.step("linear/row"):
        y = F.linear(n if not wrong_shape else n[:2], W["proj"])
    buf = torch.empty_like(y)
    with rec.step("toy.scale"):
        _Kern.scale(y, 0.5, buf)
    with rec.step("residual.add/row"):
        out = h[: buf.shape[0]] + buf
        if extra:
            out = out + 0
    return out


def _weights():
    g = torch.Generator().manual_seed(0)
    return {"emb": torch.randn(8, 4, generator=g), "norm": torch.randn(4, generator=g),
            "proj": torch.randn(4, 4, generator=g)}


def _run(**kw):
    W, tok = _weights(), torch.tensor([3, 1, 2])
    with T.Recorder() as rec:
        rec.names(W, "W:")
        rec.wrap(_Kern, "scale", writes=(2,), label="toy.scale")
        _toy(rec, W, tok, **kw)
    return rec


def test_a_record_is_its_operations_in_order_with_producers():
    rec = _run()
    ev = rec.events
    ops = [(e["kind"], e["name"]) for e in ev if e["kind"] != "flag"]
    assert ("aten", "aten.index_select.default") in ops and ("call", "toy.scale") in ops
    sel = next(e for e in ev if e["name"] == "aten.index_select.default")
    assert sel["a"][0] == {"t": [8, 4], "s": [4, 1], "dtype": "float32", "src": "W:emb"}
    assert sel["a"][2]["src"] == "in0" and sel["step"] == "embed"
    lin = next(e for e in ev if e["name"] == "aten.linear.default" or e["name"] == "aten.mm.default"
               or e["name"] == "aten.addmm.default" or e["name"] == "aten.t.default")
    assert lin["step"] == "linear/row"
    call = next(e for e in ev if e["kind"] == "call")
    later = next(e for e in ev if e["i"] > call["i"] and e["name"] == "aten.add.Tensor")
    assert later["a"][1]["src"] == f"e{call['i']}", (later, call["i"])
    again = _run()
    assert T.compare(rec.events, again.events) == [] and rec.digest() == again.digest()
    return f"{len(ev)} events, the same twice"


def test_a_changed_scalar_shape_or_operation_is_a_difference():
    base = _run().events
    for kw in ({"eps": 1e-5}, {"wrong_shape": True}, {"extra": True}):
        diff = T.compare(base, _run(**kw).events)
        assert diff, kw
    return "eps, a shape and one more add are each seen"


def test_outside_a_step_only_what_computes_nothing():
    W = _weights()
    with T.Recorder() as rec:
        hb = torch.zeros(4, dtype=torch.int64)
        db = torch.empty(4, dtype=torch.int64)
        rec.control(hb, db)
        db.copy_(hb)                                   # staging: allowed
        x = torch.empty(3, 4)                          # an allocation: allowed
        v = W["emb"][:3]                               # a view: allowed
        with rec.step("op"):
            y = v * 2
            i = y.argmax()
        int(i)                                         # a host read of what a step computed: allowed
        assert rec.outside() == [], rec.outside()
        z = y + x                                      # arithmetic outside any step
    bad = rec.outside()
    assert [e["name"] for e in bad] == ["aten.add.Tensor"], bad
    assert any(e["cls"] == "stage" for e in rec.events) and any(e["cls"] == "alloc" for e in rec.events)
    del z


def test_a_wrapped_launch_is_one_event_and_is_undone():
    W = _weights()
    orig = _Kern.__dict__["scale"]
    with T.Recorder() as rec:
        rec.wrap(_Kern, "scale", label="toy.scale")
        x = W["emb"][:2].clone()
        out = torch.empty(2, 4)
        _Kern.scale(x, 3.0, out)
        y = out + 1
    assert _Kern.__dict__["scale"] is orig and isinstance(orig, staticmethod), "the wrap outlived its record"
    names = [e["name"] for e in rec.events]
    i = names.index("toy.scale")
    assert "aten.mul.Tensor" not in names and "aten.copy_.default" not in names, names
    ev = rec.events[i]
    assert ev["a"][1] == "3.0" and ev["a"][2]["src"].startswith("e")
    add = next(e for e in rec.events if e["name"] == "aten.add.Tensor")
    assert add["a"][0]["src"] == f"e{i}", "the fresh out buffer is the launch's"
    del y


def test_native_stand_ins_are_recorded_by_name():
    owner = types.SimpleNamespace(_module=lambda: (_ for _ in ()).throw(RuntimeError("no CUDA build")))

    def fn_twice(x, out):
        out.copy_(x * 2)

    with T.Recorder() as rec:
        rec.standin_module(owner, "_module", {"fn_twice": fn_twice})
        x, out = torch.ones(3), torch.empty(3)
        owner._module().fn_twice(x, out)
    assert torch.equal(out, torch.full((3,), 2.0))
    assert [e["name"] for e in rec.events if e["kind"] == "native"] == ["native.fn_twice"]
    try:
        owner._module()
    except RuntimeError:
        pass
    else:
        raise AssertionError("the stand-in module outlived its record")
    real = types.SimpleNamespace(fn_a=lambda x: x + 1, fn_b=lambda x: x * 2, other=lambda x: x)
    with T.Recorder() as rec:
        assert rec.wrap_module(real) == 2
        real.fn_b(real.fn_a(torch.ones(2)))
        real.other(1)
    assert [e["name"] for e in rec.events if e["kind"] == "native"] == ["native.fn_a", "native.fn_b"]


def test_flags_and_contexts():
    box = {"split": {}, "cache": None}
    ctxmod = types.SimpleNamespace()

    import contextlib

    @contextlib.contextmanager
    def backend(name):
        yield name
    ctxmod.backend = backend
    with T.Recorder() as rec:
        rec.flag("split", lambda: box["split"])
        rec.flag("cache", lambda: "on" if box["cache"] is not None else "off")
        rec.context(ctxmod, "backend", label="backend")
        with rec.step("a"):
            torch.ones(2) + 1
        box["split"] = {(64, 128, 4): (2, 4)}
        box["cache"] = {}
        with ctxmod.backend("flash"):
            with rec.step("b"):
                torch.ones(2) + 1
    flags = [(e["name"], e["value"]) for e in rec.events if e["kind"] == "flag"]
    assert flags[:2] == [("split", T._flag_value({})), ("cache", "off")], flags
    assert ("cache", "on") in flags and len([f for f in flags if f[0] == "split"]) == 2, flags
    ctx = [(e["name"], e.get("enter")) for e in rec.events if e["kind"] == "ctx"]
    assert ctx == [("backend", True), ("backend", False)], ctx
    assert ctxmod.backend is backend


def test_the_cpu_forms_profile():
    import tools.gpu as G
    before = G.profile(None)
    with T.shim() as prof:
        assert G.profile(None) is prof and G.profile("cpu") is prof
        assert prof.id == "gb10" and prof.inline("fn_kernels")
    assert G.profile(None) is before and not before.inline("fn_kernels")


def test_triton_launches_are_events():
    try:
        import triton
        import triton.language as tl
    except ImportError:
        raise unittest.SkipTest("no Triton here")

    @triton.jit
    def _twice(x_ptr, y_ptr, N: tl.constexpr):
        i = tl.arange(0, N)
        tl.store(y_ptr + i, tl.load(x_ptr + i) * 2)

    x, y = torch.arange(8, dtype=torch.float32), torch.empty(8)
    with T.Recorder() as rec:
        assert rec.wrap_triton()
        _twice[(1,)](x, y, N=8)
    assert torch.equal(y, x * 2)
    jit = [e for e in rec.events if e["kind"] == "jit"]
    assert len(jit) == 1 and jit[0]["name"].endswith("._twice") and jit[0]["grid"] == [1], jit
    assert jit[0]["k"] == {"N": 8}, jit[0]
    return "one launch, its grid and constexpr"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
