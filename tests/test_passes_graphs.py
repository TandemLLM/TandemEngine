"""ENG-504 (R29c): the pass's graph cache (engine/methods/passes/graphs.py) on the CPU, with tests/fn_host.py's
stand-in for the CUDA calls of a capture and a replay (a captured pass is run again by its replay).

  1  a pass is captured once a key (two warm-ups on a side stream, then the capture under the capture lock) and
     replayed after; another key captures its own; a drop resets them all
  2  what the warm-ups write is put back: a state's sections whole, its views' rows from its length on, so a captured
     pass writes the state once (a decode step's window advances one row, not three)
  3  the runtime's decode steps and blocks from the cache equal the eager ones, logits and state, over several steps;
     a commit of the delta-rule model is never captured (its walk reads the path on the host) and equals the eager one
  4  ENG-591 (WP5): a lane's tiles are held up front for every DFS tree of its widest block, so a chain and a tree
     share them and no graph is ever orphaned by a regrowth; a walk past them (none a DFS tree makes) grows the
     lane's slab, and its next captured pass drops the cache whole and captures again under a key with the new
     count (a graph holds the tensors it was captured with); its rows equal the eager pass's. The stand-in replays
     by running the pass again, so only the key is proven here, not a device replay

Run: python tests/test_passes_graphs.py
"""

from __future__ import annotations

import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from engine.methods.ops.base import ROWS, Section, StateDecl, View  # noqa: E402
from engine.methods.passes import graphs as G  # noqa: E402
from engine.methods.passes.state import GenericState  # noqa: E402
from families import toy  # noqa: E402


def _cuda(mp):
    import fn_host
    from engine import capture_lock
    cuda = fn_host.Cuda()
    for k, v in cuda.calls.items():
        mp.setattr(torch.cuda, k, v, raising=False)
    mp.setattr(capture_lock, "_new_stream", lambda: fn_host._Stream("leased"))
    return cuda


def test_captured_once_a_key_and_replayed(monkeypatch):
    cuda = _cuda(monkeypatch)
    holder = types.SimpleNamespace(rec={})
    x, out = torch.ones(3), torch.zeros(3)

    def work():
        out.copy_(x * 2)

    def fn():
        work()
        cuda.note(holder, work, False)
    gc = G.GraphCache()
    gc.run(("a",), fn)
    assert gc.captures == 1 and cuda.captures == 1 and cuda.replays == 1 and torch.equal(out, x * 2)
    x.fill_(5.0)
    gc.run(("a",), fn)
    assert gc.captures == 1 and cuda.replays == 2 and torch.equal(out, torch.full((3,), 10.0))
    gc.run(("b",), fn)
    assert gc.captures == 2 and len(gc.graphs) == 2
    assert gc.drop() == 2 and gc.graphs == {}


def test_the_warm_ups_writes_are_put_back(monkeypatch):
    cuda = _cuda(monkeypatch)
    st = GenericState([StateDecl(sections=(Section("s", (2,), torch.float32),),
                                 views=(View("v", (ROWS, 2), torch.float32),))], cap=200)
    st.length = 10
    holder = types.SimpleNamespace(rec={})

    def work():
        st["s"].add_(1.0)
        st["v"][st.length].add_(1.0)

    def fn():
        work()
        cuda.note(holder, work, False)
    G.GraphCache().run(("k",), fn, [st])
    assert torch.equal(st["s"], torch.ones(2)) and torch.equal(st["v"][10], torch.ones(2)), "written once"
    kept = G.saved([st])
    assert [(ax, lo, n) for _, ax, lo, n, _ in kept] == [(0, 0, 2), (0, 10, G.CAPTURE_ROWS)]


def test_the_runtimes_graphs_are_its_eager_passes(monkeypatch):
    from engine.methods.passes import plan as P
    from engine.methods.passes.runtime import Runtime
    cuda = _cuda(monkeypatch)
    holder = types.SimpleNamespace(rec={})
    run = P.Plan.run

    def taped(self, ctx):
        run(self, ctx)
        cuda.note(holder, lambda: run(self, ctx), False)
    monkeypatch.setattr(P.Plan, "run", taped)
    rt = Runtime(toy.model(), "cpu", 64)
    a, b = rt.new_state(64), rt.new_state(64)
    gc = G.GraphCache()
    for t in [5, 9, 31, 17, 22, 3, 40]:
        la = rt.decode(t, a, graphs=gc)["logits"][0].clone()
        lb = rt.decode(t, b)["logits"][0].clone()
        assert torch.equal(la, lb), t
        a.length += 1
        b.length += 1
    for blk in (([7, 11, 23], [-1, 0, 1]), ([7, 11, 23], [-1, 0, 0])):
        assert torch.equal(rt.verify(*blk, a, graphs=gc)["logits"][:3].clone(), rt.verify(*blk, b)["logits"][:3])
    assert all(torch.equal(x, y) for x, y in zip(a.sections().values(), b.sections().values()))
    assert gc.captures == 2, gc.captures            # the decode step once, the block of 3 once (one context class)
    assert not rt.commit_graph
    rt.verify([7, 11, 23], [-1, 0, 1], a, graphs=gc)
    rt.commit(a, [0, 1], graphs=gc)
    rt.verify([7, 11, 23], [-1, 0, 1], b)
    rt.commit(b, [0, 1])
    assert gc.captures == 2 and a.length == b.length
    assert all(torch.equal(x, y) for x, y in zip(a.sections().values(), b.sections().values()))
    return f"7 decode steps and 2 blocks from {gc.captures} graphs, equal to the eager passes"


def test_grown_tiles_drop_the_cache_whole(monkeypatch):
    from engine.methods.passes import plan as P
    from engine.methods.passes.runtime import Runtime
    cuda = _cuda(monkeypatch)
    holder = types.SimpleNamespace(rec={})
    run = P.Plan.run

    def taped(self, ctx):
        run(self, ctx)
        cuda.note(holder, lambda: run(self, ctx), False)
    monkeypatch.setattr(P.Plan, "run", taped)
    rt = Runtime(toy.model(), "cpu", 64)
    a, b = rt.new_state(64), rt.new_state(64)
    for t in [5, 9, 31, 17]:
        rt.decode(t, a)
        rt.decode(t, b)
        a.length += 1
        b.length += 1
    gc = G.GraphCache()
    # every DFS tree of 5 rows fits the lane's tiles held from the start: a chain and a tree on one graph each, the
    # tiles never regrown, so the graphs stay
    blocks = (([7, 11, 23, 44, 8], [-1, 0, 1, 2, 3]), ([7, 11, 23, 44, 8], [-1, 0, 0, 2, 2]),
              ([7, 11, 23, 44, 8], [-1, 0, 1, 2, 3]))
    for toks, par in blocks:
        got = rt.verify(toks, par, a, graphs=gc)["logits"][:5].clone()
        assert rt._rb[5]["slots"] == rt.slots0, (par, rt._rb[5]["slots"])
        assert torch.equal(got, rt.verify(toks, par, b)["logits"][:5]), par
    assert gc.captures == 1 and len(gc.graphs) == 1, list(gc.graphs)
    # a walk past the held tiles (none of a DFS tree this wide): the lane grows, and its next captured pass drops
    # the cache whole before capturing on the new tensors (one graph of a set is never reset alone)
    rt.row_buffers(5, None, rt.slots0 + 4)
    toks, par = blocks[0]
    got = rt.verify(toks, par, a, graphs=gc)["logits"][:5].clone()
    assert torch.equal(got, rt.verify(toks, par, b)["logits"][:5])
    assert gc.captures == 2 and len(gc.graphs) == 1 and not rt._regrown, (gc.captures, list(gc.graphs))
    assert {k[-1] for k in gc.graphs} == {(rt.slots0 + 4,)}
    return "a chain and a tree on one graph (tiles held up front); a grown lane drops the cache whole"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
