"""The pass's graph cache shares its graph set's one memory pool, is bounded, and never leaves a commit reading a
tensor a captured pass made (engine/methods/passes/graphs.py, engine/methods/ops/mix_gdn.py,
engine/methods/ops/index_blocks.py, engine/models/qwen4_moe/describe.py), on the CPU with tests/fn_host.py's
stand-in for the CUDA calls of a capture and a replay.

  1  a capture with a graph set passes both its leased stream and its one pool (`GraphSet.pool()`) to
     `torch.cuda.graph`; every capture of the set shares that pool, a new one after a drop
  2  a cache at its bound (`max_graphs`) drops every graph at once (the set's `drop`, the reset counted) before it
     captures a new key: no graph is ever reset alone (SPD-223), a replayed key never drops anything; `on_drop`
     callbacks run at every drop
  3  the joint graphs' multi-lane table pools: 129 slots, and the joint cache's drop resets every pool's capture
     slots (`reset_multi_pools`), wired into the family's joint cache at 64 graphs
  4  `mix.gdn` with its commit not captured (`capture_commit` off) keeps a block's records as copies in the row
     buffers' scratch, never the pass's own tensors: the records the commit reads are the fixed scratch tensors
     after a captured pass and its replays, and each commit after a replay equals the eager commit
  5  the block indexer's scores are a call's own tensor: no per-class buffer is kept on the row buffers

Run: python tests/test_methods_graph_pool.py
"""

from __future__ import annotations

import inspect
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from engine.methods.passes import graphs as G  # noqa: E402
from engine.models.graph_set import GraphSet  # noqa: E402
from families import toy  # noqa: E402


def _cuda(mp):
    """fn_host's capture stand-in, its `graph` spied (every capture's keywords) and a pool handle a call."""
    import fn_host
    from engine import capture_lock
    cuda = fn_host.Cuda()
    for k, v in cuda.calls.items():
        mp.setattr(torch.cuda, k, v, raising=False)
    mp.setattr(capture_lock, "_new_stream", lambda: fn_host._Stream("leased"))
    cuda.kws, cuda.pools = [], []
    inner = cuda.calls["graph"]

    def graph(g, **kw):
        cuda.kws.append(dict(kw))
        return inner(g, **kw)
    mp.setattr(torch.cuda, "graph", graph, raising=False)

    def handle():
        cuda.pools.append(object())
        return cuda.pools[-1]
    mp.setattr(torch.cuda, "graph_pool_handle", handle, raising=False)
    mp.setattr(torch.cuda, "is_available", lambda: False, raising=False)
    return cuda


def _work(cuda):
    holder = types.SimpleNamespace(rec={})
    x, out = torch.ones(3), torch.zeros(3)

    def work():
        out.copy_(x * 2)

    def fn():
        work()
        cuda.note(holder, work, False)
    return fn


def test_a_capture_shares_the_sets_pool(monkeypatch):
    cuda = _cuda(monkeypatch)
    gs = GraphSet()
    gc = G.GraphCache(gs)
    fn = _work(cuda)
    for k in ("a", "b", "c"):
        gc.run((k,), fn)
    assert len(cuda.kws) == 3 and all(set(kw) == {"stream", "pool"} for kw in cuda.kws), cuda.kws
    assert len(cuda.pools) == 1 and all(kw["pool"] is cuda.pools[0] for kw in cuda.kws), "one pool for the set"
    assert all(kw["stream"] is cuda.kws[0]["stream"] for kw in cuda.kws), "one leased stream for the set"
    assert gc.drop() == 3 and gs._pool is None
    gc.run(("a",), fn)
    assert len(cuda.pools) == 2 and cuda.kws[-1]["pool"] is cuda.pools[1], "a new pool after a drop"
    # a cache without a set captures as before (no pool, no stream asked)
    bare = G.GraphCache()
    bare.run(("z",), fn)
    assert cuda.kws[-1] == {}
    return "3 captures on one leased stream and one pool; a new pool after the drop"


def test_the_bound_drops_the_cache_whole(monkeypatch):
    from engine import capture_lock
    cuda = _cuda(monkeypatch)
    gs = GraphSet()
    drops, resets, order = [], [], []
    real_drop = gs.drop

    def spy_drop(graphs):
        order.append("drop")
        drops.append(len([g for g in graphs if g is not None]))
        return real_drop(graphs)
    gs.drop = spy_drop
    real_reset_fn = capture_lock.graphs_reset
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True, raising=False)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: order.append("empty_cache"), raising=False)
    monkeypatch.setattr(capture_lock, "graphs_reset", lambda: (order.append("graphs_reset"), real_reset_fn()))
    gc = G.GraphCache(gs, max_graphs=3)
    fired = []
    gc.add_on_drop(lambda: fired.append(len(gc.graphs)))
    fn = _work(cuda)
    for k in ("a", "b", "c"):
        gc.run((k,), fn)
    for g in gc.graphs.values():
        real_reset = g.reset
        g.reset = (lambda r=real_reset: (resets.append(len(drops)), r()))
    gen = capture_lock.GEN["captures"]
    for k in ("a", "b", "c", "a"):
        gc.run((k,), fn)                        # replays: nothing dropped
    assert drops == [] and gc.bound_drops == 0 and len(gc.graphs) == 3
    gc.run(("d",), fn)                          # a fourth key: all three go at once, then "d" is captured
    assert drops == [3] and gc.bound_drops == 1 and list(gc.graphs) == [("d",)], (drops, list(gc.graphs))
    assert resets == [1, 1, 1], "every reset inside the one whole-set drop, none alone"
    assert order == ["drop", "empty_cache", "graphs_reset"], order
    assert fired == [0], "the on_drop callback ran after the graphs were cleared"
    assert capture_lock.GEN["captures"] > gen, "the reset is counted for the memory policy"
    assert gc.captures == 4 and G.MAX_GRAPHS == 64 and G.GraphCache().max_graphs == 64
    unbounded = G.GraphCache(GraphSet(), max_graphs=0)
    for k in range(80):
        unbounded.run((k,), fn)
    assert len(unbounded.graphs) == 80 and unbounded.bound_drops == 0
    return "3 replays drop nothing; a 4th key drops the 3 at once (no lone reset), on_drop fired, the reset counted"


def test_the_joint_tables_reset_with_the_joint_graphs(monkeypatch):
    from engine.models.qwen4_moe import describe as D
    _cuda(monkeypatch)
    assert inspect.signature(D._MultiEntPool.__init__).parameters["slots"].default == 129
    pools = []
    for _ in range(3):
        p = object.__new__(D._MultiEntPool)    # the tables need a device; the slots are host state
        p.slots, p._cap_map, p._next_cap = 129, {}, 1
        D._MULTI_POOLS.add(p)
        pools.append(p)
    for p in pools:
        for j in range(5):
            p._cap_map[("gkey", j)] = j + 1
        p._next_cap = 6
    jgc = G.GraphCache(GraphSet(), warmups=0, max_graphs=64)
    jgc.add_on_drop(D.reset_multi_pools)
    jgc.drop()
    assert all(p._cap_map == {} and p._next_cap == 1 for p in pools), [(p._cap_map, p._next_cap) for p in pools]
    # the family's joint cache: bounded at 64 (< the 128 capture slots), its drop resets the tables
    src = inspect.getsource(D.serve)
    assert "GraphCache(GraphSet(), warmups=0, max_graphs=64)" in src and "add_on_drop(reset_multi_pools)" in src
    return "129-slot tables; the joint cache's drop resets every pool's capture slots"


def _records(rt, rb):
    from engine.methods.ops.mix_gdn import MixGDN
    out = []
    for op in rt.model.ops():
        if isinstance(op, MixGDN):
            rec = rb[("gdn", op.layer)]
            for k, name in op.rec.items():
                out.append((rec[k], rb["scratch"][name]))
    return out


def test_gdn_records_are_the_scratch_copies(monkeypatch):
    from engine.methods.ops.mix_gdn import MixGDN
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
    gdn = [op for op in rt.model.ops() if isinstance(op, MixGDN)]
    assert gdn and not any(op.commit_graph for op in gdn), "the records by copy whether or not commits are captured"
    names = {name for name, _, _ in rt._scratch}
    assert all(set(op.rec.values()) <= names for op in gdn), "the records are declared scratch"
    a, b = rt.new_state(64), rt.new_state(64)
    for t in [5, 9, 31, 17]:
        rt.decode(t, a)
        rt.decode(t, b)
        a.length += 1
        b.length += 1
    gc = G.GraphCache(GraphSet())
    blocks = (([7, 11, 23, 44, 8], [-1, 0, 1, 0, 3], [0, 3, 4]), ([6, 2, 19, 40, 13], [-1, 0, 0, 2, 2], [0, 2, 4]),
              ([7, 11, 23, 44, 8], [-1, 0, 1, 0, 3], [0, 1, 2]))
    for toks, par, path in blocks:
        rb = rt.verify(toks, par, a, graphs=gc)
        pairs = _records(rt, rb)
        assert pairs and all(r.data_ptr() == s.data_ptr() and r.shape == s.shape for r, s in pairs), \
            "the commit reads the row buffers' scratch, never a tensor the pass made"
        rt.commit(a, path, graphs=gc)
        rt.verify(toks, par, b)
        rt.commit(b, path)
        assert all(torch.equal(x, y) for x, y in zip(a.sections().values(), b.sections().values())), path
    # one key for the three blocks (the walk is staged data): one capture, then two replays, each commit on the
    # records the replay wrote into the scratch
    assert gc.captures == 1 and len(gc.graphs) == 1, gc.captures
    return f"{len(gdn)} delta-rule layers' records in the scratch; commits after a capture and two replays"


def test_index_scores_are_the_calls_own():
    from engine.methods.ops import index_blocks
    src = inspect.getsource(index_blocks)
    assert '("sc", cls)' not in src and "sc = torch.empty(M, cls" in src
    return "no per-class score buffer on the row buffers"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
