"""Graph capture owned by the pass (ENG-504, R29c; design 3.5, D35): one cache for every captured pass, in place of
each family's decode, verify, joint and commit graph classes.

    gc = GraphCache(graph_set=None)
    gc.run(key, fn, states)      the pass `fn` (no arguments: it reads the staged buffers and the states, and writes
                                 the row buffers and the states, all fixed tensors) captured at its key's first run and
                                 replayed after; `states`: the states the warm-up runs may write
    gc.drop()                    every graph reset at once (the set's capture stream is its own)

    key(plan, parts, write)      (plan digest, regime, rows, each lane's context classes, the lane layout, write, the
                                 lanes' states, the tiles their row buffers hold: a graph holds the tensors it was
                                 captured with, and buffers grown for a walk that saves more tiles are new ones)

A capture runs the pass twice on a side stream first (the kernels' first calls, the constants), then captures it
under the capture lock on the set's stream (engine/models/graph_set.py, engine/capture_lock.py), as every family's
graph classes do. The warm-ups write what the pass writes, so what they may write is kept before and put back after:
each state's sections whole, its held buffers whole (a parked commit's rows and their count: a warm-up walks them in
and zeroes the count, the replay must find them again) and its views' rows from the length on (`CAPTURE_ROWS` of them,
the most a block or a capture writes past the length). A graph keeps the tensors it was captured with: the caller
stages into the same row buffers and the states keep their tensors (a restore copies in place).
"""

from __future__ import annotations

import torch

#: rows a captured pass may write past a state's length (a block of at most 33 rows; a commit's moves)
CAPTURE_ROWS = 64


def saved(states, rows: int = CAPTURE_ROWS) -> list:
    """What a capture's warm-ups may write, cloned: each state's sections and held buffers whole, its views' rows from
    its length on."""
    out = []
    for st in states:
        held = st.held().values() if hasattr(st, "held") else ()
        for t in list(st.sections().values()) + list(held):
            out.append((t, 0, 0, t.shape[0] if t.dim() else 0))
        L = st.length
        for _, t, ax in st.views():
            out.append((t, ax, L, min(rows, t.shape[ax] - L)))
    return [(t, ax, lo, n, t.narrow(ax, lo, n).clone()) for t, ax, lo, n in out if n > 0]


def restore(kept: list) -> None:
    for t, ax, lo, n, x in kept:
        t.narrow(ax, lo, n).copy_(x)


def key(plan, parts, write: bool) -> tuple:
    return (plan.digest(), plan.regime, sum(p.M for p in parts),
            tuple(tuple(sorted(p.cls.items())) for p in parts), tuple(p.M for p in parts), bool(write),
            tuple(id(p.state) for p in parts), tuple(p.rb.get("slots", 1) for p in parts))


class GraphCache:
    def __init__(self, graph_set=None, warmups: int = 2):
        self.graph_set, self.warmups = graph_set, int(warmups)
        self.graphs: dict = {}
        self.captures = 0

    def _capture(self, fn, states):
        from engine import capture_lock
        kept = saved(states)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(self.warmups):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        kw = {"stream": self.graph_set.stream()} if self.graph_set is not None else {}
        with capture_lock.LOCK, torch.cuda.graph(g, **kw):
            fn()
        torch.cuda.synchronize()
        restore(kept)
        self.captures += 1
        if self.graph_set is not None:
            self.graph_set.holding = True
        return g

    def run(self, k, fn, states=()) -> None:
        g = self.graphs.get(k)
        if g is None:
            g = self.graphs[k] = self._capture(fn, states)
        g.replay()

    def drop(self) -> int:
        n = len(self.graphs)
        if self.graph_set is not None:
            self.graph_set.drop(list(self.graphs.values()))
        else:
            for g in self.graphs.values():
                g.reset()
        self.graphs.clear()
        return n
