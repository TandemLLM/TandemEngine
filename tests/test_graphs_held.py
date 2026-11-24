"""ENG-605 (design point 12.2): a capture with rows parked. A capture runs the pass twice before it captures, then puts
back what the warm-ups wrote (engine/methods/passes/graphs.py `saved`, `restore`). A parked commit's rows and their
count are held buffers: the first warm-up walks them into the state and zeroes the count, so a capture that keeps the
sections alone puts the state back and leaves the count at 0, and the replay walks nothing in.

On a CPU a stand-in cache does what a capture does to the states: the kept buffers, the pass twice, the restore, the
pass once (the replay). The tiny LingSante (tests/families/lingsante.py, the only family whose commit parks), with n
rows parked: a decode step and a verify through the stand-in equal the same call made eagerly, rows and sections to
the bit; with b3c4869c's `saved` (sections and views only) they do not.

Run: python tests/test_graphs_held.py
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import torch  # noqa: E402

from engine.methods.passes import graphs as G  # noqa: E402
from families import lingsante as L  # noqa: E402

PROMPT = [5, 17, 3, 99, 42, 7, 61, 8, 23]
#: the verified chain; its first n rows are committed (parked)
CHAIN = [11, 12, 13, 14, 15, 16, 17, 18]


def saved_sections_only(states, rows: int = G.CAPTURE_ROWS) -> list:
    """b3c4869c's `saved`: sections whole and views from the length on, no held buffers."""
    out = []
    for st in states:
        for t in st.sections().values():
            out.append((t, 0, 0, t.shape[0] if t.dim() else 0))
        n0 = st.length
        for _, t, ax in st.views():
            out.append((t, ax, n0, min(rows, t.shape[ax] - n0)))
    return [(t, ax, lo, n, t.narrow(ax, lo, n).clone()) for t, ax, lo, n in out if n > 0]


class StandIn:
    """What `GraphCache` does to the states, on a host: kept, the warm-ups, the restore, then the replay."""

    def __init__(self, saved=G.saved, warmups: int = 2):
        self.saved, self.warmups, self.captures = saved, warmups, 0

    def run(self, k, fn, states=()) -> None:
        kept = self.saved(states)
        for _ in range(self.warmups):
            fn()
        G.restore(kept)
        self.captures += 1
        fn()


def _parked(rt, n: int):
    st = rt.new_state(64)
    rt.prompt(st, PROMPT, head="none")
    rt.verify(CHAIN, [-1] + list(range(len(CHAIN) - 1)), st)
    rt.commit(st, list(range(n)))
    assert rt.parked(st) and st.parked == n, (st.parked, n)
    return st


def _same(a, b) -> list:
    """Names that differ between two states (sections and held buffers), to the bit."""
    bad = [k for k, t in a.sections().items() if not torch.equal(t, b.sections()[k])]
    return bad + [k for k, t in a.held().items() if not torch.equal(t, b.held()[k])]


def _case(kind: str, n: int, saved) -> list:
    rt = L.runtime()
    eager, cap = _parked(rt, n), _parked(rt, n)
    assert not _same(eager, cap)
    if kind == "decode":
        ra = rt.decode(31, eager)["logits"][:1].clone()
        rb = rt.decode(31, cap, graphs=StandIn(saved))["logits"][:1].clone()
    else:
        toks, par = [31, 32, 33], [-1, 0, 1]
        ra = rt.verify(toks, par, eager)["logits"][:3].clone()
        rb = rt.verify(toks, par, cap, graphs=StandIn(saved))["logits"][:3].clone()
    bad = [] if torch.equal(ra, rb) else ["logits"]
    return bad + _same(eager, cap)


def test_a_capture_keeps_the_parked_rows():
    for kind in ("decode", "verify"):
        for n in (1, 5):
            bad = _case(kind, n, G.saved)
            assert not bad, f"{kind} with {n} parked: {bad[:4]}"


def test_sections_only_loses_them():
    for kind in ("decode", "verify"):
        bad = _case(kind, 5, saved_sections_only)
        assert any(b.startswith("gdn.S.") for b in bad), f"{kind}: b3c4869c's saved() was not caught ({bad})"


def test_a_state_with_no_held_buffers_keeps_what_it_kept():
    """`saved` of a state with no parking op: the same entries as before (sections, views), nothing more."""
    rt = L.runtime()
    st = rt.new_state(64)
    rt.prompt(st, PROMPT, head="none")

    class NoHeld:
        def __init__(self, s):
            self.s, self.length = s, s.length

        def sections(self):
            return self.s.sections()

        def views(self):
            return self.s.views()

    a, b = G.saved([NoHeld(st)]), saved_sections_only([st])
    assert len(a) == len(b) and all(x[0] is y[0] and torch.equal(x[4], y[4]) for x, y in zip(a, b))
    assert len(G.saved([st])) == len(b) + len(st.held())


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  {name}  ok")
    print("test_graphs_held: all passed")
