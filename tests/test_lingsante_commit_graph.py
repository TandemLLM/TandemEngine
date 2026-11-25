"""ENG-607 (round 4 D1): LingSante's commit captured (describe.py COMMIT_GRAPH, `mix.gdn` capture_commit), on a host.

A captured commit is the eager commit replayed: KDA's parked commit (device copies by the staged path, a count the
graph key holds) and the latent attention's row moves. Two things make a replay write what the eager commit writes:
the capture puts back what its warm-ups wrote (passes/graphs.py `saved`, `restore`), and the commit reads its block's
records from fixed tensors (the row buffers' scratch), not from the tensors a pass's Python run last bound.

On a CPU nothing is captured, so a stand-in cache does to the states what a capture does (tests/test_graphs_held.py
`StandIn`: the kept buffers, the pass twice, the restore, the pass once) for every decode, verify and commit. Checked,
for the latent attention "rows" and "split" and the shared expert "dense" and "bank" (window C'' may flip them):

  C1  the knob: off by default (today's eager commit), on: the runtime captures commits; the plan digests do not move
  C2  the walk's commit refuses the capture (it reads the path on the host)
  C3  the records: with the knob on, a verify leaves its records in the row buffers' scratch (same tensors at every
      call), their values the off runtime's to the bit
  C4  drafted rounds (chains, trees with a moved path, plain steps, path lengths 1 to 32) through the stand-in with the
      knob on: every logit row, every section, held buffer and latent row equal the same rounds run eagerly with the
      knob off (today), to the bit; the commit's keys are the runtime's
  C5  the stand-in catches a capture that loses writes: without the views' restore (a moved path's latents) and
      without the sections' restore (the conv window) the rounds differ

The device proof (a real capture and replay, K9 in tests/test_lingsante_device.py) is window D's.
Run: python tests/test_lingsante_commit_graph.py
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import torch  # noqa: E402

from engine.methods.passes import graphs as G  # noqa: E402
from engine.methods.passes import plan as P  # noqa: E402
from engine.methods.passes.runtime import Runtime  # noqa: E402
from engine.models.lingsante import describe as D  # noqa: E402
from families import lingsante as L  # noqa: E402
from test_graphs_held import StandIn  # noqa: E402

ML = 256
PROMPT = [5, 17, 3, 99, 42, 7, 61, 8, 23, 4, 90, 12]
#: the forms window C'' may leave: the latent attention's kernel and the shared expert's form
FORMS = (("rows", "dense"), ("split", "bank"), ("rows", "bank"), ("split", "dense"))
#: the rounds: ("plain",) a decode step; (tokens' offsets, parents, path kept)
_TREE1 = ([0, 1, 2, 9], [-1, 0, 1, 0], [0, 1, 2])
_TREE2 = ([0, 9, 1, 2], [-1, 0, 0, 2], [0, 2, 3])
ROUNDS = [_TREE1, _TREE2, ("plain",), (5, 3), (1, 1), (32, 32), (7, 2), ("plain",), _TREE2, (4, 4), (12, 9),
          ("plain",), (3, 1), _TREE1, (2, 2), (16, 5), (5, 3), _TREE2]


def _rt(mla, shared, on):
    return Runtime(D.describe(L.config(), L.loaded(), "cpu", ML, mla=mla, shared=shared, commit_graph=on), "cpu", ML)


_RTS: dict = {}


def rt(mla="rows", shared="dense", on=False):
    k = (mla, shared, on)
    if k not in _RTS:
        _RTS[k] = _rt(*k)
    return _RTS[k]


def _tok(i: int) -> int:
    return (7 * i + 3) % L.VOCAB


def _snap(st) -> dict:
    """Every tensor of the state: sections, held buffers, views whole."""
    out = {f"s:{k}": t.clone() for k, t in st.sections().items()}
    out.update({f"h:{k}": t.clone() for k, t in st.held().items()})
    out.update({f"v:{k}": t.clone() for k, t, _ in st.views()})
    return out


def _diff(a: dict, b: dict) -> list:
    return [k for k in a if not torch.equal(a[k], b[k])]


def rounds(r, graphs=None) -> tuple:
    """The prompt, then ROUNDS: each round's kept logit rows; the state after every round; the state settled."""
    st = r.new_state(ML)
    r.prompt(st, PROMPT, head="none")
    rows, snaps = [], []
    for rd in ROUNDS:
        a = st.length
        if rd[0] == "plain":
            rows.append(r.decode(_tok(a), st, graphs=graphs)["logits"][:1].clone())
            st.length += 1
        elif isinstance(rd[0], list):
            offs, par, path = rd
            rb = r.verify([_tok(a + o) for o in offs], par, st, graphs=graphs)
            rows.append(rb["logits"][:len(offs)][path].clone())
            r.commit(st, path, graphs=graphs)
        else:
            w, n = rd
            toks = [_tok(a + j) for j in range(n)] + [(_tok(a + j) + 1) % L.VOCAB for j in range(n, w)]
            rb = r.verify(toks, [-1] + list(range(w - 1)), st, graphs=graphs)
            rows.append(rb["logits"][:n].clone())
            r.commit(st, list(range(n)), graphs=graphs)
        snaps.append(_snap(st))
    r.flush(st)
    return rows, snaps, _snap(st)


class Keys(StandIn):
    """The stand-in, with the keys it was handed."""

    def __init__(self, saved=G.saved):
        super().__init__(saved)
        self.keys = []

    def run(self, k, fn, states=()) -> None:
        self.keys.append(k)
        super().run(k, fn, states)


# ------------------------------------------------------------------ C1
def test_c1_the_knob():
    assert D.COMMIT_GRAPH is True, "the commit's records fixed and the commit captured, with MLA split (R4-Cpp-2)"
    assert L.runtime().commit_graph, "the tiny family's served description: the commit captured"
    out = []
    for mla, shared in FORMS:
        off, on = rt(mla, shared, False), rt(mla, shared, True)
        assert not off.commit_graph and on.commit_graph and on.parkers, (mla, shared)
        d_off = {g: P.compile(off.model, g).digest() for g in ("row", "block", "chunk")}
        d_on = {g: P.compile(on.model, g).digest() for g in ("row", "block", "chunk")}
        assert d_on == d_off, f"{mla}/{shared}: the knob moved a plan digest"
        out.append(f"{mla}/{shared} {d_off['block'][:8]}")
    return "on by default; off and on: commit_graph; plan digests equal on and off: " + ", ".join(out)


# ------------------------------------------------------------------ C2
def test_c2_the_walk_refuses():
    from test_ops_options import _gdn
    assert not _gdn(commit="walk").commit_graph and not _gdn(commit="parked").commit_graph
    assert _gdn(commit="parked", capture_commit=True).commit_graph
    try:
        _gdn(commit="walk", capture_commit=True)
    except ValueError as e:
        return f"walk + capture_commit: {e}"
    raise AssertionError("the walk's commit took capture_commit")


# ------------------------------------------------------------------ C3
def test_c3_records_in_the_scratch():
    out = []
    for mla, shared in FORMS:
        off, on = rt(mla, shared, False), rt(mla, shared, True)
        kda = [op for op in on.model.ops() if getattr(op, "parks", False)]
        got = {}
        for name, r in (("off", off), ("on", on)):
            st = r.new_state(ML)
            r.prompt(st, PROMPT, head="none")
            ptrs = []
            for w in (5, 5):
                rb = r.verify([_tok(st.length + j) for j in range(w)], [-1] + list(range(w - 1)), st)
                ptrs.append({op.layer: {k: t.data_ptr() for k, t in rb[("gdn", op.layer)].items()} for op in kda})
            got[name] = ({op.layer: {k: t.clone() for k, t in rb[("gdn", op.layer)].items()} for op in kda}, ptrs, rb)
        rec_on, ptrs_on, rb_on = got["on"]
        rec_off = got["off"][0]
        for op in kda:
            for k in ("y", "g", "beta", "x"):
                assert torch.equal(rec_on[op.layer][k], rec_off[op.layer][k]), (mla, shared, op.layer, k)
                assert rb_on[("gdn", op.layer)][k].data_ptr() == rb_on["scratch"][op.rec[k]].data_ptr()
        assert ptrs_on[0] == ptrs_on[1], "the records moved between two verifies"
        out.append(f"{mla}/{shared}")
    return f"{len(kda)} KDA layers' records in the scratch, the off runtime's values: " + ", ".join(out)


# ------------------------------------------------------------------ C4
def test_c4_drafted_rounds_through_the_stand_in():
    out = []
    for mla, shared in FORMS:
        ref_rows, ref_snaps, ref_end = rounds(rt(mla, shared, False))
        gc = Keys()
        rows, snaps, end = rounds(rt(mla, shared, True), graphs=gc)
        bad = [i for i, (a, b) in enumerate(zip(rows, ref_rows)) if not torch.equal(a, b)]
        assert not bad, f"{mla}/{shared}: rounds {bad} differ"
        for i, (a, b) in enumerate(zip(snaps, ref_snaps)):
            assert not _diff(a, b), f"{mla}/{shared}: round {i}: {_diff(a, b)[:4]}"
        assert not _diff(end, ref_end), f"{mla}/{shared}: settled: {_diff(end, ref_end)[:4]}"
        commits = [k for k in gc.keys if k[0] == "commit"]
        n_commit = sum(1 for rd in ROUNDS if rd[0] != "plain")
        assert len(commits) == n_commit, (len(commits), n_commit)
        moved = {k[3] for k in commits}
        assert moved == {True, False}, moved
        out.append(f"{mla}/{shared}: {len(rows)} rounds, {len(commits)} commits through the stand-in "
                   f"({len(set(commits))} keys)")
    return "; ".join(out)


# ------------------------------------------------------------------ C5
def _no_views(states, rows: int = G.CAPTURE_ROWS) -> list:
    return [k for k in G.saved(states, rows) if k[2] == 0]


def _no_sections(states, rows: int = G.CAPTURE_ROWS) -> list:
    keep = {id(t) for st in states for t in st.sections().values()}
    return [k for k in G.saved(states, rows) if id(k[0]) not in keep]


def test_c5_the_stand_in_catches_a_lost_write():
    ref = rounds(rt("rows", "dense", False))
    out = []
    for name, saved in (("views", _no_views), ("sections", _no_sections)):

        class Only(StandIn):
            """The faulty restore on the commits only (the passes keep the right one)."""

            def run(self, k, fn, states=()):
                self.saved = saved if k[0] == "commit" else G.saved
                super().run(k, fn, states)
        rows, snaps, end = rounds(rt("rows", "dense", True), graphs=Only())
        bad = [i for i, (a, b) in enumerate(zip(rows, ref[0])) if not torch.equal(a, b)]
        bad_s = [i for i, (a, b) in enumerate(zip(snaps, ref[1])) if _diff(a, b)]
        assert bad or bad_s, f"a commit capture without the {name}' restore was not caught"
        out.append(f"without the {name}: rows differ from round {bad[0] if bad else None}, "
                   f"states from round {bad_s[0] if bad_s else None}")
    return "; ".join(out)


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
