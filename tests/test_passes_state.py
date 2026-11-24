"""ENG-502 (R25): the generic state (engine/methods/passes/state.py) on the cache tiers, on the CPU.

tests/test_cache_any_model.py's made-up model (`Toy`: two recurrent sections of different dtypes, three views of
different shapes, dtypes and token axes, and as many more of each as asked) runs here with its state built by
`GenericState` from declared sections and views, and every tier scenario of that file passes on it unchanged: a
snapshot round trip, the resident prefix's anchors and resume, a guest whose block lands late, the disk tier after a
restart (format 2 under the state's names), the session spill (plain and compressed), the drafter's resume over the
restored rows, a prewarm that yields between blocks. And the state's own rules:

  1  sections and views keep the declared order and token axes; a name declared twice is refused
  2  nbytes, the signature, a snapshot and its restore in place (the same tensors, as a captured graph needs)
  3  a reset zeroes the sections and the length, and keeps the views
  4  off a CUDA device (or below the pool's row floor) the views are plain tensors and there is no paged set

Run: python tests/test_passes_state.py
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import test_cache_any_model as TC  # noqa: E402  (its CPU environment comes first)
import torch  # noqa: E402

from engine.methods.ops.base import ROWS, Section, StateDecl, View  # noqa: E402
from engine.methods.passes.state import GenericState  # noqa: E402

_ToyBase = TC.Toy


def toy_decl(wide: int = 0) -> StateDecl:
    """The toy model's state as an op would declare it: its two sections, its three views, and `wide` more."""
    return StateDecl(
        sections=(Section("toy.sum", (3, 5), torch.float32), Section("toy.count", (2,), torch.int64),
                  *(Section(f"toy.layer.{k}", (2, 3), torch.float32) for k in range(wide))),
        views=(View("a", (2, ROWS, 4), torch.bfloat16), View("b", (ROWS, 3), torch.float32),
               View("c", (1, 2, ROWS), torch.float16), *(View(f"x{k}", (ROWS, 2), torch.float32) for k in range(wide // 2))))


class GToy(_ToyBase):
    """`Toy` whose every state tensor is the generic state's."""

    def __init__(self, max_len: int = 512, wide: int = 0):
        super().__init__(max_len, wide)
        self.gs = GenericState([toy_decl(wide)], cap=max_len, device="cpu")
        g = self.gs
        self.s1, self.s2 = g["toy.sum"], g["toy.count"]
        self.xs = [g[f"toy.layer.{k}"] for k in range(wide)]
        self.va, self.vb, self.vc = g["a"], g["b"], g["c"]
        self.xv = [g[f"x{k}"] for k in range(wide // 2)]

    def cache_state(self):
        return self.gs


SCENARIOS = ("test_a_snapshot_round_trips_every_section_and_view", "test_the_resident_prefix_resumes_a_new_model_exactly",
             "test_a_guest_whose_last_block_lands_late_leaves_the_resident_rows_intact",
             "test_the_disk_tier_round_trips_a_new_model_after_a_restart", "test_the_session_spill_round_trips_a_new_model",
             "test_a_drafter_resumes_over_committed_rows_and_again_over_the_restored_ones",
             "test_a_prewarm_yields_between_blocks_and_keeps_what_it_did_not_finish")


def test_every_tier_scenario_on_a_generic_state():
    TC.Toy = GToy
    try:
        done = []
        for name in SCENARIOS:
            getattr(TC, name)()
            done.append(name)
    finally:
        TC.Toy = _ToyBase
    assert isinstance(GToy().cache_state(), GenericState)
    return f"{len(done)} scenarios of tests/test_cache_any_model.py on the generic state"


def test_order_axes_and_one_name_once():
    g = GenericState([toy_decl(4)], cap=64)
    assert list(g.sections()) == ["toy.sum", "toy.count", "toy.layer.0", "toy.layer.1", "toy.layer.2", "toy.layer.3"]
    assert [(n, ax, tuple(t.shape)) for n, t, ax in g.views()] == [
        ("a", 1, (2, 64, 4)), ("b", 0, (64, 3)), ("c", 2, (1, 2, 64)), ("x0", 0, (64, 2)), ("x1", 0, (64, 2))]
    assert g.names()[:2] == ["toy.sum", "toy.count"] and "a" in g and "zz" not in g
    try:
        GenericState([toy_decl(), StateDecl(views=(View("b", (ROWS, 3), torch.float32),))], cap=8)
    except ValueError as e:
        assert "declared twice" in str(e)
    else:
        raise AssertionError("a name declared twice was taken")


def test_bytes_signature_snapshot_and_reset():
    g = GenericState([toy_decl()], cap=32)
    assert g.nbytes() == 3 * 5 * 4 + 2 * 8
    sig = g.signature()
    assert sig == GenericState([toy_decl()], cap=99).signature(), "the signature is the sections', not the capacity's"
    g["toy.sum"].fill_(2.0)
    g["toy.count"].fill_(7)
    snap = g.clone()
    held = g["toy.sum"]
    g["toy.sum"].zero_()
    g.restore(snap)
    assert g["toy.sum"] is held and torch.equal(held, torch.full((3, 5), 2.0)), "restored in place"
    g["a"].fill_(1.0)
    g.length, g.block = 9, ("blk",)
    g.reset_inplace()
    assert g.length == 0 and g.block is None and g["toy.sum"].abs().sum() == 0 and g["toy.count"].abs().sum() == 0
    assert g["a"].abs().sum() > 0, "the view rows stay (rows past the length are never read)"
    other = GenericState([StateDecl(sections=(Section("other", (3, 5), torch.float32),))], cap=8)
    try:
        g.restore(other.clone())
    except ValueError:
        pass
    else:
        raise AssertionError("a snapshot of another signature was restored")


def test_no_paged_set_off_a_device():
    g = GenericState([toy_decl()], cap=1 << 15, device="cpu", paged=True)
    assert g.pages is None and g["a"].shape == (2, 1 << 15, 4)


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
