"""ENG-504 (R28a): staging (engine/methods/passes/stage.py) on the CPU.

  1  the columns of LFM2.5's description are the ones its engine stages (tokens, positions, slots, the attention
     control and ancestors, the conv's window sources), the int64 ones first; and for chains and trees at several
     lengths, and for a decode step, the staged values are its engine's `stage_rows` / `stage` values (the ancestors
     on each row's path; past it the entries are never read)
  2  the walk refuses a parent that is not before its row and a second root
  3  a column two ops define differently, or one nothing defines, is refused; one defined alike by many ops is one
  4  the row buffers: one host image and one device image, a view a column, the outputs and the ops' scratch rows
  5  ENG-591 (WP5): a scratch entry on the slot axis holds the walk's saved slots (a chain's walk and a chunk's save
     none: one tile; a tree its `tree_ctl` count); `fit_slots` grows only those entries, only upward; `scratch_bytes`
     is what the buffers hold

Run: python tests/test_passes_stage.py
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("TRITON_INTERPRET", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from engine.methods.passes import stage as S  # noqa: E402

BLOCKS = (([7, 19, 23, 44, 31, 5], [-1, 0, 1, 2, 3, 4]), ([7, 19, 23, 44], [-1, 0, 1, 1]),
          ([41, 13, 52, 29, 55, 17, 48, 33, 21], [-1, 0, 1, 2, 1, 4, 0, 6, 6]), ([9], [-1]))


def _lfm():
    from engine.models.lfm2_moe.describe import describe
    from tests.test_lfm2_moe_engine import tiny
    cfg, eng, _ = tiny()
    return cfg, eng, describe(cfg, eng.W, eng.experts, device="cpu", max_len=eng.max_len)


def test_lfm_columns_and_values_are_its_engines():
    cfg, eng, model = _lfm()
    cols = S.columns(model.ops())
    names = [c.name for c in cols]
    assert set(names) == {"tok", "pos", "slot", "ctl", "anc", "csrc"} and names[:3] == ["tok", "pos", "slot"], names
    assert [c.dtype for c in cols] == ["int64"] * 3 + ["int32"] * 3
    st = eng.new_state(128)
    n = 0
    for L in (0, 5, 40):
        st.length = L
        for toks, par in BLOCKS:
            M = len(toks)
            rb = S.row_buffers(cols, M, "cpu", cfg.vocab_size, cfg.hidden_size, torch.bfloat16)
            w = S.walk(toks, par, L)
            S.stage(rb, cols, w)
            if M == 1:
                eng.stage(toks[0], st)
            else:
                eng.stage_rows(toks, par, st)
            want = eng._rows_buffers(M)["h"]
            for name in ("tok", "pos", "slot", "ctl", "csrc"):
                assert np.array_equal(rb["h"][name].numpy(), want[name].numpy()), (L, toks, name)
                assert torch.equal(rb["d"][name], rb["h"][name]), "the device image is the host's"
            for i, pa in enumerate(w.paths):
                assert np.array_equal(rb["h"]["anc"].numpy()[i, :len(pa)], want["anc"].numpy()[i, :len(pa)]), (L, i)
            n += 1
    return f"{n} blocks (chains, trees, a decode step at 3 lengths) staged as the engine stages them"


def test_the_walk_refuses_what_is_not_a_tree_in_order():
    for par, why in (([-1, 1], "not before it"), ([-1, 0, -1], "one root")):
        try:
            S.walk([1] * len(par), par, 0)
        except ValueError as e:
            assert why in str(e), (why, str(e))
        else:
            raise AssertionError(par)
    w = S.walk([5, 6, 7], [-1, 0, 0], 10, delta=3)
    assert w.paths == [[0], [0, 1], [0, 2]] and w.depth.tolist() == [0, 1, 1] and w.M == 3
    assert STD("pos").fill(w).tolist() == [13, 14, 14] and STD("slot").fill(w).tolist() == [10, 11, 12]
    assert STD("ctl").fill(w).tolist() == [[11, 10], [12, 10], [12, 10]]


def STD(name):
    return S.STANDARD[name]()


class _Op:
    def __init__(self, names, defs=None):
        self._n, self._d = names, defs or {}

    def columns(self):
        return self._n

    def column(self, name):
        return self._d.get(name)


def test_columns_are_defined_once():
    def src2(w):
        return np.zeros((w.M, 2))

    def src3(w):
        return np.zeros((w.M, 3))
    a = _Op(("tok", "csrc"), {"csrc": S.Column("csrc", S.INT32, 2, src2)})
    b = _Op(("csrc", "pos"), {"csrc": S.Column("csrc", S.INT32, 2, src2)})
    cols = S.columns([a, b])
    assert [c.name for c in cols] == ["tok", "pos", "csrc"]
    for bad, why in (([a, _Op(("csrc",), {"csrc": S.Column("csrc", S.INT32, 3, src3)})], "defined twice"),
                     ([_Op(("nope",))], "nothing defines")):
        try:
            S.columns(bad)
        except ValueError as e:
            assert why in str(e), (why, str(e))
        else:
            raise AssertionError(why)


def test_the_row_buffers():
    from engine.methods.ops.base import ROWS
    cols = S.columns([_Op(("tok", "pos", "ctl", "anc"))])
    rb = S.row_buffers(cols, 3, "cpu", 50, 8, torch.bfloat16, scratch=[("bx.1", (ROWS, 8), torch.bfloat16)])
    assert rb["hbuf"].numel() == 8 * 3 * 2 + 4 * (3 * 2 + 3 * 33 + 1), "the int32 region padded to an even count"
    assert rb["dbuf"].shape == rb["hbuf"].shape
    assert rb["h"]["tok"].shape == (3,) and rb["h"]["anc"].shape == (3, 33) and rb["d"]["ctl"].dtype == torch.int32
    assert rb["logits"].shape == (3, 50) and rb["logits"].dtype == torch.float32 and rb["next_h"].dtype == torch.long
    assert rb["hidden"].shape == (3, 8) and rb["scratch"]["bx.1"].shape == (3, 8) and rb["attn"] == {}
    try:
        S.stage(rb, cols, S.walk([1, 2], [-1, 0], 0))
    except ValueError as e:
        assert "into buffers of 3" in str(e)
    else:
        raise AssertionError("a block staged into buffers of another width")


def test_scratch_by_saved_slots():
    from engine.methods.ops.base import ROWS, SLOTS
    from tools import fn_seq_kernels as SK
    for toks, parents in BLOCKS:
        w = S.walk(toks, parents, 10)
        assert S.saved_slots(w) == SK.tree_ctl(parents)[1], parents
    assert [S.saved_slots(S.walk(*b, 10)) for b in BLOCKS] == [0, 1, 3, 0]
    assert S.saved_slots(S.chain(list(range(4, 36)), 10)) == 0
    sc = [("bx.1", (ROWS, 8), torch.bfloat16), ("t.1", (SLOTS, 2, 3), torch.float32)]
    held = lambda rb: sum(v.numel() * v.element_size() for v in rb["scratch"].values())  # noqa: E731
    cols = S.columns([_Op(("tok",))])
    rb = S.row_buffers(cols, 32, "cpu", 50, 8, torch.bfloat16, scratch=sc)
    assert rb["scratch"]["t.1"].shape == (1, 2, 3) and rb["scratch"]["bx.1"].shape == (32, 8) and rb["slots"] == 1
    assert held(rb) == S.scratch_bytes(sc, 32) == 32 * 8 * 2 + 6 * 4
    bx = rb["scratch"]["bx.1"]
    assert not S.fit_slots(rb, sc, 1) and not S.fit_slots(rb, sc, 0)
    assert S.fit_slots(rb, sc, 3) and rb["slots"] == 3 and rb["scratch"]["t.1"].shape == (3, 2, 3)
    assert rb["scratch"]["bx.1"] is bx, "an entry on the rows axis is not made again"
    assert held(rb) == S.scratch_bytes(sc, 32, 3) and not S.fit_slots(rb, sc, 2) and rb["slots"] == 3
    rb = S.row_buffers(cols, 9, "cpu", 50, 8, torch.bfloat16, scratch=sc, slots=3)
    assert rb["scratch"]["t.1"].shape == (3, 2, 3) and rb["slots"] == 3 and held(rb) == S.scratch_bytes(sc, 9, 3)
    assert S.scratch_shape((SLOTS, ROWS, 5), 7, 0) == (1, 7, 5)


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
