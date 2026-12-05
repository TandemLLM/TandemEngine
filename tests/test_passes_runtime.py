"""ENG-504 (R28c, R29a, R29b): the generic row pass (engine/methods/passes/runtime.py) on the CPU.

  1  P1 on LFM2.5's tiny model (its row kernels in the Triton interpreter): its description run by the runtime gives
     every digest of P1's script that its engine gives (both prompts fed by decode steps until the prompt pass,
     R30): decode steps, a chain block and a rollback, a tree and a moved path's commit, two lanes in one joint pass,
     the cache state of both lanes; neither of its plans runs a step a lane at a time (its `_rows` is D9's rule);
     its description built twice has the same plan digests
  2  D49: a decode step, a block, a commit and a joint pass issue no tensor operation outside a step (the staging
     copies of the control buffers aside)
  3  the matrix-state commit (tests/families/toy.py's gated delta-rule model): a tree's moved path committed leaves
     the state its decode steps leave, and the next decode step's logits; a chain's first rows likewise
  4  two lanes in one pass are each lane's lone verify; so are they when the MLP and the head are G past 3 rows (the
     plan runs them a lane at a time inside the pass, D9: 5 rows together, 2 and 3 alone)
  5  refused: more rows than a joint pass takes, a block one row past the width the block plan is compiled for (a
     block of that width runs), a commit of a path that is not a root path of the last block
  6  a model with no op that parks its commit: `parked` is False after a commit, `flush` and `drop_parked` issue
     nothing and leave the state as it is
  7  ENG-591 (WP5): the delta rule's scratch tiles by the walk's saved slots. A 32-row chain allocates one tile a
     layer, its rows the decode steps'; a tree of the same width that saves 15 grows them to 15 (nothing computed
     outside a step), its path rows the decode steps'; a chain after it keeps 15 and its rows; the bytes held are
     `scratch_bytes` of the model's scratch at both counts; the self-check at every width from 2 to 32 passes and
     leaves one tile a layer in every width's buffers

Run: python tests/test_passes_runtime.py
"""

from __future__ import annotations

import os
import sys
import unittest

os.environ.setdefault("TRITON_INTERPRET", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from engine.methods.passes import trace as T  # noqa: E402
from engine.methods.passes.runtime import Runtime  # noqa: E402
from families import toy  # noqa: E402


def _triton() -> bool:
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


def _lfm():
    from engine.models.lfm2_moe.describe import describe
    from families import lfm2_moe as FL
    d = FL.build()
    eng = d.eng

    def rt():
        return Runtime(describe(eng.cfg, eng.W, eng.experts, device="cpu", max_len=eng.max_len), "cpu", eng.max_len)
    return d, rt


def test_p1_on_lfm_is_its_engines():
    if not _triton():
        raise unittest.SkipTest("no Triton (LFM2.5's row kernels run in its interpreter here)")
    from families import script
    from families.runtime import RowsPrompt, RuntimeDriver
    d, build = _lfm()
    rt = build()
    again = build()
    assert all(rt.plan_digest(r) == again.plan_digest(r) for r in ("row", "block")), "a description built again"
    a = script.digests(RowsPrompt(d))
    b = script.digests(RowsPrompt(RuntimeDriver("lfm2_moe", rt, 128)))
    moved = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    assert not moved, f"{len(moved)} of {len(a)} digests differ: {moved[:10]}"
    fan = [s.name for pl in rt.plans.values() for s in pl.steps() if s.name.startswith("lanes/")]
    assert not fan and rt.plans["block"].joint, f"LFM2.5's rows are D9's rule already: nothing a lane at a time {fan}"
    st = rt.new_state(128)
    with T.Recorder() as rec:
        rt.decode(5, st, trace=rec)
        st.length += 1
        rt.verify([7, 19, 23], [-1, 0, 0], st, trace=rec)
        rt.commit(st, [0, 2], trace=rec)
    assert rec.outside() == [], rec.outside()[:3]
    return f"{len(a)} digests equal (the engine's and the description's)"


def _fed(rt, prompt, cap=64):
    st = rt.new_state(cap)
    for t in prompt:
        rt.decode(t, st)
        st.length += 1
    return st


PROMPT = [5, 9, 31, 17, 22]


def test_the_row_pass_computes_nothing_outside_its_steps():
    rt = Runtime(toy.model(), "cpu", 64)
    a, b = _fed(rt, PROMPT), _fed(rt, PROMPT[:3])
    with T.Recorder() as rec:
        rt.decode(11, a, trace=rec)
        a.length += 1
        rt.verify([7, 11, 23, 44], [-1, 0, 1, 0], a, trace=rec)
        rt.commit(a, [0, 3], trace=rec)
        rt.verify_multi([([7, 8], [-1, 0], a), ([9, 10, 11], [-1, 0, 1], b)], trace=rec)
    bad = rec.outside()
    assert bad == [], [(e["name"], e["kind"]) for e in bad[:5]]
    steps = {e["step"] for e in rec.events if e["step"]}
    assert {"mix.gdn.core/block", "mix.gdn.commit", "residual.add.close/block", "head.outputs/block"} <= steps, steps
    return f"{len(rec.events)} events, none computing outside a step"


def _sections(st):
    return {k: v.clone() for k, v in st.sections().items()}


def test_the_matrix_state_commit_is_the_decode_steps():
    rt = Runtime(toy.model(), "cpu", 64)
    a, b = _fed(rt, PROMPT), _fed(rt, PROMPT)
    rt.verify([7, 11, 23, 44, 31], [-1, 0, 1, 0, 3], a)
    rt.commit(a, [0, 3, 4])
    for t in (7, 44, 31):
        rt.decode(t, b)
        b.length += 1
    assert a.length == b.length == len(PROMPT) + 3
    sa, sb = _sections(a), _sections(b)
    assert all(torch.equal(sa[k], sb[k]) for k in sa), [k for k in sa if not torch.equal(sa[k], sb[k])]
    la, lb = rt.decode(19, a)["logits"][0].clone(), rt.decode(19, b)["logits"][0].clone()
    assert torch.equal(la, lb)
    a.length += 1
    b.length += 1
    rt.verify([3, 4, 5, 6], [-1, 0, 1, 2], a)
    rt.commit(a, [0, 1])
    for t in (3, 4):
        rt.decode(t, b)
        b.length += 1
    sa, sb = _sections(a), _sections(b)
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    return "a moved path and a chain's first rows: the state of their decode steps"


def test_two_lanes_in_one_pass_are_each_lanes_own():
    rt = Runtime(toy.model(), "cpu", 64)
    a, b = _fed(rt, PROMPT), _fed(rt, PROMPT[:2])
    a2, b2 = _fed(rt, PROMPT), _fed(rt, PROMPT[:2])
    blocks = (([7, 11, 23, 44], [-1, 0, 1, 1]), ([5, 6, 47], [-1, 0, 1]))
    rbs = rt.verify_multi([(t, p, st) for (t, p), st in zip(blocks, (a, b))])
    joint = [rb["logits"][:len(t)].clone() for rb, (t, _) in zip(rbs, blocks)]
    for (t, p), st, want in zip(blocks, (a2, b2), joint):
        assert torch.equal(rt.verify(t, p, st)["logits"][:len(t)], want)
    rt.commit(a, [0, 1, 3])
    rt.commit(b, [0, 1])
    return "4 and 3 rows: each lane's lone rows"


def test_a_lane_at_a_time_inside_the_joint_pass():
    from engine.methods.formats.bf16 import Plain
    m = toy.model(layers=1, block_rows=16)
    small = (Plain(rows=toy.rowwise, rows_max=3),)
    for lin in (m.sites[1].op.gate_up, m.sites[1].op.down):
        lin.formats = small
    m.head.formats = small
    rt = Runtime(m, "cpu", 64)
    pl = rt.plans["block"]
    assert pl.sites[1].op.name == "lanes/mlp.dense/block" and pl.head.name == "lanes/head.outputs/block"
    a, b, a2, b2 = _fed(rt, PROMPT), _fed(rt, PROMPT[:2]), _fed(rt, PROMPT), _fed(rt, PROMPT[:2])
    blocks = (([7, 11], [-1, 0]), ([5, 6, 47], [-1, 0, 0]))
    with T.Recorder() as rec:
        rbs = rt.verify_multi([(t, p, st) for (t, p), st in zip(blocks, (a, b))], trace=rec)
    assert {"lanes/mlp.dense/block", "lanes/head.outputs/block"} <= {e["step"] for e in rec.events}
    assert rec.outside() == []
    for rb, (t, p), st in zip(rbs, blocks, (a2, b2)):
        want = rt.verify(t, p, st)["logits"][:len(t)].clone()
        assert torch.equal(rb["logits"][:len(t)], want)
        assert torch.equal(rb["next"][:len(t)], want.argmax(-1))
    return "2 and 3 rows with a G MLP and head: each lane's lone rows"


def test_what_the_runtime_refuses():
    rt = Runtime(toy.model(layers=1, block_rows=16), "cpu", 64)
    a = _fed(rt, PROMPT)
    cases = ((lambda: Runtime(toy.model(layers=1, block_rows=4), "cpu", 64).verify_multi(
                 [([1, 2, 3], [-1, 0, 1], _fed(rt, [1])), ([3, 4], [-1, 0], _fed(rt, [2]))]), "at most 4"),
             (lambda: rt.verify(list(range(4, 21)), list(range(-1, 16)), a), "16 at most"),
             (lambda: (rt.verify([1, 2, 3], [-1, 0, 0], a), rt.commit(a, [0, 2, 1])), "not a root path"))
    for fn, why in cases:
        try:
            fn()
        except ValueError as e:
            assert why in str(e), (why, str(e))
        else:
            raise AssertionError(why)
    assert rt.verify(list(range(4, 20)), list(range(-1, 15)), a)["logits"].shape[0] == 16


def test_no_parked_rows_without_an_op_that_parks():
    rt = Runtime(toy.model(), "cpu", 64)
    a = _fed(rt, PROMPT)
    rt.verify([7, 11, 23, 44], [-1, 0, 1, 0], a)
    rt.commit(a, [0, 3])
    assert rt.parkers == [] and not rt.parked(a) and a.parked == 0
    kept = _sections(a)
    with T.Recorder() as rec:
        rt.flush(a, trace=rec)
        rt.drop_parked(a, trace=rec)
    assert rec.events == [], rec.events[:3]
    now = _sections(a)
    assert all(torch.equal(kept[k], now[k]) for k in kept)
    return "parked False; flush and drop issue nothing"


def _tiles(rb) -> dict:
    return {k: v.shape[0] for k, v in rb["scratch"].items() if k.startswith("gdn.tiles.")}


def _held(rb) -> int:
    return sum(v.numel() * v.element_size() for v in rb["scratch"].values())


def test_scratch_tiles_by_the_walks_saved_slots():
    from engine.methods.passes import stage as S
    from engine.methods.passes.selfcheck import self_check
    from tools import fn_seq_kernels as SK
    rt = Runtime(toy.model(), "cpu", 128)
    assert rt.slotted and rt.model.block_rows == 32
    toks = [4 + (7 * i) % 56 for i in range(16)]
    base = _fed(rt, PROMPT)
    steps = []
    for t in toks:
        steps.append(rt.decode(t, base)["logits"][0].clone())
        base.length += 1
    st = _fed(rt, PROMPT)
    L, snap = st.length, st.clone()

    def back():
        st.restore(snap)
        st.length = L
    chain = toks + [4 + (5 * i) % 56 for i in range(16)]
    got = rt.verify(chain, list(range(-1, 31)), st)["logits"]
    rb = rt._rb[32]
    # the layers' tiles are one buffer of their shape (intra-call scratch), sized up front for every DFS tree of 32
    # rows: (32 - 1) // 2 = 15 saved tiles at most, 16 held
    assert rt.slots0 == 16 and len(_tiles(rb)) == 1 and set(_tiles(rb).values()) == {16} and rb["slots"] == 16, \
        _tiles(rb)
    assert all(torch.equal(got[i], steps[i]) for i in range(16)), "a chain's rows are the decode steps'"
    assert _held(rb) == S.scratch_bytes(rt.model.scratch(rt.max_len), 32, 16), "one tile buffer, as counted"
    tiles_ptr = {k: v.data_ptr() for k, v in rb["scratch"].items()}
    # each chain row's side leaf comes before its next chain row: rows 0, 2, .., 28 save their state (15 slots)
    tree, parents = [], []
    for k, t in enumerate(toks):
        tree += [t, 4 + (t + 1) % 56]
        parents += [2 * k - 2 if k else -1, 2 * k]
    assert len(tree) == 32 and SK.tree_ctl(parents)[1] == 15
    back()
    with T.Recorder() as rec:
        got = rt.verify(tree, parents, st, trace=rec)["logits"]
    assert rec.outside() == [], rec.outside()[:3]
    assert rt._rb[32] is rb and set(_tiles(rb).values()) == {16} and rb["slots"] == 16, _tiles(rb)
    assert {k: v.data_ptr() for k, v in rb["scratch"].items()} == tiles_ptr, "no tile grew: the same tensors"
    assert not rt._regrown
    assert all(torch.equal(got[2 * k], steps[k]) for k in range(16)), "the path rows are the decode steps'"
    back()
    got = rt.verify(chain, list(range(-1, 31)), st)["logits"]
    assert set(_tiles(rb).values()) == {16}
    assert all(torch.equal(got[i], steps[i]) for i in range(16))
    # a walk past the slab's tiles (never a DFS tree within 32 rows): the lane's slab grows, every view rebound
    rb5 = rt.row_buffers(5)
    rt.row_buffers(32, None, 20)
    assert rb["slots"] == rb5["slots"] == 20 and set(_tiles(rb).values()) == {20} == set(_tiles(rb5).values())
    assert rt._regrown == {("main",)}
    sc = Runtime(toy.model(layers=1), "cpu", 256)
    res = self_check(sc, PROMPT, log=None)
    assert res["ok"] and res["rows"] == 32, res
    widths = {k: _tiles(v) for k, v in sc._rb.items() if isinstance(k, int)}
    assert set(range(2, 33)) <= set(widths) and all(set(t.values()) == {16} for t in widths.values()), widths
    # every width of slot 0's lane views one slab: its tiles and its logits are one storage each
    ptrs = {v["scratch"][next(iter(_tiles(v)))].data_ptr() for k, v in sc._rb.items() if isinstance(k, int)}
    lptr = {v["logits"].untyped_storage().data_ptr() for k, v in sc._rb.items() if isinstance(k, int) and k > 1}
    assert len(ptrs) == 1 and len(lptr) == 1, (ptrs, lptr)
    return (f"32-row chain and a 15-slot tree on one 16-tile buffer; a 20-slot walk grows the lane; self-check at "
            f"{len(widths)} widths over one slab")


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
