"""ENG-607 round 4 D4a-G: the caches keep the grid (`Capabilities.grid_only`, engine/cache.py
`ResidentPrefix(grid_only=True)`, `StateStore.session_ok`, engine/spill.py `Entry.offer(grid_only=True)`, server/app.py
`_grid_family`).

On a family whose prompt pass gives other bits for other cuts of a call's rows, a resume is exact only at a line of the
prompt's grid from a state a grid read wrote. The CPU's host kernels are cut-invariant, so the model here is a stand-in:
`Cut`, the generic serving object over the made-up family (tests/test_serving_generic.py, chunk 16), whose every call
adds `STEP` times its row count to the logits, to the rows it wrote and to the recurrent state. A decode step's row
and an off-grid tail then differ from the cold read's rows, as on the device.

  G1  flag off: after decode steps the next turn resumes at the end and differs from a cold read (the red, on the
      Mac); its forward calls are the list recorded on b2125419 before the package (CALLS_OFF), and its logits, rows
      and state equal a replay of that list on a fresh object in the same process; a replay that cuts turn 2 elsewhere
      differs. Host-free: the bits are a value of one host's CPU build, so the old lines across a diff are an A/B on one
      host (`_off_rows`' digest and calls on the base and on the sha under test), never a constant in this file
                                                     test_flag_off_resumes_at_the_end_and_differs_from_cold
  G2  flag on: `keep_end` and `keep_prompt_end` keep nothing ("grid"); no end, no prompt end, no taint; the server's
      session snapshot is refused and counted; the next turn resumes in place at the last grid line, its logits, every
      row and the state equal to a cold read's     test_flag_on_resumes_at_the_last_grid_line_and_equals_cold
  G3  a "session" put on a store with `session_ok` False is refused and counted; a "prefix" put is kept
                                                     test_a_session_put_is_refused
  G4  an entry spilled with the flag off (an end, a `taint`, an anchor above it), restored under the flag: the end
      refused (`end_inexact_refused` 1), the resume at or below `taint`, equal to a cold read
                                                     test_a_spilled_entry_written_before_resumes_at_or_below_its_taint
  G5  a guest is not promoted (no end would be kept); the resident rows are back for its conversation, equal to cold
                                                     test_a_guest_is_not_promoted_and_the_resident_rows_are_back
  G6  a side slot keeps no carry: `_side_keep_end` returns "grid", and a slot with a prefix carries nothing either
                                                     test_a_side_slot_keeps_no_carry
  G7  `_resumes_here` on a grid prefix: the rows hold the last prompt; a prefix without the flag as before
                                                     test_resumes_here_on_a_grid_prefix

Run: python tests/test_grid_only.py
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import torch  # noqa: E402

import test_serving_generic as G  # noqa: E402  (the made-up family, its object, the CPU environment)
from engine import cache, disk_cache, spill  # noqa: E402
from engine.methods.serving.serving import Serving  # noqa: E402
from engine.models.adapter import Capabilities  # noqa: E402

CH = 16
BIG = 1 << 30
V = G.V
#: G1's flag-off forward calls (start, rows, prompt flag) on b2125419, before the package (`_off_rows`): turn 1 cut at
#: the grid from 0, five decode steps, turn 2 from the kept end. The bits are pinned against a replay of this list in
#: the same process (`_replay`), not as a digest: a digest of them is a value of one host's CPU build
CALLS_OFF = ((0, 16, False), (16, 16, False), (32, 13, False),
             (45, 1, False), (46, 1, False), (47, 1, False), (48, 1, False), (49, 1, False),
             (50, 8, False))


def _caps(grid: bool) -> Capabilities:
    return Capabilities(caches=True, side_slots=True, anchor_grid=CH, shadow=False, joint_verify=False,
                        side_lane=False, joint_plain=False, conductor={"notes": False},
                        **({"grid_only": True} if grid else {}))


class Cut(Serving):
    """The object over the made-up family whose bits depend on how a call's rows are cut: every call (a prompt chunk,
    a decode step) adds `STEP` x its row count to its logits, to every row it wrote in every view and to every
    floating section. `grid`: the family's capabilities carry `grid_only` (what the server reads)."""

    STEP = 2.0 ** -6

    def __init__(self, grid: bool = False, max_len: int = 512):
        fam = G.family(caps=_caps(grid)) if grid else G.FAMILY
        super().__init__(G._rt(max_len=512), max_len, fam, G.CFG)

    def forward(self, ids, start: int, last_only: bool = True, prompt: bool = False) -> torch.Tensor:
        n = int((ids if torch.is_tensor(ids) else torch.tensor(ids)).numel())
        self.__dict__.setdefault("calls", []).append((int(start), n, bool(prompt)))     # G1's call log
        lg = super().forward(ids, start, last_only, prompt)
        m = self.STEP * n
        st = self.cache_state()
        for _, t, ax in st.views():
            if t.is_floating_point():
                t.narrow(ax, int(start), n).add_(m)
        for t in st.sections().values():
            if t.is_floating_point():
                t.add_(m)
        return lg + m


def tokens(n: int, seed: int) -> list:
    return [(37 * i + 11 * seed + 5) % (V - 1) + 1 for i in range(n)]


def _top(lg) -> int:
    return int(lg.reshape(-1, lg.shape[-1])[-1].argmax())


def _answer(eng, lg, n0: int, steps: int = 5) -> list:
    """Greedy decode steps from the prompt's logits: the answer's tokens, the last decided and not forwarded."""
    out, pos = [_top(lg)], n0
    for _ in range(steps):
        lg = eng.forward(torch.tensor([out[-1]]), start=pos)
        pos += 1
        out.append(_top(lg))
    assert eng.kv.length == n0 + len(out) - 1
    return out


def _cold(ids):
    ref = Cut()
    lg, _, _ = cache.prefill(ref, None, list(ids), "cpu", chunk=CH)
    return ref, lg


def _next(eng, res, ids, store=None, session="A"):
    info: dict = {}
    lg, reused, _ = cache.prefill(eng, None, list(ids), "cpu", chunk=CH, resident=res, conv_id=session, store=store,
                                  checkpoint=store is not None, info=info)
    return lg, info.get("kind"), int(reused), info


def _rows(eng, n: int) -> list:
    """The engine's state: every section and held buffer, then every view's rows [0, n)."""
    st = eng.cache_state()
    out = [t.clone() for t in st.sections().values()] + [t.clone() for t in st.held().values()]
    return out + [t.narrow(ax, 0, n).clone() for _, t, ax in st.views()]


def _equal(a: list, b: list) -> bool:
    return len(a) == len(b) and all(x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y)
                                    for x, y in zip(a, b))


class _pend:
    """The resident prefix keeps the last prompt's end (SPD-215), as the served default may set it."""

    def __enter__(self):
        self.keep, cache.PROMPT_END = cache.PROMPT_END, True
        return self

    def __exit__(self, *exc):
        cache.PROMPT_END = self.keep
        return False


def _remember(eng, res, ctx, n_prompt: int, store=None, session="A") -> None:
    """server/app.py `_remember_turn` after a turn on this engine and prefix."""
    from server import app
    keep = dict(app.STATE)
    app.STATE.clear()
    app.STATE.update(engine=eng, drafter=None, resident=res, state_store=store, session_cache=store is not None,
                     last_ctx=list(ctx), last_prompt_n=n_prompt, hidden_spans=[], suffix_store=None, verbose=False)
    try:
        app._remember_turn(list(ctx[:n_prompt]), list(ctx[n_prompt:]), session)
    finally:
        app.STATE.clear()
        app.STATE.update(keep)


P1 = tokens(45, 1)            # 2 grid lines (16, 32) and a 13-row tail
NEW = tokens(7, 2)


def _off_rows() -> tuple:
    """G1's sequence on a prefix without the flag (the call every other family makes): turn 1 read through the caches,
    5 decode steps, the turn remembered (its end kept), turn 2 resumed. (the rows the digest covers, the resume's
    kind and rows, turn 2's ids, the engine's forward calls, the prefix)."""
    with _pend():
        eng, res = Cut(), cache.ResidentPrefix(BIG, CH, stash_bytes=BIG, end=True)
        lg, _, _ = cache.prefill(eng, None, P1, "cpu", chunk=CH, resident=res, conv_id="A")
        ctx = P1 + _answer(eng, lg, len(P1))
        _remember(eng, res, ctx, len(P1))
        p2 = ctx + NEW
        lg2, kind, reused, _ = _next(eng, res, p2)
    return [lg2.float()] + _rows(eng, len(p2)), kind, reused, p2, tuple(eng.calls), res


def _replay(ids, calls) -> tuple:
    """`calls` on a fresh `Cut` with no cache object, each on `ids[start:start + rows]`: (its last logits and its rows
    as `_off_rows` gives them, its forward calls)."""
    eng = Cut()
    for s, n, prompt in calls:
        lg = eng.forward(torch.tensor(ids[s:s + n], dtype=torch.long), start=s, last_only=True, prompt=prompt)
    return [lg.float()] + _rows(eng, len(ids)), tuple(eng.calls)


# ------------------------------------------------------------------ G1
def test_flag_off_resumes_at_the_end_and_differs_from_cold():
    rows, kind, reused, p2, calls, res = _off_rows()
    e = len(P1) + 5
    assert kind == "end" and reused == e, (kind, reused)
    assert res.end is not None and res.end["at"] == e, res.end
    assert res.taint == len(P1) and res.stats["end_kept"] == 1, (res.taint, res.stats)
    ref, ref_lg = _cold(p2)
    assert not torch.equal(rows[0], ref_lg.float()), "the stand-in's end resume equals the cold read"
    # the cuts: grid from 0, the decode steps, turn 2 from the end
    assert calls == CALLS_OFF, f"the flag-off calls moved: {calls}"
    # the bits: the same calls on a fresh object, same process; the kept end, its restore and the remember step put
    # nothing between the calls
    again, again_calls = _replay(p2, CALLS_OFF)
    assert again_calls == CALLS_OFF, again_calls
    assert _equal(rows, again), "the flag-off logits, rows or state differ from a replay of its calls"
    # the negatives: a flag-off path that takes turn 2 at the grid line 48, reads the end again or adds a call makes
    # another list; turn 2 in another cut gives other bits (a plain object holds 50 rows and takes no call at 48
    # without a restore, so the replay cuts turn 2 at 50 and 51)
    pr = CALLS_OFF[-1][2]
    assert CALLS_OFF[:-1] + ((48, 10, pr),) != CALLS_OFF
    split = CALLS_OFF[:-1] + ((50, 1, pr), (51, 7, pr))
    other, other_calls = _replay(p2, split)
    assert other_calls == split and other_calls != CALLS_OFF, other_calls
    assert not _equal(rows, other), "a replay that cuts turn 2 elsewhere equals the end resume"
    return (f"resumed at the end ({reused} rows), unequal to cold; {len(calls)} calls as CALLS_OFF, equal to their "
            f"replay, unequal to a replay in another cut; digest {G.digest(rows)[:16]}")


# ------------------------------------------------------------------ G2
def test_flag_on_resumes_at_the_last_grid_line_and_equals_cold():
    with _pend():
        store = cache.StateStore(BIG, chunk=CH)
        store.session_ok = False                  # as the server builds it for such a family
        eng, res = Cut(grid=True), cache.ResidentPrefix(BIG, CH, stash_bytes=BIG, end=True, grid_only=True)
        assert res.report().get("grid_only") is True and res.stats["end_grid"] == 0
        lg, _, _ = cache.prefill(eng, None, P1, "cpu", chunk=CH, resident=res, conv_id="A")
        assert res.pend is None and res._pend_bufs is None, res.pend
        assert res.keep_prompt_end(eng, None, P1, len(P1)) == "grid"
        ctx = P1 + _answer(eng, lg, len(P1))
        _remember(eng, res, ctx, len(P1), store=store)
        assert res.end is None and res.pend is None and res._pend_bufs is None and res._end_bufs is None
        assert res.taint is None and res.stats["end_grid"] == 1 and res.stats["end_kept"] == 0, res.stats
        assert store.stats.get("session_refused") == 1 and not store._d, store.stats
        assert res.keep_end(eng, None, ctx, len(P1)) == "grid" and res.taint is None
        assert res.valid == len(P1) and res.last_n == len(P1)
        p2 = ctx + NEW
        lg2, kind, reused, _ = _next(eng, res, p2)
    assert kind == "resident" and reused == (len(P1) // CH) * CH, (kind, reused)
    ref, ref_lg = _cold(p2)
    assert torch.equal(lg2, ref_lg), "turn 2's logits differ from the cold read's"
    assert _equal(_rows(eng, len(p2)), _rows(ref, len(p2))), "turn 2's rows or state differ from the cold read's"
    return f"keep_end and keep_prompt_end 'grid', session refused; turn 2 resumed at {reused}, equal to cold"


# ------------------------------------------------------------------ G3
def test_a_session_put_is_refused():
    eng = Cut()
    cache.prefill(eng, None, P1, "cpu", chunk=CH)
    store = cache.StateStore(BIG, chunk=CH)
    store.session_ok = False
    store.put(P1, cache.capture(eng), "A", kind="session")
    assert store.stats.get("session_refused") == 1 and store.stats["puts"] == 0 and not store._d, store.stats
    store.put(P1, cache.capture(eng), "A", kind="prefix")
    assert store.stats["puts"] == 1 and len(store._d) == 1, store.stats
    assert cache.StateStore(BIG, chunk=CH).session_ok is True
    return "a session put refused and counted, a prefix put kept; on by default"


# ------------------------------------------------------------------ G4
def _tier(d):
    from disk_tier_util import waiting
    return waiting(disk_cache.DiskTier(d, chunk=CH, fingerprint="cut", settings={"admit_after": 1, "budget_gb": 1},
                                       free_bytes=lambda p: 10 ** 15, head_anchors=2, min_tokens=CH).open())


def test_a_spilled_entry_written_before_resumes_at_or_below_its_taint():
    d = tempfile.mkdtemp(prefix="grid-spill-")
    try:
        with _pend():
            t = _tier(d)
            sp = spill.SessionSpill(os.path.join(d, "sessions"), chunk=CH, fingerprint="cut", tier=t,
                                    settings={"budget_gb": 1.0, "min_tokens": 32, "drain_min_tokens": CH,
                                              "codec": "off"},
                                    free_bytes=lambda p: 10 ** 15, floor_bytes=0).open()
            # written with the flag off: turn 1's end kept (taint at the prompt's end), turn 2 resumed there and read
            # past the grid line 64 (an anchor above taint), its own end kept
            eng, res = Cut(), cache.ResidentPrefix(BIG, CH, stash_bytes=BIG, end=True)
            lg, _, _ = cache.prefill(eng, None, P1, "cpu", chunk=CH, resident=res, conv_id="A")
            ctx = P1 + _answer(eng, lg, len(P1))
            assert res.keep_end(eng, None, ctx, len(P1)) == "kept" and res.taint == len(P1)
            p2 = ctx + tokens(30, 3)
            lg, kind, _, _ = _next(eng, res, p2)
            assert kind == "end", kind
            ctx2 = p2 + _answer(eng, lg, len(p2))
            assert res.keep_end(eng, None, ctx2, len(p2)) == "kept"
            assert res.taint == len(P1) and max(res.anchors) > res.taint, (res.taint, sorted(res.anchors))
            info = sp.save_resident(res, eng, None, "evict")
            assert info is not None, sp.stats
            entry = sp.entries[info["eid"]]
            assert entry.man.get("end") is not None and not entry.man["end"].get("exact")
            assert entry.man.get("taint") == len(P1) and max(entry.man["anchors"]) > len(P1), entry.man["anchors"]
            p3 = ctx2 + tokens(5, 4)
            lim = (len(P1) // CH) * CH
            assert entry.offer(p3, len(p3) - 1) == int(entry.man["end"]["at"])        # as before, without the flag
            assert entry.offer(p3, len(p3) - 1, exact_only=True, grid_only=True) == lim
            # read back under the flag, on a fresh engine
            e2 = Cut(grid=True)
            r2 = cache.ResidentPrefix(BIG, CH, stash_bytes=BIG, end=True, grid_only=True)
            r2.spiller = sp
            sp.read_bps = 1e15                   # the price check is not this test's
            lg3, kind3, reused3, inf = _next(e2, r2, p3)
            assert inf.get("spill"), (inf, sp.stats)
            assert r2.stats["end_inexact_refused"] == 1 and r2.end is None, r2.stats
            assert kind3 == "resident" and reused3 <= len(P1) and reused3 == lim, (kind3, reused3)
            assert r2.taint is None
            ref, ref_lg = _cold(p3)
            assert torch.equal(lg3, ref_lg), "the resume after the restore differs from the cold read"
            assert _equal(_rows(e2, len(p3)), _rows(ref, len(p3)))
            t.close()
    finally:
        shutil.rmtree(d, ignore_errors=True)
    return (f"the entry's end refused, its anchors above taint {len(P1)} not taken: resumed at {reused3}, "
            f"equal to cold")


# ------------------------------------------------------------------ G5
def test_a_guest_is_not_promoted_and_the_resident_rows_are_back():
    with _pend():
        eng = Cut(grid=True)
        res = cache.ResidentPrefix(BIG, CH, stash_bytes=BIG, end=True, guest_frac=1.0, grid_only=True)
        a1 = tokens(100, 5)
        cache.prefill(eng, None, a1, "cpu", chunk=CH, resident=res, conv_id="A")
        guest = tokens(20, 9)
        lg, kind, _, _ = _next(eng, res, guest, session="B")
        assert res._stash is not None, "the guest's rows were not stashed"
        gctx = guest + _answer(eng, lg, len(guest), steps=3)
        assert not res.promote_guest(eng, None, gctx, len(guest), "B")
        assert res.stats["guest_end_unkept"] == 1 and res.stats["guests_promoted"] == 0, res.stats
        assert res.keep_end(eng, None, gctx, len(guest)) == "guest"
        a2 = a1 + tokens(30, 6)
        lg2, kind2, reused2, _ = _next(eng, res, a2)
    assert kind2 == "resident" and reused2 == 96, (kind2, reused2)
    ref, ref_lg = _cold(a2)
    assert torch.equal(lg2, ref_lg) and _equal(_rows(eng, len(a2)), _rows(ref, len(a2)))
    return "the guest not promoted; A's next turn resumed at 96 in place, equal to cold"


# ------------------------------------------------------------------ G6
def test_a_side_slot_keeps_no_carry():
    from server import app
    from server import slots as slots_mod
    keep = dict(app.STATE)
    slot = slots_mod.Slot(1, 512, values={k: None for k in slots_mod.OVERLAY})
    try:
        with _pend():
            # no prefix on the slot
            eng = Cut(grid=True)
            prompt = tokens(40, 7)
            lg, _, _ = cache.prefill(eng, None, prompt, "cpu", chunk=CH)
            ctx = prompt + _answer(eng, lg, len(prompt))
            app.STATE.clear()
            app.STATE.update(engine=Cut(grid=True), drafter=None, resident=None, state_store=None,
                             session_cache=False, suffix_store=None, verbose=False, prefix_chunk=CH)
            slot.values.update(engine=eng, drafter=None, resident=None, last_ctx=list(ctx), last_prompt_n=40,
                               hidden_spans=[])
            slots_mod.bind(slot)
            slot.carry = {"stale": True}
            assert app._side_keep_end(list(ctx), [], [], "A") == "grid" and slot.carry is None
            slot.carry = {"stale": True}
            app._remember_turn(list(ctx[:40]), list(ctx[40:]), "A")
            assert slot.carry is None, slot.carry
            # a prefix on the slot: no end, so no carry
            res = cache.ResidentPrefix(BIG, CH, stash_bytes=BIG, end=True, grid_only=True)
            e2 = Cut(grid=True)
            lg, _, _ = cache.prefill(e2, None, prompt, "cpu", chunk=CH, resident=res, conv_id="A")
            ctx2 = prompt + _answer(e2, lg, len(prompt))
            slot.values.update(engine=e2, drafter=None, resident=res, last_ctx=list(ctx2), last_prompt_n=40,
                               hidden_spans=[])
            slot.carry = {"stale": True}
            app._remember_turn(list(ctx2[:40]), list(ctx2[40:]), "A")
            assert slot.carry is None and res.end is None and res.stats["end_grid"] == 1, (slot.carry, res.stats)
            assert res.stats["side_carries"] == 0
    finally:
        slots_mod.bind(None)
        app.STATE.clear()
        app.STATE.update(keep)
    return "_side_keep_end 'grid', no carry; a slot with a prefix keeps no end and carries nothing"


# ------------------------------------------------------------------ G7
def test_resumes_here_on_a_grid_prefix():
    from server import app
    with _pend():
        eng = Cut(grid=True)
        res = cache.ResidentPrefix(BIG, CH, stash_bytes=BIG, end=True, grid_only=True)
        assert not app._resumes_here(res)                          # nothing in place
        cache.prefill(eng, None, P1, "cpu", chunk=CH, resident=res, conv_id="A")
        assert res.end is None and app._resumes_here(res), (res.last_n, res.valid)
        res.last_n = res.valid + 1
        assert not app._resumes_here(res)
        # without the flag: an end, or nothing (no end_reread, no end)
        e2, r2 = Cut(), cache.ResidentPrefix(BIG, CH, stash_bytes=BIG, end=True)
        lg, _, _ = cache.prefill(e2, None, P1, "cpu", chunk=CH, resident=r2, conv_id="A")
        assert not app._resumes_here(r2)
        ctx = P1 + _answer(e2, lg, len(P1))
        assert r2.keep_end(e2, None, ctx, len(P1)) == "kept" and app._resumes_here(r2)
    return "a grid prefix resumes here while its rows hold the last prompt; without the flag, at a kept end as before"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
