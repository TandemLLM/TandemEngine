"""ENG-510 (R71a): the made-up Qwen-line family (tests/families/qline.py: library ops only, the CPU's host kernels) on
the passes, beyond the family suite's P1 script (tests/test_family_qline.py):

  1  the self-check passes at every width up to its widest block, its prompt fed by the prompt pass and by decode steps
  2  its prompt pass is its decode steps (every kernel X): a prompt cut into chunks of 1, 5 and 16 rows, in windows of
     3 chunks a pass and as a burst of three prompts, leaves the decode steps' logits, state and final rows
  3  two lanes in one pass are each lane's lone verify, and both commit kinds hold: a tree's moved path committed (the
     attention's rows moved down, the delta rule's state walked over the path, its window taken from the block) leaves
     its decode steps' state and their next logits
  4  every cache tier, through a test-side adapter that gives its runtime and its generic state the model interface
     the tiers drive (tests/test_cache_any_model.py's `Toy`): the snapshot round trip, a guest whose block lands late,
     a drafter's resume over the restored rows, a prewarm that yields between blocks (those scenarios unchanged); the
     resident prefix's resume, the disk tier after a restart and the session spill, plain and compressed (written here
     with the family's sections and names, where that file asserts the Toy's): each equal to a cold run
  5  its multi-token-prediction head is a description of its own, compiled by the same plan compiler for the row,
     block and chunk regimes: drafting one token a round from the main model's final rows, verified by the main model,
     gives plain greedy decoding's tokens

Run: python tests/test_qline.py
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import test_cache_any_model as TC  # noqa: E402  (its CPU environment comes first)
import torch  # noqa: E402

from engine import cache, spill  # noqa: E402
from engine.models.adapter import CostModel  # noqa: E402
from engine.methods.passes.selfcheck import self_check  # noqa: E402
from families import qline as Q  # noqa: E402

PROMPT = [5, 9, 31, 17, 22, 3, 40, 41, 12, 7, 53, 24, 30, 48, 60, 11, 2, 77, 90, 15]
_RT: dict = {}


def _rt(head: bool = False, max_len: int = 512):
    key = (head, max_len)
    if key not in _RT:
        _RT[key] = Q.runtime(_W(), max_len, head=head)
    return _RT[key]


_WS: list = []


def _W():
    if not _WS:
        _WS.append(Q.weights())
    return _WS[0]


def _same_state(a, b) -> list:
    return [k for k, t in a.sections().items() if not torch.equal(t, b.sections()[k])] + \
        [n for (n, t, ax), (_, u, _) in zip(a.views(), b.views())
         if not torch.equal(t.narrow(ax, 0, a.length), u.narrow(ax, 0, b.length))]


def _decoded(rt, prompt, cap=256):
    st = rt.new_state(cap)
    lg, rows = None, []
    for t in prompt:
        rb = rt.decode(t, st)
        lg = rb["logits"][0].clone()
        rows.append(rb["hidden"][0].clone())
        st.length += 1
    return st, lg, torch.stack(rows)


def test_the_self_check_at_every_width():
    rt = _rt()
    out = []
    for feed in (None, "decode"):
        res = self_check(rt, PROMPT[:12], feed=feed, log=None)
        assert res["ok"], (feed, res)
        assert sorted(w for c, w in res["cases"] if c == "chain") == list(range(2, rt.model.block_rows + 1))
        out.append(f"{len(res['cases'])} cases ({'decode steps' if feed else 'the prompt pass'})")
    return "; ".join(out)


def test_the_prompt_pass_is_the_decode_steps():
    rt = _rt()
    assert rt.prefill_joint_ok, "its chunk products run once over every part"
    ref, ref_lg, ref_h = _decoded(rt, PROMPT)
    n = 0
    for chunk, window in ((1, 1), (5, 1), (16, 1), (5, 3)):
        st = rt.new_state(256)
        lg = rt.prompt(st, PROMPT, chunk=chunk, window=window)
        assert torch.equal(lg[0], ref_lg) and not _same_state(st, ref) and torch.equal(st.hidden, ref_h), (chunk, window)
        n += 1
    states = [rt.new_state(256) for _ in range(3)]
    prompts = (PROMPT, PROMPT[:7], PROMPT[4:15])
    outs = rt.prompts(list(zip(states, prompts)), chunk=5)
    for p, st, lg in zip(prompts, states, outs):
        r, r_lg, r_h = _decoded(rt, p)
        assert torch.equal(lg[0], r_lg) and not _same_state(st, r) and torch.equal(st.hidden, r_h)
    return f"{n} cuts and windows and a burst of 3: the decode steps' bits"


def test_two_lanes_and_both_commit_kinds():
    rt = _rt()
    a, _, _ = _decoded(rt, PROMPT[:10])
    b, _, _ = _decoded(rt, PROMPT[:6])
    a2, _, _ = _decoded(rt, PROMPT[:10])
    b2, _, _ = _decoded(rt, PROMPT[:6])
    blocks = (([7, 11, 23, 44, 31], [-1, 0, 1, 0, 3]), ([5, 6, 47], [-1, 0, 0]))
    rbs = rt.verify_multi([(t, p, st) for (t, p), st in zip(blocks, (a, b))])
    for rb, (t, p), st in zip(rbs, blocks, (a2, b2)):
        assert torch.equal(rb["logits"][:len(t)], rt.verify(t, p, st)["logits"][:len(t)])
    rt.commit(a, [0, 3, 4])
    ref, _, _ = _decoded(rt, PROMPT[:10] + [7, 44, 31])
    assert a.length == ref.length and not _same_state(a, ref), _same_state(a, ref)
    assert torch.equal(rt.decode(19, a)["logits"][0].clone(), rt.decode(19, ref)["logits"][0].clone())
    return "a joint pass of 5 and 3 rows; a moved path's commit: the decode steps' state and next logits"


# ------------------------------------------------------------------ the tiers, through the model interface they drive
class QToy:
    """tests/test_cache_any_model.py's `Toy` interface over the family's runtime and its generic state."""

    def __init__(self, max_len: int = 512, wide: int = 0):
        self.rt = _rt(max_len=512)
        self.st = self.rt.new_state(max_len)
        self.kv = types.SimpleNamespace(length=0, max_len=max_len, pages=None)
        self.cfg = types.SimpleNamespace(vocab_size=Q.CFG.vocab)
        self.hidden_post_norm = None
        # the views those scenarios read by the Toy's names: a late-landing block writes `va` ([heads, rows, dim]);
        # a drafter's resume reads `vb` (rows first): the attention layer's keys
        self.va = self.st[f"k.{Q.CFG.layers.index('attn')}"]
        self.vb = self.va.transpose(0, 1)

    def cache_state(self):
        return self.st

    def cost(self) -> CostModel:
        sec = sum(t.numel() * t.element_size() for t in self.st.sections().values())
        row = sum(t.numel() // t.shape[ax] * t.element_size() for _, t, ax in self.st.views())
        return CostModel(section_bytes=sec, view_bytes_per_token=row, parts={"recurrent": sec})

    def settle(self):
        pass

    def discard_pending(self):
        pass

    def trim_pending(self, n):
        return n == self.kv.length

    def resume_at(self, n):
        self.kv.length = n
        self.st.length = n

    def reset(self):
        self.st.reset_inplace()
        self.kv.length = 0

    def window_ok(self, i):
        return False

    @torch.no_grad()
    def forward(self, ids, start, last_only=True):
        assert start == self.kv.length
        self.st.length = start
        lg = self.rt.prompt(self.st, ids.view(-1).tolist())
        self.kv.length = self.st.length
        self.hidden_post_norm = self.st.hidden.unsqueeze(0)
        return lg.view(1, 1, -1)


UNCHANGED = ("test_a_snapshot_round_trips_every_section_and_view",
             "test_a_guest_whose_last_block_lands_late_leaves_the_resident_rows_intact",
             "test_a_drafter_resumes_over_committed_rows_and_again_over_the_restored_ones",
             "test_a_prewarm_yields_between_blocks_and_keeps_what_it_did_not_finish")


def test_the_tier_scenarios_on_the_family():
    import traceback
    base = TC.Toy
    TC.Toy = QToy
    bad = []
    try:
        for name in UNCHANGED:
            try:
                getattr(TC, name)()
            except Exception:                                       # noqa: BLE001
                bad.append((name, traceback.format_exc(limit=3)))
    finally:
        TC.Toy = base
    assert not bad, "\n".join(f"{n}:\n{t}" for n, t in bad)
    return f"{len(UNCHANGED)} scenarios of tests/test_cache_any_model.py on the family's runtime and state"


def test_the_resident_prefix_resumes():
    """tests/test_cache_any_model.py's resident scenario with the family's sections (the Toy has two)."""
    eng, res = QToy(), cache.ResidentPrefix(TC.BIG, TC.CH, stash_bytes=TC.BIG)
    turn1 = TC.tokens(100, seed=3)
    cache.prefill(eng, None, turn1, "cpu", chunk=TC.CH, resident=res)
    n = len(eng.st.sections())
    assert sorted(res.anchors)[-1] == 96 and len(res.anchors[96]) == n, (sorted(res.anchors), n)
    turn2 = turn1 + TC.tokens(30, seed=4)
    lg, reused, _ = cache.prefill(eng, None, turn2, "cpu", chunk=TC.CH, resident=res)
    assert reused == 96, reused
    ref = QToy()
    ref_lg, _, _ = cache.prefill(ref, None, turn2, "cpu", chunk=TC.CH)
    TC._same(eng, ref, len(turn2), lg, ref_lg)
    return f"anchors of {n} sections on the grid; turn 2 resumed at 96, equal to a cold run"


def test_the_disk_tier_after_a_restart():
    ids = TC.tokens(150, seed=5)
    names = list(QToy().st.sections())
    with tempfile.TemporaryDirectory() as d:
        t = TC._tier(d)
        cache.prefill(QToy(), None, ids, "cpu", chunk=TC.CH, disk=t)
        assert t.flush()
        t.close()
        anc = os.listdir(os.path.join(d, "anchors"))
        meta = t._read_header(os.path.join(d, "anchors", anc[0]), "anchor")
        stored = [s["name"] for s in meta["sections"]]
        assert meta["format"] == 2 and stored[:len(names)] == names and stored[-1] == "chain", stored
        t2 = TC._tier(d)
        prompt = ids + TC.tokens(20, seed=6)
        eng, info = QToy(), {}
        lg, reused, _ = cache.prefill(eng, None, prompt, "cpu", chunk=TC.CH, disk=t2, info=info)
        assert (info.get("kind"), reused) == ("disk", 144), (info, reused)
        ref = QToy()
        ref_lg, _, _ = cache.prefill(ref, None, prompt, "cpu", chunk=TC.CH)
        TC._same(eng, ref, len(prompt), lg, ref_lg)
        t2.close()
    return f"format 2 under {len(names)} section names; restored after a restart, equal to a cold run"


def test_the_session_spill():
    out = []
    for codec in ("off", "zstd"):
        d = tempfile.mkdtemp(prefix="qline-spill-")
        try:
            t = TC._tier(d)
            sp = spill.SessionSpill(os.path.join(d, "sessions"), chunk=TC.CH, fingerprint="qline", tier=t,
                                    settings={"budget_gb": 1.0, "min_tokens": 64, "drain_min_tokens": TC.CH,
                                              "codec": codec},
                                    free_bytes=lambda p: 10 ** 15, floor_bytes=0).open()
            eng, res = QToy(), cache.ResidentPrefix(TC.BIG, TC.CH, stash_bytes=TC.BIG, end=True)
            ids = TC.tokens(130, seed=7)
            cache.prefill(eng, None, ids, "cpu", chunk=TC.CH, resident=res)
            ref = QToy()
            cache.prefill(ref, None, ids, "cpu", chunk=TC.CH)
            info = sp.save_resident(res, eng, None, "evict")
            assert info is not None, sp.stats
            res.clear()
            for _, v, _ in eng.cache_state().views():
                v.zero_()
            assert sp.restore(res, eng, None, sp.entries[info["eid"]]) is not None, sp.stats
            for (_, a, ax), (_, b, _) in zip(eng.cache_state().views(), ref.cache_state().views()):
                assert torch.equal(a.narrow(ax, 0, 130), b.narrow(ax, 0, 130))
            t.close()
            out.append(codec)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    return f"the rows back in place, bit for bit (codec {', '.join(out)})"


# ------------------------------------------------------------------ the draft head
def test_the_mtp_head_drafts_what_greedy_decoding_gives():
    from engine.methods.passes import plan as P
    rt, head = _rt(), _rt(head=True)
    for regime in ("row", "block", "chunk"):
        P.compile(head.model, regime)
    steps = 12
    # plain greedy decoding
    st, lg, _ = _decoded(rt, PROMPT[:10])
    want = []
    t = int(lg.argmax())
    for _ in range(steps):
        want.append(t)
        out = rt.decode(t, st)["logits"][0].clone()
        st.length += 1
        t = int(out.argmax())
    # drafting one token a round: the head reads (token i + 1, the main model's final row at i)
    st = rt.new_state(256)
    hs = []
    for tok in PROMPT[:10]:
        rb = rt.decode(tok, st)
        hs.append(rb["hidden"][0:1].clone())
        lg = rb["logits"][0].clone()
        st.length += 1
    hd = head.new_state(256)
    for tok, h in zip(PROMPT[1:10], hs[:-1]):
        head.decode(tok, hd, inputs={"hidden": h})
        hd.length += 1
    got, acc, last = [], 0, hs[-1]
    t = int(lg.argmax())
    while len(got) < steps:
        d = int(head.decode(t, hd, inputs={"hidden": last})["logits"][0].argmax())
        hd.length += 1
        rb = rt.verify([t, d], [-1, 0], st)
        rows, hid = rb["logits"][:2].clone(), rb["hidden"][:2].clone()
        a = int(rows[0].argmax())
        got.append(t)
        if a == d and len(got) < steps:
            rt.commit(st, [0, 1])
            got.append(d)
            acc += 1
            head.decode(d, hd, inputs={"hidden": hid[0:1]})
            hd.length += 1
            t, last = int(rows[1].argmax()), hid[1:2]
        else:
            rt.commit(st, [0])
            t, last = a, hid[0:1]
    assert got[:steps] == want, (got, want)
    return f"{steps} tokens equal to greedy decoding, {acc} drafts accepted"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
