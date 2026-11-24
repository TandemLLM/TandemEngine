"""ENG-506 (R30): the generic prompt pass (engine/methods/passes/runtime.py `prompt`, `prompts`, `chunks`) on the CPU.

  1  P1 on LFM2.5's tiny model (its kernels in the Triton interpreter): its description run by the runtime, both
     prompts through the prompt pass, gives every digest its engine gives, at the engine's chunk (one chunk) and at a
     chunk of 5 rows on both sides (prompts of three and two chunks); every chunk's final rows (`st.hidden`) are the
     engine's `prompt_hidden`; its chunk plan is not joint (its products
     are G past its row kernels' 32 rows, and a pass of 8 chunks may hold more), so a window or a burst runs a chunk
     a pass
  2  a model of row-wise kernels (tests/families/toy.py: R and X at every row count): a prompt cut into chunks of 1, 3,
     5 and 14 rows, a chunk a pass and in windows of 2 and 3 chunks a pass (one pass each, layer-major), leaves its
     decode steps' bits: the last logits, the state, every row's final rows
  2b with the MLP G past 3 rows (a library GEMM), its step runs a part at a time inside a window's and a burst's pass
     ("lanes/mlp.dense/chunk") while the rest runs once: a window and a burst leave a chunk a pass's bits
  3  the joint prefill: a burst of three prompts in lockstep chunks (one pass a round) leaves each prompt's own bits;
     more prompts than a pass takes run in groups; a pass of more chunks than the plan's width is refused
  4  the yield: a prompt that gives the turn after every site to another lane (its decode step, a verify block and its
     commit, a third lane's prompt) leaves the bits of one that never yields; the hook ran after every site
  5  D49: a window, a burst and a one-chunk prompt issue no tensor operation outside a step
  6  a seam that is not block-invariant and R (a residual whose close claims G): the plans run the whole forward a lane
     at a time and none is joint; a joint block pass and a two-prompt chunk pass still leave each lane's own bits
  7  sub-batches: a site's MLP in sub-batches of 3 rows gives the whole chunk's bits (an R op) and is in the digest; a
     stateful op's sub-batches are refused; the block plan has none

Run: python tests/test_passes_prompt.py
"""

from __future__ import annotations

import dataclasses
import os
import sys
import unittest

os.environ.setdefault("TRITON_INTERPRET", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from engine.methods.ops.base import Props  # noqa: E402
from engine.methods.ops.residual_add import ResidualAdd  # noqa: E402
from engine.methods.passes import trace as T  # noqa: E402
from engine.methods.passes.runtime import Runtime  # noqa: E402
from families import toy  # noqa: E402

PROMPT = [5, 9, 31, 17, 22, 3, 40, 41, 12, 7, 53, 24, 30, 48]


def _same_state(a, b) -> list:
    return [k for k, t in a.sections().items() if not torch.equal(t, b.sections()[k])] + \
        [n for (n, t, ax), (_, u, _) in zip(a.views(), b.views())
         if not torch.equal(t.narrow(ax, 0, a.length), u.narrow(ax, 0, b.length))]


def _decoded(rt, prompt, cap=96):
    """The prompt as decode steps: the state, the last logits, every row's final normed rows."""
    st = rt.new_state(cap)
    lg, rows = None, []
    for t in prompt:
        rb = rt.decode(t, st)
        lg = rb["logits"][0].clone()
        rows.append(rb["hidden"][0].clone())
        st.length += 1
    return st, lg, torch.stack(rows)


def _counted(rt) -> list:
    calls, chunks = [], rt.chunks

    def counted(items, *a, **k):
        calls.append(len(items))
        return chunks(items, *a, **k)
    rt.chunks = counted
    return calls


def test_p1_on_lfm_through_its_prompt_pass(monkeypatch):
    try:
        import triton  # noqa: F401
    except ImportError:
        raise unittest.SkipTest("no Triton (LFM2.5's kernels run in its interpreter here)")
    from engine.models.lfm2_moe import engine as E
    from engine.models.lfm2_moe.describe import describe
    from families import lfm2_moe as FL
    from families import script
    from families.runtime import RuntimeDriver
    d = FL.build()
    eng = d.eng

    def runtime(chunk_rows):
        m = describe(eng.cfg, eng.W, eng.experts, device="cpu", max_len=eng.max_len)
        m.chunk_rows = chunk_rows
        return Runtime(m, "cpu", eng.max_len)
    out = []
    for chunk in (E.PREFILL_CHUNK, 5):
        monkeypatch.setattr(E, "PREFILL_CHUNK", chunk)
        rt = runtime(chunk)
        a = script.digests(d)
        b = script.digests(RuntimeDriver("lfm2_moe", rt, 128))
        moved = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        assert not moved, f"chunk {chunk}: {len(moved)} of {len(a)} digests differ: {moved[:10]}"
        est, st = eng.new_state(128), rt.new_state(128)
        eng.prefill(torch.tensor(PROMPT), est)
        # not under the recorder: its chunk attention's mask (torch's causal_lower_right) is a Tensor subclass made by
        # the tensor factory, which no Python dispatch mode lets through (the toy model holds D49 for this pass)
        rt.prompt(st, PROMPT)
        assert torch.equal(st.hidden, eng.prompt_hidden), f"chunk {chunk}: the final rows"
        assert not rt.prefill_joint_ok and not rt.plan("chunk").joint
        out.append(f"chunk {chunk}: {len(a)} digests equal")
    return "; ".join(out)


def test_chunks_and_windows_leave_the_decode_steps_bits():
    rt = Runtime(toy.model(), "cpu", 96)
    assert rt.prefill_joint_ok, "row-wise kernels at every row count: the chunk plan runs its products once"
    ref, ref_lg, ref_h = _decoded(rt, PROMPT)
    calls = _counted(rt)
    n = 0
    for chunk in (1, 3, 5, 14):
        for window in (1, 2, 3):
            del calls[:]
            st = rt.new_state(96)
            lg = rt.prompt(st, PROMPT, chunk=chunk, window=window)
            cuts = -(-len(PROMPT) // chunk)
            assert calls == [min(window, cuts - g) for g in range(0, cuts, window)], (chunk, window, calls)
            assert st.length == len(PROMPT) and torch.equal(lg[0], ref_lg), (chunk, window)
            assert not _same_state(st, ref), (chunk, window, _same_state(st, ref))
            assert torch.equal(st.hidden, ref_h), (chunk, window)
            n += 1
    return f"{n} cuts and windows: the decode steps' bits"


def test_a_g_step_a_part_at_a_time_inside_a_window_and_a_burst():
    from engine.methods.formats.bf16 import Plain
    m = toy.model()
    small = (Plain(rows=toy.rowwise, rows_max=3),)
    for site in m.sites[1::2]:
        site.op.gate_up.formats = small
        site.op.down.formats = small
    rt = Runtime(m, "cpu", 96)
    pl = rt.plan("chunk")
    assert rt.prefill_joint_ok and [b.op.name for b in pl.sites][1::2] == ["lanes/mlp.dense/chunk"] * 2
    ref = rt.new_state(96)
    ref_lg = rt.prompt(ref, PROMPT, chunk=5)
    st = rt.new_state(96)
    with T.Recorder() as rec:
        lg = rt.prompt(st, PROMPT, chunk=5, window=3, trace=rec)
    assert "lanes/mlp.dense/chunk" in {e["step"] for e in rec.events} and rec.outside() == []
    assert torch.equal(lg, ref_lg) and not _same_state(st, ref) and torch.equal(st.hidden, ref.hidden)
    alone = []
    for p in (PROMPT, PROMPT[:8]):
        s_ = rt.new_state(96)
        alone.append((s_, rt.prompt(s_, p, chunk=5)))
    states = [rt.new_state(96), rt.new_state(96)]
    outs = rt.prompts(list(zip(states, (PROMPT, PROMPT[:8]))), chunk=5)
    for (ref_, lg_), s_, got in zip(alone, states, outs):
        assert torch.equal(got, lg_) and not _same_state(s_, ref_) and torch.equal(s_.hidden, ref_.hidden)
    return "a window of 3 chunks and a burst of 2 with the MLP a part at a time: a chunk a pass's bits"


def test_a_burst_in_one_pass_a_round():
    rt = Runtime(toy.model(), "cpu", 96)
    prompts = (PROMPT, PROMPT[:9], PROMPT[3:7])
    alone = []
    for p in prompts:
        st = rt.new_state(96)
        alone.append((st, rt.prompt(st, p, chunk=5)))
    calls = _counted(rt)
    states = [rt.new_state(96) for _ in prompts]
    outs = rt.prompts(list(zip(states, prompts)), chunk=5)
    assert calls == [3, 2, 1], calls
    for (ref, lg), st, got in zip(alone, states, outs):
        assert torch.equal(got, lg) and not _same_state(st, ref) and torch.equal(st.hidden, ref.hidden)
        assert st.length == ref.length
    rt.model.chunk_parts = 2
    del calls[:]
    states = [rt.new_state(96) for _ in prompts]
    outs = rt.prompts(list(zip(states, prompts)), chunk=5)
    assert calls == [2, 1, 2, 1], calls
    assert all(torch.equal(got, lg) for (_, lg), got in zip(alone, outs))
    try:
        rt.chunks([(rt.new_state(96), [1, 2], "none") for _ in range(3)])
    except ValueError as e:
        assert "at most 2" in str(e)
    else:
        raise AssertionError("3 chunks in a pass of 2")
    return "3 prompts in 3 passes, and in groups of 2: each prompt's own bits"


def test_a_prompt_that_yields_is_one_that_does_not():
    rt = Runtime(toy.model(), "cpu", 96)
    ref = rt.new_state(96)
    ref_lg = rt.prompt(ref, PROMPT, chunk=5)
    other, _, _ = _decoded(rt, PROMPT[:4])
    sites = []

    def hook(k):
        sites.append(k)
        rt.decode(PROMPT[len(sites) % len(PROMPT)], other)
        other.length += 1
        rt.verify([7, 11, 23], [-1, 0, 0], other)
        rt.commit(other, [0, 2])
        third = rt.new_state(16)
        rt.prompt(third, [3, 4, 5], chunk=2)
    st = rt.new_state(96)
    lg = rt.prompt(st, PROMPT, chunk=5, yield_=hook)
    S = len(rt.model.sites)
    assert sites == list(range(S)) * 3, sites
    assert torch.equal(lg, ref_lg) and not _same_state(st, ref) and torch.equal(st.hidden, ref.hidden)
    return f"{len(sites)} yields (3 chunks, {S} sites): the same bits"


def test_the_prompt_pass_computes_nothing_outside_its_steps():
    rt = Runtime(toy.model(), "cpu", 96)
    rt.plan("chunk")
    a, b, c = rt.new_state(96), rt.new_state(96), rt.new_state(96)
    with T.Recorder() as rec:
        rt.prompt(a, PROMPT[:8], chunk=4, window=2, trace=rec)
        rt.prompts([(b, PROMPT[:5]), (c, PROMPT[:3])], chunk=4, trace=rec)
        rt.prompt(rt.new_state(96), PROMPT[:3], trace=rec)
    bad = rec.outside()
    assert bad == [], [(e["name"], e["kind"]) for e in bad[:5]]
    steps = {e["step"] for e in rec.events if e["step"]}
    assert {"mix.gdn.core/chunk", "head.chunk/chunk", "prompt.hidden", "residual.add.close/chunk"} <= steps, steps
    return f"{len(rec.events)} events, none computing outside a step"


class _GSeam(ResidualAdd):
    """A residual whose close claims G (a seam that cannot run once over several lanes' rows)."""

    def close(self, regime, device=None, absorb=None, next_norm=None):
        return dataclasses.replace(super().close(regime, device, absorb, next_norm), props=Props(False, "G", False))


def test_a_seam_that_is_not_r_runs_the_forward_a_lane_at_a_time():
    m = toy.model(layers=1)
    m.residual = _GSeam(toy.add_rms, m.residual.eps)
    rt = Runtime(m, "cpu", 96)
    for regime in ("block", "chunk"):
        pl = rt.plan(regime)
        assert pl.seam == "each" and not pl.joint and pl.describe()["seam"] == "each", regime
        assert not any(s.name.startswith("lanes/") for s in pl.steps()), "the whole forward fans out, not a step"
    a, b = rt.new_state(96), rt.new_state(96)
    rt.prompt(a, PROMPT, chunk=5)
    rt.prompt(b, PROMPT[:6], chunk=5)
    a2, b2 = rt.new_state(96), rt.new_state(96)
    rt.prompt(a2, PROMPT, chunk=5)
    rt.prompt(b2, PROMPT[:6], chunk=5)
    blocks = (([7, 11, 23, 44], [-1, 0, 1, 1]), ([5, 6, 47], [-1, 0, 0]))
    rbs = rt.verify_multi([(t, p, st) for (t, p), st in zip(blocks, (a, b))])
    for rb, (t, p), st in zip(rbs, blocks, (a2, b2)):
        assert torch.equal(rb["logits"][:len(t)], rt.verify(t, p, st)["logits"][:len(t)])
    c, e = rt.new_state(96), rt.new_state(96)
    joint = rt.chunks([(c, [3, 4, 5, 6], "last"), (e, [9, 8], "all")])
    c2, e2 = rt.new_state(96), rt.new_state(96)
    lone = [rt.chunks([(c2, [3, 4, 5, 6], "last")])[0], rt.chunks([(e2, [9, 8], "all")])[0]]
    for x, y in zip(joint, lone):
        assert torch.equal(x["logits"], y["logits"]) and torch.equal(x["hidden"], y["hidden"])
    assert not _same_state(c, c2) and not _same_state(e, e2)
    return "a joint block pass and a two-prompt chunk pass, a lane at a time: each lane's bits"


def test_sub_batches():
    m = toy.model(layers=1)
    m.sites[1].sub = 3
    rt, whole = Runtime(m, "cpu", 96), Runtime(toy.model(layers=1), "cpu", 96)
    assert rt.plan("chunk").sites[1].op.name == "sub3/mlp.dense/chunk"
    assert rt.plans["block"].sites[1].op.name == "mlp.dense/block", "sub-batches are a prompt chunk's"
    assert rt.plan_digest("chunk") != whole.plan_digest("chunk") and rt.plan_digest("block") == whole.plan_digest("block")
    a, b = rt.new_state(96), whole.new_state(96)
    assert torch.equal(rt.prompt(a, PROMPT, chunk=7), whole.prompt(b, PROMPT, chunk=7))
    assert not _same_state(a, b) and torch.equal(a.hidden, b.hidden)
    m2 = toy.model(layers=1)
    m2.sites[0].sub = 3
    try:
        Runtime(m2, "cpu", 96).plan("chunk")
    except ValueError as e:
        assert "chunks of its state" in str(e)
    else:
        raise AssertionError("a stateful op in sub-batches")


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
