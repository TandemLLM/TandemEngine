"""Regression tests for TandemEngine crash, CUDA-graph cache, loop-guard, and alignment fixes.

Covers (CPU-runnable on Mac and Linux without Triton):
  1  Bug 1 (00:02:52 Xid 13): `rel_sink_attn_chunk_sm121_kernel` OOB row/smBias guards,
     content-addressed `nb.tag(src)` extension naming, and `_get_fi_nvfp4_pf_ws` capacity check.
  2  Bug 2 (18:36:43 Xid 13): `_multi_attn_cache` / `_multi_moe_cache` capture pinning
     (never evicts descriptors baked into CUDA graphs), 2-slab packing, and `k_stride_h` key.
  3  Bug 3 (SPD-223): `JointServing.forward_tree_multi` drops `jgc` as a whole set under
     `capture_lock.GUARD` + `capture_lock.graphs_reset()` when reaching 64 graphs.
  4  Bug 4 (visible-text repetition loop): `TextLoopGuard` catches verbatim paragraph loops
     and near-verbatim loops while leaving varied code, tables, and prose untouched.
  5  Bug 5 & 17 (end-anchor alignment on channel_json & continue_final_message):
     `Inkling2Tokenizer` exposes `template_marks`, `assistant_end_id`, `think_marks`, and
     `conductor_templates`; `EndAlign` aligns re-rendered `channel_json` tool calls and
     rescues exact-to-end `continue_final_message` prompts to the highest anchor `< e`.
  6  Bug 6 (`outcome=empty` after `CLOSE_REASONING`): `_outcome` decodes with
     `make_detokenizer(..., in_think=in_think)` so visible text after channel thinking is
     classified as `text`.
  7  Bug 7 (duplicate `[vision]` log): `_mm_prompt(..., quiet=True)` silences replay rebuilds.

Run: python tests/test_inkling2_crash_and_loop_fixes.py
"""

from __future__ import annotations

import gc
import io
import os
import re
import sys
import types
import weakref

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import torch  # noqa: E402


# ------------------------------------------------------------------ 1: SM121 chunk attention bounds
def test_1_sm121_rel_sink_chunk_kernel_guards_oob_rows_and_smbias():
    cu_path = os.path.join(ROOT, "tools", "csrc", "k_sm121_mma", "sm121_mma.cu")
    src = open(cu_path, encoding="utf-8").read()
    m = re.search(r"__global__\s+void\s+rel_sink_attn_chunk_sm121_kernel\s*\((.*?)\n    \}", src, re.S)
    assert m is not None, "rel_sink_attn_chunk_sm121_kernel not found"
    body = m.group(1)
    assert "int qp0 = (mr0 < M) ? POS[mr0] : -1;" in body, "qp0 OOB sentinel must be -1"
    assert "int qp1 = (mr1 < M) ? POS[mr1] : -1;" in body, "qp1 OOB sentinel must be -1"
    for r_chk, b_var in (("mr0 < M", "b00"), ("mr0 < M", "b01"), ("mr1 < M", "b10"), ("mr1 < M", "b11")):
        pat = f"{r_chk} && d"
        assert pat in body and f"(unsigned){b_var} < 144u" in body, f"missing smBias guard for {b_var}"
    assert "(mr0 < M) && (j0 + c0 < j_hi)" in body and "(mr1 < M) && (j0 + c1 < j_hi)" in body

    py_path = os.path.join(ROOT, "tools", "k_sm121_mma.py")
    py_src = open(py_path, encoding="utf-8").read()
    assert 'name=f"tandem_sm121_mma_{nb.tag(src)}"' in py_src, "extension name must use nb.tag(src)"
    assert "ws[3].shape[0] < N_pairs" in py_src and "ws[9].shape[0] < cum_sf" in py_src


# ------------------------------------------------------------------ 2: descriptor cache capture pinning
def test_2_multi_desc_cache_pins_captured_descriptors_against_eviction():
    from engine.models.inkling2 import describe as D

    owner = types.SimpleNamespace()
    capturing = [False]
    orig_cap = D._is_cuda_capturing
    D._is_cuda_capturing = lambda dev: capturing[0]
    try:
        builds = []

        def make_builder(k):
            def _b():
                builds.append(k)
                t = torch.tensor([k], dtype=torch.int64)
                return {"t": t, "k": k}
            return _b

        dev = torch.device("cpu")
        # Warmup eager run creates key 0 in LRU cache.
        d0 = D._get_multi_desc(owner, "_c", "_p", (0,), dev, make_builder(0), max_eager=8)
        w0 = weakref.ref(d0["t"])
        assert len(builds) == 1 and (0,) in owner._c and (0,) not in owner._p

        # Capture run pins key 0 without rebuilding (zero allocation during capture).
        capturing[0] = True
        d0_cap = D._get_multi_desc(owner, "_c", "_p", (0,), dev, make_builder(0), max_eager=8)
        assert d0_cap is d0 and len(builds) == 1
        assert (0,) in owner._p and (0,) not in owner._c
        capturing[0] = False

        # Churn 200 distinct eager keys far past max_eager=8.
        for k in range(1, 201):
            D._get_multi_desc(owner, "_c", "_p", (k,), dev, make_builder(k), max_eager=8)
        del d0, d0_cap
        gc.collect()

        # Key 0's tensor is still alive and strongly referenced in `_p`, never freed/rebuilt.
        assert w0() is not None, "captured descriptor tensor was evicted and GC'd"
        assert len(owner._c) == 8 and (0,) in owner._p
        capturing[0] = True
        again = D._get_multi_desc(owner, "_c", "_p", (0,), dev, make_builder(0), max_eager=8)
        assert again["t"] is w0() and len(builds) == 201
    finally:
        D._is_cuda_capturing = orig_cap

    # Structural check: k_stride_h is part of _multi_attn_cache's dkey and slabs are packed.
    src = open(os.path.join(ROOT, "engine", "models", "inkling2", "describe.py"), encoding="utf-8").read()
    assert src.count("p.state[self.k_name].stride(0)") >= 3
    assert '"_slab64": slab64' in src and '"_slab32": slab32' in src


# ------------------------------------------------------------------ 3: JointServing SPD-223 whole-set drop
def test_3_joint_serving_drops_whole_graph_set_at_cap_under_guard():
    from engine import capture_lock
    from engine.methods.passes import graphs as G
    from engine.methods.serving.serving import JointServing

    events = []

    class _FakeGraph:
        def __init__(self, idx):
            self.idx = idx

        def reset(self):
            events.append(("reset", self.idx))

        def replay(self):
            pass

    class _FakeJGC(G.GraphCache):
        def __init__(self):
            super().__init__(graph_set=None, warmups=0, max_graphs=64)
            self.graphs = {("k", i): _FakeGraph(i) for i in range(64)}
            self.dropped = 0

        def _capture(self, fn, states):
            return _FakeGraph("new")

        def drop(self):
            assert capture_lock.GUARD._is_owned(), "jgc.drop() must run under capture_lock.GUARD"
            n = super().drop()
            self.dropped += 1
            return n

    class _FakePlan:
        regime = "block"

        def digest(self):
            return "d"

    class _FakeRT:
        def __init__(self):
            self._joint_graphs = True
            self._joint_gc = _FakeJGC()
            self._joint_seen = {}
            self.model = types.SimpleNamespace(block_rows=64)
            self.plans = {"row": _FakePlan(), "block": _FakePlan()}
            self.ran_with_graphs = []

        def stage(self, st, toks, parents, key):
            return types.SimpleNamespace(M=len(toks), cls={}, state=st, rb={"slots": 1, "logits": torch.zeros(len(toks), 4)})

        def rows(self, parts, graphs=None):
            self.ran_with_graphs.append(graphs)
            if graphs is not None:
                graphs.run(G.key(self.plans["block"], parts, False), lambda: None, [p.state for p in parts])

        def _sync(self):
            pass

    class _FakeServing:
        def __init__(self, rt, st):
            self.fn = rt
            self.st = st
            self.gc = object()
            self.captured = False

        def _block_at(self, block, start):
            return list(block)

        def _key(self, m):
            return m

        def _verified(self, rb, orig_m):
            return rb["logits"][:orig_m]

    rt = _FakeRT()
    s1 = _FakeServing(rt, object())
    s2 = _FakeServing(rt, object())
    gen0 = capture_lock.GEN["captures"]

    # Round 1: eager warmup (jseen == 1), does not drop yet.
    JointServing.forward_tree_multi([(s1, [1, 2], [-1, 0], 0), (s2, [3, 4], [-1, 0], 0)])
    assert len(rt._joint_gc.graphs) == 64 and rt._joint_gc.dropped == 0

    # Round 2: triggers capture at cap (64 graphs) -> whole set dropped in GraphCache.run under GUARD + graphs_reset().
    JointServing.forward_tree_multi([(s1, [1, 2], [-1, 0], 0), (s2, [3, 4], [-1, 0], 0)])
    assert rt._joint_gc.dropped == 1 and rt._joint_gc.bound_drops == 1, "expected whole-set GraphCache bound drop"
    assert len(events) == 64, f"all 64 graphs must reset together, got {len(events)}"
    assert len(rt._joint_gc.graphs) == 1, "old 64 dropped and 1 new key captured"
    assert capture_lock.GEN["captures"] == gen0 + 1, "capture_lock.graphs_reset() must bump GEN['captures']"
    assert rt.ran_with_graphs[-1] is rt._joint_gc


# ------------------------------------------------------------------ 4: TextLoopGuard
def test_4_text_loop_guard_catches_verbatim_and_near_verbatim_loops_without_false_positives():
    from server.api import argloop

    # Exact Step 17/18/20 2-paragraph monologue loop (~315 chars/repeat).
    unit = (
        "Wait — maybe the artwork is being occluded by the backdrop because the backdrop's front "
        "face is at z=-3.29 and the artwork at z=-3.15 — the artwork is 0.14 in front, which "
        "should be fine.\n\nHmm, maybe the artwork is being rendered but the tilt-shift blur is "
        "hiding it? No, the artwork has a sun and hills which should be visible.\n\n"
    )
    g = argloop.TextLoopGuard()
    fired = None
    tokens = 0
    for _ in range(30):
        for i in range(0, len(unit), 4):
            g.push(unit[i:i + 4])
            tokens += 1
            v = g.tick()
            if v is not None:
                fired = v
                break
        if fired is not None:
            break
    assert fired is not None and fired.rule == "periodic" and fired.period == len(unit), fired
    assert tokens <= 1024, f"should catch paragraph loop quickly, took {tokens} tokens"

    # Near-verbatim loop with an incrementing counter (no exact period).
    g2 = argloop.TextLoopGuard()
    fired2 = None
    for idx in range(40):
        para = (
            f"Attempt {idx}: Wait — maybe the artwork is being occluded by the backdrop because "
            "the backdrop's front face is at z=-3.29 and the artwork at z=-3.15, which should be "
            "fine. Hmm, maybe the tilt-shift blur is hiding the sun and hills in the scene.\n\n"
        )
        for i in range(0, len(para), 4):
            g2.push(para[i:i + 4])
            v = g2.tick()
            if v is not None:
                fired2 = v
                break
        if fired2 is not None:
            break
    assert fired2 is not None and fired2.rule == "novelty", fired2

    # Legitimate varied prose, code, and structured markdown table must NOT trigger.
    g3 = argloop.TextLoopGuard()
    table = "\n".join(f"| row_{i:04d} | module_{i % 37}.py | latency={(i * 13) % 97}.{i % 10}ms | status={'ok' if i % 3 else 'warn'} |"
                      for i in range(400))
    for i in range(0, len(table), 4):
        g3.push(table[i:i + 4])
        assert g3.tick() is None, "legitimate varied markdown table false-positived"


# ------------------------------------------------------------------ 5 & 6: Inkling2Tokenizer + EndAlign + _outcome
class _FakeInklingHF:
    """Minimal HF-like tokenizer carrying Inkling 2's verbatim channel token IDs."""

    TOKENS = {
        200000: "<|message_user|>",
        200001: "<|message_model|>",
        200002: "<|message_system|>",
        200003: "<|message_tool|>",
        200004: "<|content_text|>",
        200005: "<|content_image|>",
        200006: "<|content_model_end_sampling|>",
        200008: "<|content_thinking|>",
        200010: "<|end_message|>",
        200049: "<|content_invoke_tool_json|>",
    }

    def __init__(self):
        self.unk_token_id = -1
        self._t2i = {v: k for k, v in self.TOKENS.items()}
        self._pieces = dict(self.TOKENS)
        self._next = 100

    def add(self, text: str) -> int:
        if text in self._t2i:
            return self._t2i[text]
        tid = self._next
        self._next += 1
        self._t2i[text] = tid
        self._pieces[tid] = text
        return tid

    def convert_tokens_to_ids(self, tok):
        return self._t2i.get(tok, -1)

    def convert_ids_to_tokens(self, tid: int):
        return self._pieces.get(int(tid))

    def decode(self, ids, skip_special_tokens: bool = False):
        out = []
        for i in ids:
            s = self._pieces.get(int(i), "")
            if skip_special_tokens and int(i) in self.TOKENS:
                continue
            out.append(s)
        return "".join(out)


def test_5_inkling2_tokenizer_marks_and_channel_json_end_align():
    from engine.models.inkling2.tokenizer import Inkling2Tokenizer
    from server import endalign
    from server.api import toolformats

    hf = _FakeInklingHF()
    tok = Inkling2Tokenizer(hf)
    assert tok.template_marks() == (200000, [200004], 200010)
    assert tok.assistant_end_id() == 200006
    assert tok.think_marks() == (b"<|content_thinking|>", b"<|end_message|>")
    ct = tok.conductor_templates()
    assert ct is not None and ct["turn_start"] == "<|message_model|>" and ct["turn_end"] == "<|end_message|>"

    # Simulate Task 2 Step 2 -> Step 3 where chat_template re-serialized render_page JSON keys.
    def enc(*parts):
        return [hf.add(p) for p in parts]

    prompt = enc("<|message_user|>", "<|content_text|>", "check page", "<|end_message|>",
                 "<|message_model|>", "<|content_thinking|>")
    rows_gen = enc(
        "Let me render it.", "<|end_message|>",
        "<|message_model|>", "render_page", "<|content_invoke_tool_json|>",
        '{"name":"render_page","args":{"path":"/workspace/a.html","width":1280,"height":720}}',
        "<|end_message|>",
    )
    copy_gen = enc(
        "Let me render it.", "<|end_message|>",
        "<|message_model|>", "render_page", "<|content_invoke_tool_json|>",
        '{"args": {"height": 720, "path": "/workspace/a.html", "width": 1280}, "name": "render_page"}',
        "<|end_message|>",
    )
    tail = enc("<|content_model_end_sampling|>", "<|message_tool|>", "render_page",
               "<|content_text|>", "rendered", "<|end_message|>",
               "<|message_model|>", "<|content_thinking|>")

    rows = prompt + rows_gen
    copy = prompt + copy_gen + tail

    al = endalign.EndAlign(endalign.token_bytes(tok), on=True, reasoning=True, moved=False, calls=True)
    al.marks = tok.template_marks()
    al.assistant_end = tok.assistant_end_id()
    al.tool_format = toolformats.get("channel_json")
    al.think_open_mark, al.think_end_mark = tok.think_marks()

    res = types.SimpleNamespace(
        tokens=list(rows),
        end={"at": len(rows), "hidden": [], "mark": None},
        anchors={4: object()},
        replay=lambda ids: (ids, []),
    )
    al.kept(res, len(prompt), "kept")
    assert al.regions(res)[0][2] == len(prompt) + 1, "think_end should find <|end_message|> after <|content_thinking|>"

    out, spans, aligned = al.replay(res, copy)
    assert aligned == len(rows_gen), (aligned, al.last_refusal)
    assert out[:len(rows)] == rows and out[len(rows):] == tail
    assert al.stats["aligned_calls"] == 1

    # Different argument value (height 900 vs 720) must still be refused.
    bad_gen = enc(
        "Let me render it.", "<|end_message|>",
        "<|message_model|>", "render_page", "<|content_invoke_tool_json|>",
        '{"args": {"height": 900, "path": "/workspace/a.html", "width": 1280}, "name": "render_page"}',
        "<|end_message|>",
    )
    assert al.replay(res, prompt + bad_gen + tail) == (prompt + bad_gen + tail, [], 0)


def test_6_end_align_partial_rescues_continue_final_message_past_hidden_span():
    from server import endalign

    tb = lambda i: b"t%d" % int(i)
    prompt = list(range(10, 30))              # len 20 -> indices [0..20)
    gen_rows = list(range(30, 60))            # len 30 -> indices [20..50), e = 50
    rows = prompt + gen_rows
    hidden = [(25, rows[25:28])]              # 3 hidden tokens at rows[25:28]
    # Client copy omits hidden span [25, 28) and stops right at `e` (continue_final_message=True).
    copy = rows[:25] + rows[28:]

    res = types.SimpleNamespace(
        tokens=list(rows),
        end={"at": len(rows), "hidden": hidden, "mark": None},
        anchors={16: object(), 40: object()},
        replay=lambda ids: (ids, []),
    )
    al = endalign.EndAlign(tb, on=True, reasoning=False, moved=False, calls=False)
    al.kept(res, len(prompt), "kept")
    out, spans, aligned = al.replay(res, copy)
    assert out == rows, "exact-to-end continuation should replay hidden spans into rows[:e]"
    assert al.last_partial == 40, f"expected partial resume at anchor 40, got {al.last_partial}"
    assert aligned > 0 and spans == hidden


def test_7_outcome_classifies_visible_text_after_channel_thinking_as_text():
    from engine.models.inkling2.tokenizer import Inkling2Tokenizer
    from server import app

    hf = _FakeInklingHF()
    tok = Inkling2Tokenizer(hf)
    seen = []
    sup = types.SimpleNamespace(
        gave_up=False,
        done=lambda outcome, detail: seen.append((outcome, detail)),
    )
    saved_tok = app.STATE.get("tok")
    app.STATE["tok"] = tok
    try:
        # Prompt opened thinking (`in_think=True`), then model closed thinking and wrote visible text.
        ids_with_answer = [hf.add("thinking..."), 200010, 200001, 200004, hf.add("Here is the visible answer.")]
        app._outcome(sup, [], ids_with_answer, in_think=True, finish="length")
        assert seen[-1][0] == "text", f"expected outcome='text', got {seen[-1]}"

        # Unclosed thinking with no visible answer still classifies as empty.
        ids_only_think = [hf.add("still thinking...")]
        app._outcome(sup, [], ids_only_think, in_think=True, finish="length")
        assert seen[-1][0] == "empty", f"expected outcome='empty', got {seen[-1]}"
    finally:
        if saved_tok is None:
            app.STATE.pop("tok", None)
        else:
            app.STATE["tok"] = saved_tok


def test_8_mm_prompt_quiet_flag_prevents_duplicate_vision_log():
    from server import app

    class _FakeMM:
        image_tokens = 12
        delta = 0

    class _FakeVision:
        cfg = types.SimpleNamespace(image_token_id=999)

        def context(self, ids, images, cache=None, on_encode=None):
            return list(ids), _FakeMM()

    saved = {k: app.STATE.get(k) for k in ("vision", "engine", "image_cache", "verbose")}
    app.STATE.update(vision=_FakeVision(), engine=object(), image_cache=None, verbose=True)
    img = types.SimpleNamespace(grid=(1, 4, 4), source="data")
    buf = io.StringIO()
    old_stdout = sys.stdout
    try:
        sys.stdout = buf
        app._mm_prompt(torch.tensor([1, 2, 3]), [img], quiet=False)
        app._mm_prompt(torch.tensor([1, 2, 3]), [img], quiet=True)
    finally:
        sys.stdout = old_stdout
        for k, v in saved.items():
            if v is None:
                app.STATE.pop(k, None)
            else:
                app.STATE[k] = v
    lines = [ln for ln in buf.getvalue().splitlines() if ln.startswith("[vision]")]
    assert len(lines) == 1, f"expected exactly 1 [vision] log line, got {lines}"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
