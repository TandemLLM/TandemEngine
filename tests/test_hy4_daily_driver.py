"""SPD-363 / SPD-364: CPU unit tests for Hy4-flash daily-driver reliability, multi-lane vision,
multimodal cache continuity, SegmentCache template_marks, PersistentSuffixStore concurrency,
and Runner busy-flush ordering.

CPU-only (no Triton required). Run: python tests/test_hy4_daily_driver.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import torch  # noqa: E402


def test_hy4_vision_side_images_and_fp32_refcount():
    from engine.models.hy4_flash.vision import Hy4VisionTower, _Fp32Ops

    assert getattr(Hy4VisionTower, "side_images", False) is True

    for init_prec in ("high", "highest"):
        prev_prec = torch.get_float32_matmul_precision()
        prev_cudnn = torch.backends.cudnn.allow_tf32
        try:
            torch.set_float32_matmul_precision(init_prec)
            torch.backends.cudnn.allow_tf32 = True

            b_entered = threading.Event()
            a_exited = threading.Event()
            seen = {}

            def worker_a():
                with _Fp32Ops():
                    b_entered.wait(timeout=5)
                    seen["a_prec"] = torch.get_float32_matmul_precision()
                    seen["a_cudnn"] = torch.backends.cudnn.allow_tf32
                a_exited.set()

            def worker_b():
                with _Fp32Ops():
                    b_entered.set()
                    assert a_exited.wait(timeout=5)
                    seen["b_prec_after_a"] = torch.get_float32_matmul_precision()
                    seen["b_cudnn_after_a"] = torch.backends.cudnn.allow_tf32

            ta = threading.Thread(target=worker_a)
            tb = threading.Thread(target=worker_b)
            ta.start()
            tb.start()
            ta.join(timeout=5)
            tb.join(timeout=5)
            assert seen["a_prec"] == "highest" and seen["a_cudnn"] is False
            assert seen["b_prec_after_a"] == "highest", f"TF32 restored early for init_prec={init_prec}"
            assert seen["b_cudnn_after_a"] is False, f"cuDNN TF32 restored early for init_prec={init_prec}"
            assert torch.get_float32_matmul_precision() == init_prec
            assert torch.backends.cudnn.allow_tf32 is True
        finally:
            torch.set_float32_matmul_precision(prev_prec)
            torch.backends.cudnn.allow_tf32 = prev_cudnn


def test_tokcache_template_marks_support():
    from server.tokcache import SegmentCache

    class Added:
        def __init__(self, content, lstrip=False, rstrip=False, single_word=False, normalized=False):
            self.content = content
            self.lstrip = lstrip
            self.rstrip = rstrip
            self.single_word = single_word
            self.normalized = normalized

    class FakeTok:
        def __init__(self, lstrip=False):
            self.start = "<|turn_start|>"
            self.end = "<|turn_end|>"
            self.added_tokens_decoder = {
                1001: Added(self.start, lstrip=lstrip),
                1002: Added(self.end),
            }
            self.calls = 0

        def template_marks(self):
            return 1001, [50], 1002

        def __call__(self, text, add_special_tokens=False):
            self.calls += 1
            if text == self.start:
                return {"input_ids": [1001]}
            if text == self.end:
                return {"input_ids": [1002]}
            # Deterministic per-character encoding across turn markers
            out = []
            i = 0
            while i < len(text):
                if text.startswith(self.start, i):
                    out.append(1001)
                    i += len(self.start)
                elif text.startswith(self.end, i):
                    out.append(1002)
                    i += len(self.end)
                else:
                    out.append(ord(text[i]))
                    i += 1
            return {"input_ids": out}

    tok = FakeTok(lstrip=False)
    sc = SegmentCache(tok)
    assert sc.pattern is not None, "template_marks clean added tokens should enable SegmentCache"
    t1 = "<|turn_start|>system: hello<|turn_end|><|turn_start|>user: first<|turn_end|>"
    t2 = t1 + "<|turn_start|>user: second<|turn_end|>"
    ids1 = sc.encode(t1)
    assert ids1 == tok(t1)["input_ids"]
    ids2 = sc.encode(t2)
    assert ids2 == tok(t2)["input_ids"]
    assert sc.stats["hits"] >= 2, f"expected cached piece hits, got {sc.stats}"

    # Strip flag must disable splitting cleanly
    tok_bad = FakeTok(lstrip=True)
    sc_bad = SegmentCache(tok_bad)
    assert sc_bad.pattern is None


def test_grid_mark_with_images_after_first_user():
    from server import app

    saved_engine = app.STATE.get("engine")
    saved_first_user = app._first_user
    try:
        app.STATE["engine"] = types.SimpleNamespace(caps=types.SimpleNamespace(head_mark=True))
        app._first_user = lambda ids: 1800
        prompt = torch.arange(3000, dtype=torch.long)
        # Text-only turn
        assert app._head_mark(prompt, None) == 1800
        # Image strictly after first user message keeps exact same mark
        mm_after = types.SimpleNamespace(spans=[types.SimpleNamespace(start=2100, n=64)])
        assert app._head_mark(prompt, mm_after) == 1800
        # Image inside system prompt (before first user) disables head mark
        mm_before = types.SimpleNamespace(spans=[types.SimpleNamespace(start=500, n=64)])
        assert app._head_mark(prompt, mm_before) is None
        # Plan head_end also preserved when all images lie after head_end
        plan = types.SimpleNamespace(head_end=1500, head_ids=list(range(1500)))
        assert app._grid_mark(plan, prompt, mm_after) == 1500
        assert app._grid_mark(plan, prompt, mm_before) is None
    finally:
        if saved_engine is None:
            app.STATE.pop("engine", None)
        else:
            app.STATE["engine"] = saved_engine
        app._first_user = saved_first_user


def test_spill_entry_offer_respects_grid():
    from engine.cache import Grid
    from engine.spill import Entry

    tokens = list(range(30000))
    man = {"eid": "e1", "valid": 28375, "anchors": [18182, 22278, 26374], "blocks": []}
    e = Entry("/tmp", man, tokens)
    g_marked = Grid(4096, 1798)
    g_unmarked = Grid(4096, None)
    assert e.offer(tokens, 29000, grid=g_marked) == 26374
    assert e.offer(tokens, 29000, grid=g_unmarked) == 0
    assert e.offer(tokens, 29000, grid=None) == 26374


def test_pend_offer_and_reread_end_mm_guards():
    from engine.cache import ResidentPrefix
    from engine.vision import KEY_BASE
    from server import app

    res = ResidentPrefix(budget_bytes=1 << 20, chunk=4096, end=True, end_reread=True)
    img_k = KEY_BASE + 123456
    keys = [1, 2, 3, img_k, img_k, 4, 5, 6]
    res.tokens = list(keys)
    res.valid = len(keys)
    # keep_prompt_end must tag real KEY_BASE image keys as mm=True
    res.capturing = True
    res._pend_bufs = ()
    fake_eng = types.SimpleNamespace(
        kv=types.SimpleNamespace(length=len(keys)),
        settle=lambda: None,
        cache_state=lambda: types.SimpleNamespace(sections=lambda: {}),
    )
    assert res.keep_prompt_end(fake_eng, None, keys, len(keys)) == "kept"
    assert res.pend is not None and res.pend.get("mm") is True, res.pend
    assert res.pend_offer(len(keys), len(keys) + 10, mm_ok=False) == 0
    assert res.pend_offer(len(keys), len(keys) + 10, mm_ok=True) == len(keys)

    # _next_rows must filter out >= KEY_BASE image keys before calling tok.decode (u32 safe)
    seen_decode = []
    class _U32Tok:
        def decode(self, ids, **kw):
            for x in ids:
                if x < 0 or x >= (1 << 32):
                    raise OverflowError(f"u32 overflow: {x}")
            seen_decode.append(list(ids))
            return "hello"
    saved_tok, saved_bp = app.STATE.get("tok"), app.build_prompt
    try:
        app.STATE["tok"] = _U32Tok()
        app.build_prompt = lambda body, client=None, *, count=False, left_out=0: [1, 2, 3, 4, 5, 6]
        turn = ({"messages": [{"role": "user", "content": "hi"}]}, None, 0, "tags", 0)
        upto, why = app._next_rows(turn, keys + [7, 8], len(keys))
        assert upto is not None and seen_decode and all(x < KEY_BASE for x in seen_decode[0]), (upto, why, seen_decode)
    finally:
        if saved_tok is None:
            app.STATE.pop("tok", None)
        else:
            app.STATE["tok"] = saved_tok
        app.build_prompt = saved_bp

    # Without pend, _read_start falls back to 0 (< min_start=8), so reread_end must refuse cleanly
    res.pend = None
    eng = types.SimpleNamespace(kv=types.SimpleNamespace(length=len(keys) + 4))
    out_status = res.reread_end(eng, None, keys + [10, 11, 12, 13], len(keys), min_start=len(keys))
    assert out_status == "images", f"expected 'images', got {out_status!r}"


def test_suffix_store_8_concurrent_lanes_no_thrash():
    from engine.cache import PersistentSuffixStore

    with tempfile.TemporaryDirectory() as td:
        st = PersistentSuffixStore(td, max_tokens=10_000_000, rebuild_every=10_000_000)
        assert st.recent_max >= 16
        # 8 distinct conversations each grow by 20 tokens across 3 turns
        convs = [[1000 * c + i for i in range(500)] for c in range(8)]
        first_total = sum(st.append_turn(c, [99]) for c in convs)
        assert first_total == 8 * 501
        second_total = 0
        for c in convs:
            c2 = c + [99] + [5000 + i for i in range(20)]
            second_total += st.append_turn(c2, [88])
        # Each turn should only append ~max_order + 22 tokens, not 522!
        assert second_total < 8 * 100, f"8-lane _recent thrashed: appended {second_total} tokens"


def test_runner_busy_flushes_before_gc_and_idle_resets_ev_last():
    from server import round_runner as rr

    order = []

    class DummyTask:
        def __init__(self):
            self.held = [1, 2]

        def flush(self):
            order.append("flush")
            self.held.clear()

    runner = object.__new__(rr.Runner)
    runner.thread = threading.current_thread()
    runner.stats = {"rounds": 5, "busy": {"waits": 0, "flushed": 0, "late": 0, "handoff": 0}}
    runner._busy_at = -1
    runner._busy_on = True
    runner._report_due = False
    runner._gc_off = True
    runner._gc_rounds = 999
    runner._held = {1: DummyTask()}
    runner._ev_last = object()
    runner._gc_collect = lambda full, kind: order.append(f"gc:{full}:{kind}")

    saved_bw, saved_gc = rr.BUSY_WORK, rr.GC_CTL
    from engine.methods import busy as busy_mod
    saved_opened = busy_mod.opened
    try:
        rr.BUSY_WORK = True
        rr.GC_CTL = True
        busy_mod.opened = lambda: order.append("opened")
        runner._busy()
        assert order == ["flush", "opened", "gc:True:busy"], f"wrong order: {order}"
    finally:
        rr.BUSY_WORK, rr.GC_CTL = saved_bw, saved_gc
        busy_mod.opened = saved_opened


def test_layer_major_layer_marks_and_pf_workspace_refcount():
    from engine import cache as _cache
    from engine.models.hy4_flash import layer_major as LM
    from engine.models.hy4_flash import native as NV
    from tests.test_hy4_engine import tiny

    cfg, _, eng = tiny(torch.bfloat16)
    eng.prefill_v2 = True
    st_cm = eng.new_state(64)
    st_lm = eng.new_state(64)
    g = torch.Generator().manual_seed(11)
    toks = [torch.randint(4, 50, (12,), generator=g), torch.randint(4, 50, (10,), generator=g)]

    # Chunk-major reference
    eng.prefill(toks[0], st_cm)
    lg_cm = eng.prefill(toks[1], st_cm)

    # Layer-major with live _layer_marks (0-arg) wired through layer_yield like server/app.py
    live = {"rows": (0, 22), "t0": 0.0, "layers": [], "n": cfg.num_hidden_layers}
    _cache.LAYER.mark = _cache._layer_marks(live, "cpu")
    prev_yield = eng.layer_yield
    eng.layer_yield = _cache.layer_mark
    try:
        lg_lm, hs = LM.window(eng, toks, st_lm, head=True)
    finally:
        _cache.LAYER.mark = None
        eng.layer_yield = prev_yield

    assert len(live["layers"]) == cfg.num_hidden_layers - 1, f"expected {cfg.num_hidden_layers - 1} marks, got {len(live['layers'])}"
    assert live["k"] == cfg.num_hidden_layers - 1
    assert torch.equal(lg_cm, lg_lm), "layer_major logits differed from chunk_major"
    assert [int(h.shape[0]) for h in hs] == [12, 10]

    # Interleaved pf_workspace refcount: exiting outer thread early must not clear inner thread's pool
    w1, w2 = NV.pf_workspace(), NV.pf_workspace()
    w1.__enter__()
    a = NV._ws_get("k", (8,), torch.float32, torch.device("cpu"))
    w2.__enter__()
    w1.__exit__(None, None, None)
    assert "k" in NV._PF_WS and NV._PF_WS_DEPTH == 1
    b = NV._ws_get("k", (8,), torch.float32, torch.device("cpu"))
    assert b.data_ptr() == a.data_ptr()
    w2.__exit__(None, None, None)
    assert NV._PF_WS_DEPTH == 0 and len(NV._PF_WS) == 0


if __name__ == "__main__":
    passed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  {name:60s} ok", flush=True)
            passed += 1
    print(f"{passed} passed")
