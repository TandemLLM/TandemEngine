"""ENG-595 (round 4, V9): LingSante-3.1-air-VL's image requests on side slots. The tower builds its own context
(engine/methods/mm_layout.py `LayoutMM` with the family's positions and axes) and sets `side_images`, so the
server routes its image requests on that context's own `key_ids` (server/app.py `_mm_keys`), and a side slot's
serving object reads the context from its own state as slot 0's does.

On the tiny model (tests/families/lingsante.py) and the tiny tower of tests/test_lingsante_vision_serving.py, CPU:

  1  the route: through the server's own loader, `_mm_keys` is the context's `key_ids`, which are the Qwen towers'
     host expansion (so every key-space test of tests/test_side_images_route.py holds as it is); `_mm_rows` counts
     them; a new chat with an image gets a side window on its expanded rows; nothing is encoded to route it.
     Unchanged where the attribute is missing or off: SIDE_IMAGES off, the same tower with `side_images` False and
     a context-only tower (Super VL's form) stay on slot 0 with their old reasons; a prompt that does not expand
     (a placeholder short, no language-model rotary) stays on slot 0 and says so
                                                                        test_the_route_on_the_contexts_key_ids
  2  a side slot serves an image request with slot 0's bits: `Serving.side_slot` beside a slot 0 that holds a text
     conversation; the side slot's prompt, final rows and 4 greedy decode steps equal the same request alone on a
     fresh slot 0, and slot 0's next text step equals its lone run. Two image requests on the two slots, their
     prompt chunks taking turns, the same image through the shared embedding cache, equal their lone runs
                                                                        test_a_side_slot_serves_slot_0s_bits
  3  two encodes on two threads: the second one in still runs with TF32 off after the first one out (the flags'
     count, `_Fp32Ops`); the control, V7's save-and-give-back, gives cuDNN's TF32 back under the second encode.
     Both threads' rows equal one encode alone, and every setting is the caller's after
                                                                        test_two_encodes_on_two_threads

CPU. Run: python tests/test_lingsante_side_images.py
"""

from __future__ import annotations

import os
import shutil
import sys
import threading
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import torch  # noqa: E402

from engine import vision as V  # noqa: E402
from engine.models.lingsante import vision as LV  # noqa: E402
import test_lingsante_vision_serving as VS  # noqa: E402
from test_lingsante_vision_serving import ML, PH, TEXT_A, TEXT_B, _State, _equal, _image, _load, _pack  # noqa: E402

HEAD = [1_000 + i for i in range(3_000)]           # a system prompt and tools, without the placeholder


def _side_need(app, ids, images, max_new=4_000):
    """`_par_side_need` for a request with `images`, the renderer answering `ids` (test_side_images_route.py's)."""
    real = app.build_prompt

    class Plan:
        active = True

    app.build_prompt = lambda body, client=None, *, count=False, left_out=0: list(ids)
    try:
        why: dict = {}
        return app._par_side_need({"messages": []}, None, 0, max_new, Plan(), images, None, why), why
    finally:
        app.build_prompt = real


class _Slots:
    """A slot 0 holding `resident` and one side slot of 65,536 rows (tests/test_par_continue.py's stand-ins)."""

    def __init__(self, resident):
        self.resident = resident

    def __enter__(self):
        from test_par_continue import FakeResident, _setup
        self.pool, self.saved = _setup(FakeResident(self.resident), view=self.resident)
        return self.pool

    def __exit__(self, *exc):
        from test_par_continue import _restore
        _restore(self.saved)
        return False


# ------------------------------------------------------------------ 1: the route
def test_the_route_on_the_contexts_key_ids():
    d = _pack()
    me = {"rank": 0, "t": 0.0, "side": None, "own": False, "rec": None}
    try:
        with _State() as app:
            _load(app, d)
            tower = app.STATE["vision"]
            assert isinstance(tower, LV.Tower) and tower.side_images is True
            assert getattr(V.VisionTower, "side_images", None) is None, "the shared tower has no side_images"
            imgs = [_image(app, seed=0), _image(app, w=24, h=40, seed=1)]
            ids = TEXT_A + [PH] + TEXT_B + [PH] + [9, 8]
            keys = app._mm_keys(ids, imgs)
            full, mm = tower.context(ids, imgs)
            assert keys == [int(t) for t in mm.key_ids], "the context's own keys"
            q_full, spans = V.expand(ids, imgs, PH, 2)
            q_keys = list(q_full)
            for s in spans:
                q_keys[s.start:s.start + s.n] = [V.key_id(imgs[s.image].digest)] * s.n
            assert keys == q_keys, "the Qwen towers' host expansion"
            assert app._mm_rows(len(ids), imgs) == len(keys) == len(full)
            assert tower.stats["images"] == 0, "routing encoded an image"
            # a new chat with an image beside slot 0's conversation: a side window on its expanded rows
            r1 = HEAD + [2_000_000 + i for i in range(1_500)] + [7, 8, 9]
            new = HEAD + [4_000_000 + i for i in range(900)] + [PH] + [7, 8, 9]
            one = imgs[:1]
            n_rows = len(new) - 1 + one[0].tokens(2)
            with _Slots(r1) as pool:
                app.SIDE_IMAGES, was = "on", app.SIDE_IMAGES
                try:
                    need, why = _side_need(app, new, one)
                    assert need == n_rows + 4_000 + app.SIDE_MARGIN + app.PLAN_MARGIN, (need, why)
                    assert why["n_images"] == 1 and why["n_rows"] == n_rows and "images" not in why, why
                    assert "images" not in app._queue_why(pool, why, need, 0.0, me)
                    # unchanged where the attribute is missing or off
                    app.SIDE_IMAGES = "off"
                    need, why = _side_need(app, new, one)
                    assert need is None and why == {"images": True}, why
                    assert app._queue_why(pool, why, need, 0.0, me) == \
                        "it has images, which only slot 0 reads; waits for slot 0"
                    app.SIDE_IMAGES = "on"
                    for t, what in ((types.SimpleNamespace(cfg=tower.cfg, context=tower.context), "context only"),
                                    (tower, "side_images False")):
                        app.STATE["vision"] = t
                        if t is tower:
                            tower.side_images = False
                        try:
                            assert app._mm_keys(ids, imgs) is None, what
                            need, why = _side_need(app, new, one)
                            assert need is None and why == {"images": True}, (what, why)
                            assert app._queue_why(pool, why, need, 0.0, me) == \
                                "this model's images are read on slot 0 only; waits for slot 0", what
                        finally:
                            app.STATE["vision"] = tower
                            tower.__dict__.pop("side_images", None)
                    assert tower.side_images is True
                    # a prompt that does not expand: slot 0, where the handler answers it with a 400
                    for bad, what in ((new, "two images for one placeholder"), (None, "no language-model rotary")):
                        rope = tower.text_rope
                        if bad is None:
                            tower.text_rope = None
                        try:
                            im = imgs if bad is not None else one
                            assert app._mm_keys(bad or new, im) is None, what
                            need, why = _side_need(app, bad or new, im)
                            assert need is None and why == {"images": True}, (what, why)
                            assert app._queue_why(pool, why, need, 0.0, me) == \
                                "its images did not expand on the host; waits for slot 0", what
                        finally:
                            tower.text_rope = rope
                finally:
                    app.SIDE_IMAGES = was
            assert tower.stats["images"] == 0
    finally:
        shutil.rmtree(d, ignore_errors=True)
    return f"{len(keys)} key ids = the context's = the Qwen expansion; side window {n_rows} rows; off, context-only, " \
           "side_images False, a short placeholder and no rotary stay on slot 0 with their reasons; nothing encoded"


# ------------------------------------------------------------------ 2: a side slot's bits
def _greedy(s, lg, n=4):
    out = []
    for _ in range(n):
        t = int(lg.view(-1).argmax())
        lg = s.forward([t], s.st.length)
        out.append(lg.clone())
    return out


def _lone(full, mm, n=4):
    s = VS._srv()
    s.mm, s.pos_delta = mm, mm.delta
    lg = s.forward(full, 0)
    return lg.clone(), s.hidden_post_norm[0].clone(), _greedy(s, lg, n)


def test_a_side_slot_serves_slot_0s_bits():
    d = _pack()
    try:
        with _State() as app:
            _load(app, d)
            img = _image(app, seed=3)
            # every run reads its own request's context, as the server builds one a request (`_mm_prompt`)
            req = TEXT_A + [PH] + TEXT_B
            want_lg, want_h, want_dec = _lone(*VS._request(app, req, [img]))
            full, mm = VS._request(app, req, [img])
            text = TEXT_B + TEXT_A + [60, 2, 19]
            t0 = VS._srv()
            t_lg = t0.forward(text, 0)
            t_next = t0.forward([int(t_lg.view(-1).argmax())], len(text)).clone()
            # slot 0 holds a text conversation; the side slot takes the image request
            s0 = VS._srv()
            e2, d2 = s0.side_slot(ML)
            assert d2 is None and e2.lane is not None and e2.st is not s0.st
            lg0 = s0.forward(text, 0)
            e2.mm, e2.pos_delta = mm, mm.delta
            lg = e2.forward(full, 0)
            assert s0.st.mm is None and s0.mm is None, "slot 0 saw the side slot's images"
            _equal(lg, want_lg, "the side slot's prompt")
            _equal(e2.hidden_post_norm[0], want_h, "the side slot's rows")
            for i, (a, b) in enumerate(zip(_greedy(e2, lg), want_dec)):
                _equal(a, b, f"the side slot's decode step {i}")
            _equal(s0.forward([int(lg0.view(-1).argmax())], len(text)), t_next, "slot 0's next text step")
            # two image requests on the two slots, their chunks taking turns; the same image through the cache
            req_b = TEXT_B + [PH] + [12, 13]
            lone_b = _lone(*VS._request(app, req_b, [img]))
            full, mm = VS._request(app, req, [img])
            full_b, mm_b = VS._request(app, req_b, [img])
            s0 = VS._srv()
            e2, _ = s0.side_slot(ML)
            s0.mm, s0.pos_delta = mm, mm.delta
            e2.mm, e2.pos_delta = mm_b, mm_b.delta
            cut = (len(TEXT_A) + 5, len(TEXT_B) + 3)            # each inside its image's rows
            h0, h2 = [], []
            s0.forward(full[:cut[0]], 0)
            h0.append(s0.hidden_post_norm[0].clone())
            e2.forward(full_b[:cut[1]], 0)
            h2.append(e2.hidden_post_norm[0].clone())
            lg_a = s0.forward(full[cut[0]:], cut[0])
            h0.append(s0.hidden_post_norm[0].clone())
            lg_b = e2.forward(full_b[cut[1]:], cut[1])
            h2.append(e2.hidden_post_norm[0].clone())
            _equal(lg_a, want_lg, "slot 0's image prompt, chunks taking turns")
            _equal(torch.cat(h0), want_h, "slot 0's rows, chunks taking turns")
            _equal(lg_b, lone_b[0], "the side slot's image prompt, chunks taking turns")
            _equal(torch.cat(h2), lone_b[1], "the side slot's rows, chunks taking turns")
            for i, (a, b) in enumerate(zip(_greedy(e2, lg_b), lone_b[2])):
                _equal(a, b, f"the side slot's decode step {i}, after turns")
            enc = app.STATE["image_cache"].report()
    finally:
        shutil.rmtree(d, ignore_errors=True)
    return f"side slot = lone slot 0 on {len(full)} rows + 4 steps beside slot 0's text, whose next step is its lone " \
           f"one; two image prompts cut at {cut} taking turns equal their lone runs (cache {enc['entries']} entry)"


# ------------------------------------------------------------------ 3: two encodes on two threads
class _V7Ops:
    """V7's `_Fp32Ops` (8d8a3408), the control: each encode saves the flags it found and gives them back."""

    def __enter__(self):
        self.prec, self.cudnn = torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32
        if self.prec != "highest":
            torch.set_float32_matmul_precision("highest")
        if self.cudnn:
            torch.backends.cudnn.allow_tf32 = False
        return self

    def __exit__(self, *exc):
        if self.cudnn:
            torch.backends.cudnn.allow_tf32 = True
        if self.prec != "highest":
            torch.set_float32_matmul_precision(self.prec)
        return False


def _overlap(tower, px, grid):
    """A's encode starts; B's starts while A's runs; A's ends while B's runs. The flags B reads inside each of its
    blocks after A's end, both threads' rows and any error."""
    a_in, b_in, a_done = threading.Event(), threading.Event(), threading.Event()
    out: dict = {"b_after": [], "err": []}
    me = threading.local()

    def hook(x, p):
        if getattr(me, "who", None) == "A" and not a_in.is_set():
            a_in.set()
            assert b_in.wait(10), "B never came in"
        elif getattr(me, "who", None) == "B":
            if not b_in.is_set():
                b_in.set()
                assert a_done.wait(10), "A never finished"
            else:
                out["b_after"].append(_flags())

    def run(who):
        me.who = who
        try:
            out[who] = tower.encode(px, grid)
        except BaseException as e:                                 # noqa: BLE001
            out["err"].append(f"{who}: {type(e).__name__}: {e}")
        finally:
            if who == "A":
                a_done.set()

    tower.hook = hook
    ta = threading.Thread(target=run, args=("A",))
    ta.start()
    assert a_in.wait(10), "A never came in"
    tb = threading.Thread(target=run, args=("B",))
    tb.start()
    ta.join(20)
    tb.join(20)
    return out


def _flags():
    return torch.backends.cudnn.allow_tf32, torch.get_float32_matmul_precision()


def test_two_encodes_on_two_threads():
    from test_lingsante_vision import VL, _vendor_tensors
    vc = {**VL["vision_config"], "depth": 3, "hidden_size": 64, "num_heads": 2, "intermediate_size": 96,
          "patch_size": 4, "num_position_embeddings": 16}
    conf = {**VL, "text_config": {"hidden_size": 48}, "vision_config": vc}
    cfg = LV.vision_config(conf)
    vt = {k: v.to(torch.bfloat16) for k, v in _vendor_tensors(cfg, 48).items()}

    class Hooked(LV.Tower):
        hook = None

        def _mlp(self, x, p):
            if self.hook is not None:
                self.hook(x, p)
            return super()._mlp(x, p)

    tower = Hooked(cfg, LV.tower_tensors(vt), device="cpu", dtype=torch.float32)
    g = torch.Generator().manual_seed(5)
    grid = (1, 4, 6)
    px = torch.randn(24, cfg.patch_dim, generator=g)
    ref = tower.encode(px, grid)
    start = (torch.backends.cudnn.allow_tf32, torch.get_float32_matmul_precision())
    real = LV._Fp32Ops
    try:
        for prec in ("highest", "high"):
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision(prec)
            caller = _flags()
            out = _overlap(tower, px, grid)
            assert not out["err"], out["err"]
            assert out["b_after"] and set(out["b_after"]) == {(False, "highest")}, (prec, out["b_after"])
            assert torch.equal(out["A"], ref) and torch.equal(out["B"], ref), "the rows of one encode alone"
            assert _flags() == caller, (prec, caller, _flags())
            assert LV._Fp32Ops._inside == 0 and LV._Fp32Ops._saved is None
        # the control: V7's form gives cuDNN's TF32 back under B's later blocks
        LV._Fp32Ops = _V7Ops
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("highest")
        ctl = _overlap(tower, px, grid)
        assert not ctl["err"], ctl["err"]
        assert ctl["b_after"] and set(ctl["b_after"]) == {(True, "highest")}, ctl["b_after"]
    finally:
        LV._Fp32Ops = real
        tower.hook = None
        torch.backends.cudnn.allow_tf32 = start[0]
        torch.set_float32_matmul_precision(start[1])
    return f"B's {len(out['b_after'])} blocks after A's end: TF32 off (from 'highest' and 'high'); rows equal one " \
           f"encode; settings back; control (V7's form): B's blocks read cuDNN TF32 {ctl['b_after'][0][0]}"


# ------------------------------------------------------------------ run
if __name__ == "__main__":
    fails = 0
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    for n, f in tests:
        try:
            msg = f()
            print(f"  {n:<70} ok   {msg or ''}", flush=True)
        except Exception as e:                                     # noqa: BLE001
            import traceback
            fails += 1
            print(f"  {n:<70} FAIL", flush=True)
            traceback.print_exc()
    print(f"{len(tests) - fails} passed" + (f", {fails} FAILED" if fails else ""))
    sys.exit(1 if fails else 0)
