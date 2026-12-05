"""ENG-595 (round 4, V7): LingSante-3.1-air-VL's image requests on the generic serving object: the family's tower
through the server's own vision loader, the request's context onto the state, and every prompt chunk of an image
request inside the context it reads (the V2V5V6 review's MINOR 2).

On the tiny model (tests/families/lingsante.py) and a tiny tower in the vision folder's form (random weights under the
vendor's names, tests/test_lingsante_vision.py), CPU, the server's functions called as they are (server/ unedited):

  1  the hooks: the record's `vision` gives the server's `ctx.vision` pair; no vision/ folder is no tower; a folder
     whose rows, rotary or placeholder are not this language model's is refused; through server/app.py
     `_load_vision` the tower is the family's fp32 `Tower`, its processor the family's on the folder's values, its
     warm-up run; `--vision off` loads none                            test_the_hooks_through_the_servers_loader
  2  build.serve hands the record's hooks to `ctx.vision` and marks "vision"; a record without them, or a loader
     without `ctx.vision`, does not                                     test_serve_calls_ctx_vision
  3  an image request through the object: server/app.py `_mm_prompt` builds the context by the tower's own
     `context` (LayoutMM with the family's positions and axes, the placeholder expanded); the object's prompt
     equals the bare runtime with the context on its state, and so do the prompt cut inside the image and the
     prompt fed one row at a time (a one-row pass inside the prompt is a prompt chunk)
                                                                        test_an_image_request_through_the_object
  4  rows past the prompt (MINOR 2): the bare runtime refuses a chunk past the context's rows (the control); through
     the object a hidden forward after the prompt and decode steps, and a pass that starts inside the prompt and
     runs past it, run and equal the text path at index + delta and a cold read of the whole sequence
                                                                        test_rows_past_the_prompt
  5  a later turn on the same state: the next request (the same image, the answer, a new question) resumed at the
     state's length with its own context, and the same turn as text at the first request's delta, equal a cold read
     of the whole second prompt                                         test_a_later_turn_on_the_same_state
  6  text requests: with no images the state holds no context and the object is the bare runtime; a description
     without an image op still refuses a pass with images, and serves text again once they are cleared
                                                                        test_text_requests_are_unchanged

CPU. Run: python tests/test_lingsante_vision_serving.py
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import torch  # noqa: E402

from engine.methods.passes.runtime import Runtime  # noqa: E402
from engine.methods.serving import build as B  # noqa: E402
from engine.methods.serving.serving import Serving  # noqa: E402
from engine.models.lingsante import describe as D  # noqa: E402
from engine.models.lingsante import vision as LV  # noqa: E402
from families import lingsante as FL  # noqa: E402

NS = types.SimpleNamespace
ML = 160
PH = 100                                  # the tiny model's image placeholder (inside its vocabulary of 128)
#: a tiny tower in the vision folder's form: test_lingsante_vision.py's VL with small sizes, rows at the tiny model's
#: width, its rotary (qk_rope_head_dim 16: 8 pairs, the split 2 + 3 + 3), the placeholder inside the vocabulary
VISION = {"depth": 2, "hidden_size": 32, "num_heads": 2, "intermediate_size": 48, "patch_size": 4,
          "num_position_embeddings": 16}
PROCESSING = {"min_pixels": 64, "max_pixels": 4096, "patch_size": 4, "temporal_patch_size": 2, "merge_size": 2,
              "image_mean": [0.48145466, 0.4578275, 0.40821073], "image_std": [0.26862954, 0.26130258, 0.27577711],
              "image_processor_type": "BailingMM2ImageProcessor", "processor_class": "BailingMM2Processor"}
TEXT_A = [5, 9, 31, 17]
TEXT_B = [22, 3, 40, 41, 12, 7]


def _conf():
    from test_lingsante_vision import VL
    return {**VL, "image_token_id": PH, "mrope_section": [2, 3, 3],
            "text_config": {"hidden_size": FL.config().hidden_size, "qk_rope_head_dim": FL.config().qk_rope_head_dim},
            "vision_config": {**VL["vision_config"], **VISION}}


def _pack(conf=None, processing=True) -> str:
    """A pack directory with a vision/ folder holding the tiny tower (the bucket's layout)."""
    from safetensors.torch import save_file
    from test_lingsante_vision import _vendor_tensors
    conf = conf or _conf()
    d = tempfile.mkdtemp(prefix="lingsante-v7-")
    v = os.path.join(d, LV.VISION_DIR)
    os.makedirs(v)
    t = _vendor_tensors(LV.vision_config(conf), conf["text_config"]["hidden_size"], seed=3)
    # the rows at the scale of the tiny model's embeddings, so the image moves the answer without swamping it
    for k in ("linear_proj.2.weight", "linear_proj.2.bias"):
        t[k] = (t[k].float() * 0.05).to(t[k].dtype)
    save_file(t, os.path.join(v, LV.TOWER_FILE))
    with open(os.path.join(v, LV.CONFIG_FILE), "w") as f:
        json.dump(conf, f)
    if processing:
        with open(os.path.join(v, LV.PREPROCESSOR_FILE), "w") as f:
            json.dump(PROCESSING, f)
    return d


class _State:
    """server/app.py's STATE for one test, given back after it."""

    def __enter__(self):
        from server import app
        self.app, self.saved = app, dict(app.STATE)
        return app

    def __exit__(self, *exc):
        self.app.STATE.clear()
        self.app.STATE.update(self.saved)
        return False


def _load(app, d, *extra):
    a = app.parser().parse_args(["--model", d, *extra])
    tower_of, config_of = D.FAMILY.vision(d, FL.config(), "cpu")
    app._load_vision(a, d, tower_of, config_of)


def _image(app, w=40, h=24, seed=0):
    from PIL import Image as PILImage
    g = torch.Generator().manual_seed(seed)
    px = (torch.rand(h, w, 3, generator=g) * 255).to(torch.uint8).numpy()
    return app.STATE["image_pre"](PILImage.fromarray(px), source="test")


_RT: dict = {}


def _rt() -> Runtime:
    if "rt" not in _RT:
        _RT["rt"] = FL.runtime(max_len=ML)
    return _RT["rt"]


def _srv() -> Serving:
    return Serving(_rt(), ML, FL.family(), FL.config())


def _equal(a, b, what):
    assert a.shape == b.shape and torch.equal(a, b), f"{what}: differs"


def _bare(toks, mm, delta, chunk=None):
    """The bare runtime over `toks` with `mm` on its state: (last logits, every final row)."""
    rt = _rt()
    st = rt.new_state(ML)
    st.mm, st.delta = mm, delta
    lg = rt.prompt(st, toks, head="last", chunk=chunk)
    return lg.view(1, 1, -1), st.hidden.clone()


def _request(app, text, images):
    app.STATE["engine"] = app.STATE.get("engine") or _srv()     # what `_vision_context` hands a tower's context
    full, mm = app._mm_prompt(torch.tensor(text, dtype=torch.long), images)
    return [int(t) for t in full.tolist()], mm


# ------------------------------------------------------------------ 1, 2: the hooks
def test_the_hooks_through_the_servers_loader():
    d = _pack()
    bare = tempfile.mkdtemp(prefix="lingsante-v7-text-")
    try:
        tower_of, config_of = D.FAMILY.vision(d, FL.config(), "cpu")
        vcfg = config_of(d)
        assert vcfg.out_hidden_size == FL.config().hidden_size and vcfg.image_token_id == PH
        assert D.FAMILY.vision(bare, FL.config(), "cpu")[1](bare) is None, "no vision/ folder: no tower"
        for over, why in (({"text_config": {"hidden_size": 48, "qk_rope_head_dim": 16}}, "rows"),
                          ({"text_config": {"hidden_size": 64, "qk_rope_head_dim": 32}, "mrope_section": [4, 6, 6]},
                           "rotary"),
                          ({"image_token_id": 157157}, "placeholder")):
            d2 = _pack({**_conf(), **over})
            try:
                D.FAMILY.vision(d2, FL.config(), "cpu")[1](d2)
            except ValueError as e:
                assert "not this language model's tower" in str(e), e
            else:
                raise AssertionError(f"a tower of other {why} was taken")
            finally:
                shutil.rmtree(d2, ignore_errors=True)
        with _State() as app:
            _load(app, d)
            tower, pre = app.STATE["vision"], app.STATE["image_pre"]
            assert isinstance(tower, LV.Tower) and tower.dtype == torch.float32
            assert tower.text_rope.rotary_dim == 16 and tower.text_rope.mrope_section == [2, 3, 3]
            assert isinstance(pre, LV.Preprocessor) and pre.processing["patch_size"] == 4
            assert pre.processing["max_pixels"] == 4096 and pre.dtype == torch.float32
            assert tower.stats["images"] == 0 and app.STATE.get("image_cache") is not None
            img = _image(app)
            assert img.grid == (1, 6, 10) and img.pixel_values.dtype == torch.float32
            assert img.pixel_values.shape == (60, tower.cfg.patch_dim)
        with _State() as app:
            app.STATE.pop("vision", None)
            _load(app, d, "--vision", "off")
            assert app.STATE.get("vision") is None, "--vision off loaded a tower"
    finally:
        shutil.rmtree(d, ignore_errors=True)
        shutil.rmtree(bare, ignore_errors=True)
    return "the record's pair; no folder no tower; 3 other towers refused; _load_vision: fp32 Tower, the family's " \
           "processor on the folder's values, warmed; --vision off none"


def test_serve_calls_ctx_vision():
    import dataclasses
    import test_serving_generic as G
    calls = []

    class Ctx(G._Ctx):
        def vision(self, path, tower_of=None, config_of=None):
            calls.append((path, tower_of, config_of))

    d = _pack()
    try:
        ctx = Ctx()
        fam = FL.family(tokenizer=lambda p: None)
        m = B.serve(NS(model=d, max_len=ML, drafter="none", corpus=None, k=0, store_entry_gb=B.SERVER_STORE_ENTRY_GB),
                    ctx, fam)
        assert len(calls) == 1 and calls[0][0] == d and callable(calls[0][1]) and calls[0][2](d) is not None
        assert ctx.marks == ["weights", "engine", "vision", "drafters"] and isinstance(m["engine"], Serving)
        calls.clear()
        ctx = Ctx()
        B.serve(NS(model=d, max_len=ML, drafter="none", corpus=None, k=0, store_entry_gb=B.SERVER_STORE_ENTRY_GB),
                ctx, dataclasses.replace(fam, vision=None))
        assert not calls and ctx.marks == ["weights", "engine", "drafters"]
        ctx = G._Ctx()                       # a loader without ctx.vision
        B.serve(NS(model=d, max_len=ML, drafter="none", corpus=None, k=0, store_entry_gb=B.SERVER_STORE_ENTRY_GB),
                ctx, fam)
        assert ctx.marks == ["weights", "engine", "drafters"]
    finally:
        shutil.rmtree(d, ignore_errors=True)
    return "the hooks to ctx.vision, 'vision' marked; none without the record's hooks or the loader's ctx.vision"


# ------------------------------------------------------------------ 3: an image request
def test_an_image_request_through_the_object():
    from engine.methods.mm_layout import LayoutMM
    d = _pack()
    try:
        with _State() as app:
            _load(app, d)
            img = _image(app)
            full, mm = _request(app, TEXT_A + [PH] + TEXT_B, [img])
            n_img = img.tokens(2)
            assert isinstance(mm, LayoutMM) and mm.n == len(full) == len(TEXT_A) + n_img + len(TEXT_B)
            assert full[len(TEXT_A):len(TEXT_A) + n_img] == [PH] * n_img and mm.n_text == len(TEXT_A) + 1 + len(TEXT_B)
            pos3, delta = LV.rope_positions(mm.n, mm.spans, [img.grid], 2)
            assert torch.equal(mm.pos3, pos3) and mm.delta == delta < 0, "the family's positions"
            assert mm.axes == LV.rope_axes(16, [2, 3, 3])
            want_lg, want_h = _bare(full, mm, mm.delta)
            # the rows landed: the placeholders' own rows give another answer
            assert not torch.equal(_bare(full, None, 0)[1], want_h)
            s = _srv()
            s.mm, s.pos_delta = mm, mm.delta
            assert s.st.mm is mm and s.mm is mm
            _equal(s.forward(full, 0), want_lg, "the whole prompt")
            _equal(s.hidden_post_norm[0], want_h, "its final rows")
            k = len(TEXT_A) + 5                      # a cut inside the image's rows
            s = _srv()
            s.mm, s.pos_delta = mm, mm.delta
            s.forward(full[:k], 0)
            h0 = s.hidden_post_norm[0].clone()
            _equal(s.forward(full[k:], k), want_lg, "cut inside the image")
            _equal(torch.cat([h0, s.hidden_post_norm[0]]), want_h, "cut inside the image, the rows")
            s = _srv()
            s.mm, s.pos_delta = mm, mm.delta
            rows = []
            for i in range(len(full)):
                lg = s.forward(full[i:i + 1], i)
                rows.append(s.hidden_post_norm[0].clone())
            assert s.stats["decode_steps"] == 0, "a row inside the prompt ran as a decode step"
            _equal(lg, want_lg, "one row at a time")
            _equal(torch.cat(rows), want_h, "one row at a time, the rows")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    return f"{len(full)} rows ({img.tokens(2)} of the image, delta {mm.delta}): whole, cut at {k} and row by row " \
           "equal the bare runtime"


# ------------------------------------------------------------------ 4: rows past the prompt (MINOR 2)
def test_rows_past_the_prompt():
    d = _pack()
    extra = [33, 44, 55, 66]
    try:
        with _State() as app:
            _load(app, d)
            img = _image(app, seed=1)
            full, mm = _request(app, TEXT_A + [PH] + TEXT_B, [img])
            n = mm.n
            # the control: the op refuses a chunk past the context's rows on the bare runtime
            rt = _rt()
            st = rt.new_state(ML)
            st.mm, st.delta = mm, mm.delta
            rt.prompt(st, full)
            try:
                rt.prompt(st, extra)
            except ValueError as e:
                assert "past the prompt" in str(e), e
            else:
                raise AssertionError("a chunk past the context ran on the bare runtime")
            # a prompt, two decode steps, then a hidden forward of 4 rows with the images still set
            s = _srv()
            s.mm, s.pos_delta = mm, mm.delta
            s.forward(full, 0)
            for t in (12, 13):
                s.forward([t], s.st.length)
            L = s.st.length
            got = s.forward(extra, L)
            assert s.st.mm is None, "rows past the prompt read a context"
            twin = _srv()
            twin.mm, twin.pos_delta = mm, mm.delta
            twin.forward(full, 0)
            for t in (12, 13):
                twin.forward([t], twin.st.length)
            twin.mm = None                              # the text path at index + delta
            _equal(got, twin.forward(extra, L), "past the prompt against text at index + delta")
            # a pass from inside the prompt past it, against the prompt and then the rows
            k = len(TEXT_A) + 3
            a = _srv()
            a.mm, a.pos_delta = mm, mm.delta
            a.forward(full[:k], 0)
            h0 = a.hidden_post_norm[0].clone()
            lg_a = a.forward(full[k:] + extra, k)
            assert a.st.mm is not mm and a.st.mm.n == n + len(extra) and a.st.mm.base is mm
            b = _srv()
            b.mm, b.pos_delta = mm, mm.delta
            b.forward(full, 0)
            hb = b.hidden_post_norm[0].clone()
            lg_b = b.forward(extra, n)
            _equal(lg_a, lg_b, "inside to past, the last row")
            _equal(torch.cat([h0, a.hidden_post_norm[0]]), torch.cat([hb, b.hidden_post_norm[0]]), "inside to past, the rows")
            # and both are a cold read of the whole sequence with its own context
            full2, mm2 = _request(app, TEXT_A + [PH] + TEXT_B + extra, [img])
            assert full2 == full + extra and mm2.delta == mm.delta
            cold_lg, cold_h = _bare(full2, mm2, mm2.delta)
            _equal(lg_a, cold_lg, "a cold read of the whole")
            _equal(torch.cat([h0, a.hidden_post_norm[0]]), cold_h, "a cold read of the whole, the rows")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    return f"the bare runtime refuses rows past {n}; through the object a hidden forward after 2 decode steps is the " \
           f"text path at delta {mm.delta}, and a pass from {k} to {n + len(extra)} equals the prompt then the rows " \
           "and a cold read"


# ------------------------------------------------------------------ 5: a later turn
def test_a_later_turn_on_the_same_state():
    d = _pack()
    try:
        with _State() as app:
            _load(app, d)
            img = _image(app, seed=2)
            text1 = TEXT_A + [PH] + TEXT_B
            full1, mm1 = _request(app, text1, [img])
            s = _srv()
            s.mm, s.pos_delta = mm1, mm1.delta
            lg = s.forward(full1, 0)
            gen = []
            for _ in range(3):
                t = int(lg.view(-1).argmax())
                gen.append(t)
                lg = s.forward([t], s.st.length)
            L = s.st.length
            assert L == len(full1) + 3
            # the next request: the conversation so far, the answer and a new question; the same image
            text2 = text1 + gen + [8, 14, 63]
            full2, mm2 = _request(app, text2, [img])
            assert full2[:L] == full1 + gen and mm2.delta == mm1.delta
            cold_lg, cold_h = _bare(full2, mm2, mm2.delta)
            s.mm, s.pos_delta = mm2, mm2.delta
            _equal(s.forward(full2[L:], L), cold_lg, "the next turn resumed with its context")
            _equal(s.hidden_post_norm[0], cold_h[L:], "the next turn's rows")
            # the same turn as a text continuation (images not resent: no context, the first request's delta)
            t2 = _srv()
            t2.mm, t2.pos_delta = mm1, mm1.delta
            t2.forward(full1, 0)
            for t in gen:
                t2.forward([t], t2.st.length)
            t2.mm, t2.pos_delta = None, mm1.delta
            _equal(t2.forward(full2[L:], L), cold_lg, "the next turn as text at delta")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    return f"turn 2 resumed at {L} of {len(full2)} rows, with its own context and as text at delta {mm1.delta}: " \
           "a cold read's bits"


# ------------------------------------------------------------------ 6: text requests
def test_text_requests_are_unchanged():
    import test_serving_generic as G
    prompt = TEXT_A + TEXT_B + [60, 2, 19]
    s = _srv()
    lg = s.forward(prompt, 0)
    assert s.mm is None and getattr(s.st, "mm", None) is None
    want_lg, want_h = _bare(prompt, None, 0)
    _equal(lg, want_lg, "a text prompt")
    _equal(s.hidden_post_norm[0], want_h, "a text prompt's rows")
    rt = _rt()
    st = rt.new_state(ML)
    rt.prompt(st, prompt)
    rb = rt.decode(12, st)
    _equal(s.forward([12], len(prompt)), rb["logits"][:1].view(1, 1, -1), "a decode step")
    assert s.stats["decode_steps"] == 1
    q = G._srv()
    q.mm = NS(n=4, spans=[], pos3=torch.zeros(3, 4, dtype=torch.long), axes=[])
    try:
        q.forward(G.PROMPT, 0)
    except ValueError as e:
        assert "text only" in str(e), e
    else:
        raise AssertionError("a description without an image op took a pass with images")
    q.mm = None
    q.restart()
    q.forward(G.PROMPT, 0)
    return "no context on the state, the bare runtime's prompt and decode bits; a text-only description refuses " \
           "images and serves text after"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
