"""ENG-595 (round 4, V2, V3 and V4): LingSante-3.1-air-VL's tower by a name map, image processor, rotary positions and
axes (engine/models/lingsante/vision.py) and the shared image context with a model's own layout
(engine/methods/mm_layout.py `LayoutMM`).

The vendor's code (inclusionAI/LingSante-3.1-air-VL at 1f398c93) is not run here; its checks (VR1 processor, VR2
tower and projector on the real weights, VR3 positions, VR4 rotary, all on CPU) are round 4's records. Here, without it:

  1  positions by the vendor's rule, written out by hand: t = s, h = s + row - (H - 1) // 2, w = s + col - (W - 1) // 2,
     text again at s + 1, the delta from t; negative coordinates; images back to back; an image last
                                                                     test_positions_by_hand
  2  the axes: pairs 0..23 alternate h and w (even h), 24..31 read t; a section that does not cover the pairs is
     refused                                                         test_axes
  3  the spans' errors: a span not the grid's rows, spans past the prompt, overlapping spans  test_position_errors
  4  LayoutMM with engine/vision.py's own functions is MMContext: the same positions, delta, axes, and the same
     rows (embeddings and rotary) for a chunk with image rows and one without          test_layout_with_the_shared_functions_is_mmcontext
  5  LayoutMM with the family's functions: its positions, delta and axes are the family's; a chunk without image
     rows is the text path (no rotary rows, positions the rows' t); a chunk across the image gets the image's
     embeddings and mrope_cos_sin of the family's layout, bit for bit                  test_layout_with_the_familys_functions
  6  the processor: grids by the vendor's resize rule (min 4,096 pixels, max 4,194,304, multiples of 32), the
     server's interface, patches in the tower's dtype, a lower --image-max-pixels obeyed and a higher one capped,
     the vendor's preprocessor_config read and another refused                           test_processor
  7  the tower's config from the vendor's VL config.json: the tower's sizes, rows at the text model's width, the
     vision rotary's theta; another tower refused (model type, a merger with a projection, DeepStack, the activation)
                                                                     test_vision_config
  8  the tower by the name map (V2): the vendor's names onto engine/vision.py VisionTower's, every name it reads and
     nothing else, an unmapped name refused; the folder's tower (`load_tower`) is the mapped tower bit for bit
                                                                     test_tower_by_the_name_map
  9  the served tower is fp32 (V2b, ruling R4-S3-2): `load_tower`'s default is fp32 (every tensor, the rows), a
     bf16 tower still loads by argument; `encode` runs with TF32 off for matmul and cuDNN (read inside the tower,
     from TF32 on and from a precision of "high") and gives every setting back; its rows are VisionTower's
                                                                     test_tower_fp32_by_default

CPU. Run: python tests/test_lingsante_vision.py
"""

from __future__ import annotations

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from engine import vision as V  # noqa: E402
from engine.methods.mm_layout import LayoutMM  # noqa: E402
from engine.models.lingsante import vision as LV  # noqa: E402

SECTION = [8, 12, 12]
ROPE = 64                      # qk_rope_head_dim: 32 pairs


def _pos(n, spans, grids):
    p, d = LV.rope_positions(n, spans, grids, 2)
    return p.tolist(), d


def test_positions_by_hand():
    # 3 text rows, an image of 2 x 3 merged rows (grid 1 x 4 x 6), 2 text rows
    p, d = _pos(11, [V.Span(3, 6, 0)], [(1, 4, 6)])
    assert p[0] == [0, 1, 2] + [3] * 6 + [4, 5]
    assert p[1] == [0, 1, 2] + [3, 3, 3, 4, 4, 4] + [4, 5]
    assert p[2] == [0, 1, 2] + [2, 3, 4, 2, 3, 4] + [4, 5]
    assert d == 6 - 11
    # an image first, 5 x 4 merged rows: h and w go below zero
    p, d = _pos(21, [V.Span(0, 20, 0)], [(1, 10, 8)])
    assert p[0] == [0] * 20 + [1]
    assert p[1] == [r - 2 for r in range(5) for _ in range(4)] + [1]
    assert p[2] == [c - 1 for _ in range(5) for c in range(4)] + [1]
    assert d == 2 - 21
    # two images back to back (1 x 1 and 1 x 2 merged), then an image last
    p, d = _pos(7, [V.Span(1, 1, 0), V.Span(2, 2, 1), V.Span(5, 2, 2)], [(1, 2, 2), (1, 2, 4), (1, 4, 2)])
    assert p[0] == [0, 1, 2, 2, 3, 4, 4]
    assert p[1] == [0, 1, 2, 2, 3, 4, 5]
    assert p[2] == [0, 1, 2, 3, 3, 4, 4]
    assert d == 5 - 7
    # no rows; text only
    assert _pos(0, [], []) == ([[], [], []], 0)
    p, d = _pos(4, [], [])
    assert p == [[0, 1, 2, 3]] * 3 and d == 0
    return "text, image first, back to back, image last, text only"


def test_axes():
    ax = LV.rope_axes(ROPE, SECTION)
    assert ax == [1, 2] * 12 + [0] * 8
    for bad in ([8, 12, 11], [8, 12, 13]):
        try:
            LV.rope_axes(ROPE, bad)
        except ValueError:
            continue
        raise AssertionError(f"section {bad} accepted for 32 pairs")
    return "24 h/w alternating, 8 t; mismatched sections refused"


def test_position_errors():
    for spans, grids, n in (([V.Span(0, 5, 0)], [(1, 4, 6)], 8),        # 5 rows for a 2 x 3 grid
                            ([V.Span(2, 6, 0)], [(1, 4, 6)], 6),        # past the prompt
                            ([V.Span(0, 6, 0), V.Span(3, 6, 1)], [(1, 4, 6), (1, 4, 6)], 12)):   # overlap
        try:
            LV.rope_positions(n, spans, grids, 2)
        except ValueError:
            continue
        raise AssertionError(f"accepted {spans} for {n} rows")
    return "three refused"


class _Tower:
    """A tower stand-in: `cfg.spatial_merge_size`, and `encode` giving each merged row a fixed embedding."""

    def __init__(self, hidden=8):
        self.cfg = types.SimpleNamespace(spatial_merge_size=2)
        self.hidden = hidden
        self.calls = 0

    def encode(self, pixel_values, grid):
        self.calls += 1
        n = V.image_tokens(grid, 2)
        g = torch.Generator().manual_seed(int(grid[1]) * 1000 + int(grid[2]))
        return torch.randn(n, self.hidden, generator=g)


class _Eng:
    def __init__(self, theta=6e6, dim=ROPE):
        self.theta, self.dim = theta, dim

    def rope_inv_freq(self):
        return 1.0 / (self.theta ** (torch.arange(0, self.dim, 2, dtype=torch.float32) / self.dim))


def _image(grid, seed):
    pv = torch.randn(grid[0] * grid[1] * grid[2], 1536, generator=torch.Generator().manual_seed(seed))
    return V.Image(pixel_values=pv, grid=grid, digest=V.digest_of(pv, grid))


def _request():
    imgs = [_image((1, 4, 6), 1), _image((1, 6, 4), 2)]
    ids = [5, 6, 7] + [9] * 6 + [8, 8] + [9] * 6 + [4]
    spans = [V.Span(3, 6, 0), V.Span(11, 6, 1)]
    return ids, spans, imgs


def _same_rows(a, b, eng, h, start, T):
    ha, pa, ra = a.rows(eng, h, start, T)
    hb, pb, rb = b.rows(eng, h, start, T)
    assert torch.equal(ha, hb) and torch.equal(pa, pb)
    assert (ra is None) == (rb is None)
    if ra is not None:
        assert torch.equal(ra[0], rb[0]) and torch.equal(ra[1], rb[1])
    return ra is not None


def test_layout_with_the_shared_functions_is_mmcontext():
    ids, spans, imgs = _request()
    cfg = types.SimpleNamespace(rotary_dim=ROPE, mrope_section=[11, 11, 10])
    eng = _Eng()
    a = V.MMContext(ids, spans, imgs, _Tower(), cfg)
    b = LayoutMM(ids, spans, imgs, _Tower(), cfg, positions=V.rope_positions, axes=V.mrope_axes)
    assert torch.equal(a.pos3, b.pos3) and a.delta == b.delta and a.axes == b.axes and a.key_ids == b.key_ids
    h = torch.randn(1, len(ids), 8)
    seen = [_same_rows(a, b, eng, h[:, s:s + T], s, T) for s, T in ((0, 3), (0, len(ids)), (5, 7), (9, 2))]
    assert seen == [False, True, True, False]
    return "positions, delta, axes, key_ids and four chunks' rows equal"


def test_layout_with_the_familys_functions():
    ids, spans, imgs = _request()
    cfg = types.SimpleNamespace(rotary_dim=ROPE, mrope_section=SECTION)
    eng = _Eng()
    tower = _Tower()
    mm = LayoutMM(ids, spans, imgs, tower, cfg, positions=LV.rope_positions, axes=LV.rope_axes)
    p, d = LV.rope_positions(len(ids), spans, [im.grid for im in imgs], 2)
    assert torch.equal(mm.pos3, p) and mm.delta == d and mm.axes == LV.rope_axes(ROPE, SECTION)
    # text rows 0..2: no rotary rows, the rows' t as positions, h untouched
    h = torch.randn(1, len(ids), 8)
    h0, pos, rr = mm.rows(eng, h[:, 0:3], 0, 3)
    assert rr is None and pos.tolist() == [0, 1, 2] and torch.equal(h0, h[:, 0:3]) and tower.calls == 0
    # rows 2..12: one text row, the first image, two text rows, the second image's first row
    h1, pos, (cos, sin) = mm.rows(eng, h[:, 2:13], 2, 11)
    assert pos.tolist() == p[0, 2:13].tolist()
    x0, x1 = tower.encode(None, (1, 4, 6)), tower.encode(None, (1, 6, 4))
    assert torch.equal(h1[0, 1:7], x0) and torch.equal(h1[0, 9:11], x1[0:2])
    assert torch.equal(h1[0, 0], h[0, 2]) and torch.equal(h1[0, 7:9], h[0, 9:11])
    c, s = V.mrope_cos_sin(p[:, 2:13], eng.rope_inv_freq(), torch.tensor(mm.axes))
    assert torch.equal(cos, c) and torch.equal(sin, s)
    # a text row of the chunk: every axis the same, so the 1-D table's row
    f = p[0, 2].float() * eng.rope_inv_freq()
    assert torch.equal(cos[0], torch.cat([f, f]).cos().to(cos.dtype))
    return f"positions {mm.pos3[:, 3:9].tolist()} for the first image, delta {mm.delta}"


def test_processor():
    from PIL import Image as PILImage
    pre = LV.Preprocessor()
    assert pre.merge == 2 and pre.backend == "pil" and type(pre.proc).__name__ == "Qwen2VLImageProcessorPil"
    g = torch.Generator().manual_seed(0)

    def pil(w, h, mode="RGB"):
        a = (torch.rand(h, w, 3, generator=g) * 255).to(torch.uint8).numpy()
        return PILImage.fromarray(a).convert(mode)

    want = {(32, 32): (1, 4, 4), (53, 37): (1, 4, 6), (2300, 2100): (1, 122, 132), (2000, 40): (1, 2, 124),
            (640, 480): (1, 30, 40)}
    for (w, h), grid in want.items():
        im = pre(pil(w, h), source="data")
        assert im.grid == grid, f"{w}x{h}: grid {im.grid}, want {grid}"
        assert im.pixel_values.shape == (grid[1] * grid[2], 3 * 2 * 16 * 16) and im.pixel_values.dtype == torch.float32
        assert im.tokens(2) == grid[1] * grid[2] // 4 <= 4096 and im.source == "data"
    gray = pre(pil(333, 517, "L"))
    assert gray.grid == (1, 32, 20)
    # the tower's dtype: the same patches, cast
    im = pil(53, 37)
    a, b = LV.Preprocessor()(im), LV.Preprocessor(dtype=torch.bfloat16)(im)
    assert b.pixel_values.dtype == torch.bfloat16 and torch.equal(b.pixel_values, a.pixel_values.to(torch.bfloat16))
    # --image-max-pixels lowers the cap and never raises it
    big = pil(2300, 2100)
    assert LV.Preprocessor(max_pixels=1 << 20)(big).grid == (1, 60, 66)
    assert LV.Preprocessor(max_pixels=1 << 24)(big).grid == (1, 122, 132)
    # the vendor's file as data
    conf = dict(LV.PROCESSING, auto_map={}, image_processor_type="BailingMM2ImageProcessor", image_token="<|image_pad|>",
                video_token="<|video_pad|>", use_interleaved_frame_timestamp=True,
                processor_class="BailingMM2Processor")
    assert LV.processing_from(conf) == LV.PROCESSING
    for bad in ({"image_processor_type": "Qwen2VLImageProcessor"}, {"do_center_crop": True}):
        try:
            LV.processing_from({**conf, **bad})
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")
    return f"{len(want) + 1} grids; dtype cast; cap lowered, not raised; config read, two refused"


# ------------------------------------------------------------------ the tower (V2)
#: the vendor's VL config.json at 1f398c93 (the vision folder's vl-config.json): the keys the tower reads
VL = {"model_type": "bailing_moe_v3_vl", "image_token_id": 157157, "video_token_id": 156909,
      "vision_start_token_id": 157158, "vision_end_token_id": 157159, "mrope_section": [8, 12, 12],
      "text_config": {"hidden_size": 2560},
      "vision_config": {"model_type": "qwen3_moe_vit", "depth": 27, "hidden_size": 1152, "hidden_act": "gelu_pytorch_tanh",
                        "intermediate_size": 4304, "num_heads": 16, "in_channels": 3, "patch_size": 16,
                        "spatial_merge_size": 2, "temporal_patch_size": 2, "out_hidden_size": 4096,
                        "num_position_embeddings": 2304, "initializer_range": 0.02, "disable_merger_proj": True}}


def test_vision_config():
    c = LV.vision_config(VL)
    assert (c.depth, c.hidden_size, c.num_heads, c.intermediate_size, c.patch_size, c.temporal_patch_size,
            c.spatial_merge_size, c.in_channels, c.num_position_embeddings) == (27, 1152, 16, 4304, 16, 2, 2, 3, 2304)
    # the rows leave the projector at the text model's width; the vendor's out_hidden_size (4,096) is no output's
    assert c.out_hidden_size == 2560 and c.hidden_act == "gelu_pytorch_tanh" and c.rope_theta == 10000.0
    assert (c.image_token_id, c.vision_start_token_id, c.vision_end_token_id) == (157157, 157158, 157159)
    assert c.deepstack == [] and c.head_dim == 72 and c.patch_dim == 1536
    for bad in ({"model_type": "qwen2_vit"}, {"disable_merger_proj": False}, {"deepstack_visual_indexes": [8]},
                {"hidden_act": "silu"}):
        try:
            LV.vision_config({**VL, "vision_config": {**VL["vision_config"], **bad}})
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")
    return "the vendor's config read, four other towers refused"


def _vendor_tensors(cfg, text_h, seed=0):
    """Random tensors of a tower under the vendor's names (`model.visual.*`, `linear_proj.0/2`), its shapes."""
    g = torch.Generator().manual_seed(seed)
    D, I, P = cfg.hidden_size, cfg.intermediate_size, cfg.patch_size

    def r(*shape, s=0.1):
        return (torch.randn(*shape, generator=g) * s).to(torch.bfloat16)
    t = {"model.visual.patch_embed.proj.weight": r(D, cfg.in_channels, cfg.temporal_patch_size, P, P),
         "model.visual.patch_embed.proj.bias": r(D), "model.visual.pos_embed.weight": r(cfg.num_position_embeddings, D),
         "model.visual.merger.norm.weight": 1 + r(D), "model.visual.merger.norm.bias": r(D),
         "linear_proj.0.weight": r(text_h, 4 * D), "linear_proj.0.bias": r(text_h),
         "linear_proj.2.weight": r(text_h, text_h), "linear_proj.2.bias": r(text_h)}
    for i in range(cfg.depth):
        p = f"model.visual.blocks.{i}."
        t.update({p + "norm1.weight": 1 + r(D), p + "norm1.bias": r(D), p + "norm2.weight": 1 + r(D),
                  p + "norm2.bias": r(D), p + "attn.qkv.weight": r(3 * D, D), p + "attn.qkv.bias": r(3 * D),
                  p + "attn.proj.weight": r(D, D), p + "attn.proj.bias": r(D), p + "mlp.linear_fc1.weight": r(I, D),
                  p + "mlp.linear_fc1.bias": r(I), p + "mlp.linear_fc2.weight": r(D, I), p + "mlp.linear_fc2.bias": r(D)})
    return t


def test_tower_by_the_name_map():
    import json
    import tempfile
    from safetensors.torch import save_file
    vc = {**VL["vision_config"], "depth": 2, "hidden_size": 64, "num_heads": 2, "intermediate_size": 96,
          "patch_size": 4, "num_position_embeddings": 16}
    conf = {**VL, "text_config": {"hidden_size": 48}, "vision_config": vc}
    cfg = LV.vision_config(conf)
    vt = _vendor_tensors(cfg, 48)
    mapped = LV.tower_tensors(vt)
    tower = V.VisionTower(cfg, mapped, device="cpu", dtype=torch.float32)
    # every name the tower reads, nothing else: the map is the whole difference
    assert sorted(mapped) == sorted(tower._required()) and len(mapped) == len(vt)
    assert torch.equal(mapped["merger.linear_fc1.weight"], vt["linear_proj.0.weight"])
    assert torch.equal(mapped["merger.linear_fc2.bias"], vt["linear_proj.2.bias"])
    assert torch.equal(mapped["blocks.1.attn.qkv.weight"], vt["model.visual.blocks.1.attn.qkv.weight"])
    try:
        LV.tower_tensors({**vt, "model.language_model.embed.weight": vt["linear_proj.0.bias"]})
    except ValueError:
        pass
    else:
        raise AssertionError("an unmapped name was taken")
    try:
        V.VisionTower(cfg, {k: v for k, v in mapped.items() if k != "merger.linear_fc2.weight"}, device="cpu")
    except RuntimeError:
        pass
    else:
        raise AssertionError("a missing projector weight was taken")
    # the folder's form: load_tower reads vision.safetensors and vl-config.json, rows at the text model's width
    with tempfile.TemporaryDirectory() as d:
        save_file(vt, os.path.join(d, LV.TOWER_FILE))
        with open(os.path.join(d, LV.CONFIG_FILE), "w") as f:
            json.dump(conf, f)
        t32 = LV.load_tower(d, device="cpu", dtype=torch.float32)
        t16 = LV.load_tower(d, device="cpu", dtype=torch.bfloat16)
    g = torch.Generator().manual_seed(1)
    grid = (1, 4, 6)
    px = torch.randn(24, cfg.patch_dim, generator=g)
    a, b = tower.encode(px, grid), t32.encode(px, grid)
    assert a.shape == (6, 48) and torch.equal(a, b), "load_tower is the mapped tower"
    c = t16.encode(px, grid)
    assert c.dtype == torch.bfloat16 and c.shape == (6, 48)
    return "the vendor's names onto VisionTower's, one refused, a missing one refused; the folder's tower equal"


def _flags():
    b = torch.backends
    return (b.cuda.matmul.allow_tf32, b.cudnn.allow_tf32, torch.get_float32_matmul_precision(),
            b.cuda.matmul.fp32_precision, b.cudnn.conv.fp32_precision, b.cudnn.rnn.fp32_precision)


def test_tower_fp32_by_default():
    import inspect
    import json
    import tempfile
    from safetensors.torch import save_file
    assert inspect.signature(LV.load_tower).parameters["dtype"].default is torch.float32
    vc = {**VL["vision_config"], "depth": 2, "hidden_size": 64, "num_heads": 2, "intermediate_size": 96,
          "patch_size": 4, "num_position_embeddings": 16}
    conf = {**VL, "text_config": {"hidden_size": 48}, "vision_config": vc}
    cfg = LV.vision_config(conf)
    vt = {k: v.to(torch.bfloat16) for k, v in _vendor_tensors(cfg, 48).items()}     # stored bf16, as released
    seen = []

    class Seen(LV.Tower):                       # reads the flags inside the tower's own forward
        def _mlp(self, x, p):
            seen.append(_flags()[:3])
            return super()._mlp(x, p)

    with tempfile.TemporaryDirectory() as d:
        save_file(vt, os.path.join(d, LV.TOWER_FILE))
        with open(os.path.join(d, LV.CONFIG_FILE), "w") as f:
            json.dump(conf, f)
        t32 = LV.load_tower(d, device="cpu")
        t16 = LV.load_tower(d, device="cpu", dtype=torch.bfloat16)
    assert isinstance(t32, LV.Tower) and isinstance(t32, V.VisionTower)
    assert t32.dtype == torch.float32 and all(v.dtype == torch.float32 for v in t32.t.values())
    assert t16.dtype == torch.bfloat16 and all(v.dtype == torch.bfloat16 for v in t16.t.values())
    g = torch.Generator().manual_seed(2)
    grid = (1, 4, 6)
    px = torch.randn(24, cfg.patch_dim, generator=g)
    a = t32.encode(px, grid)
    assert a.dtype == torch.float32 and a.shape == (6, 48)
    assert t16.encode(px, grid).dtype == torch.bfloat16
    # the same arithmetic as the shared tower's: the subclass only sets the flags
    ref = V.VisionTower(cfg, LV.tower_tensors(vt), device="cpu", dtype=torch.float32).encode(px, grid)
    assert torch.equal(a, ref), "Tower is VisionTower's rows"
    # TF32 off inside, every setting back after: from TF32 on (legacy flags) and from a precision of "high"
    tower = Seen(cfg, LV.tower_tensors(vt), device="cpu", dtype=torch.float32)
    b = torch.backends
    start = _flags()
    try:
        for setup in (lambda: None,
                      lambda: setattr(b.cuda.matmul, "allow_tf32", True),
                      lambda: torch.set_float32_matmul_precision("high")):
            setup()
            b.cudnn.allow_tf32 = True
            before = _flags()
            seen.clear()
            assert torch.equal(tower.encode(px, grid), ref)
            assert len(seen) == cfg.depth and set(seen) == {(False, False, "highest")}, seen
            assert _flags() == before, (before, _flags())
    finally:
        torch.set_float32_matmul_precision(start[2])
        b.cudnn.allow_tf32 = start[1]
    return "fp32 by default (tensors, rows), bf16 by argument; TF32 off inside from 3 states, all given back"


# ------------------------------------------------------------------ run
if __name__ == "__main__":
    fails = 0
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        try:
            print(f"  {name:<54} ok   {fn() or ''}", flush=True)
        except AssertionError as e:
            fails += 1
            print(f"  {name:<54} FAIL {e}", flush=True)
    print(f"{len(tests) - fails} passed" + (f", {fails} FAILED" if fails else ""))
    sys.exit(1 if fails else 0)
