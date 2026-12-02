"""Hy4-flash side-slot multimodal routing, bit-equal side-slot serving, and thread-safe `_Fp32Ops` (SPD-363).

CPU. Run: python tests/test_hy4_side_images.py
"""
from __future__ import annotations

import os
import sys
import threading
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import torch  # noqa: E402

from engine import vision as V  # noqa: E402
from engine.models.hy4_flash import vision as HV  # noqa: E402
from engine.models.hy4_flash.config import config_from_dict  # noqa: E402
from engine.models.hy4_flash.engine import Hy4FlashEngine  # noqa: E402
from engine.models.hy4_flash.serving import Hy4FlashServing  # noqa: E402
from tests.hy4_tiny import TINY, random_weights  # noqa: E402
from server import app  # noqa: E402

HEAD = [100 + (i % 40) for i in range(600)]
PH = 61


def small_vcfg(**kw) -> HV.Hy4VisionConfig:
    base = dict(
        depth=2, hidden_size=256, num_heads=4, intermediate_size=336, out_hidden_size=48,
        patch_size=4, temporal_patch_size=1, spatial_merge_size=2, max_image_size=32,
        in_channels=3, hidden_act="gelu", eps=1e-5, image_token_id=PH, image_start_token_id=60,
        image_end_token_id=59, image_newline_token_id=63, video_token_id=64,
        min_pixels=64, max_pixels=1024, rescale_factor=1.0 / 255.0,
        image_mean=(0.5, 0.5, 0.5), image_std=(0.5, 0.5, 0.5),
    )
    base.update(kw)
    return HV.Hy4VisionConfig(**base)


def random_vit_tensors(c: HV.Hy4VisionConfig, seed: int = 23) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    r = lambda *s, sc=0.15: torch.randn(*s, generator=g, dtype=torch.float32) * sc
    D, I, O, ps, ms = c.hidden_size, c.intermediate_size, c.out_hidden_size, c.patch_size, c.spatial_merge_size
    m_ch = D * ms * ms
    t = {
        "embeddings.patch_embedding.weight": r(D, c.in_channels, ps, ps),
        "embeddings.patch_embedding.bias": r(D),
        "embeddings.position_embedding.weight": r(c.num_positions, D),
        "perceive.norm.weight": 1.0 + r(D, sc=0.05),
        "perceive.proj.0.weight": r(m_ch, D, ms, ms), "perceive.proj.0.bias": r(m_ch),
        "perceive.proj.2.weight": r(O, m_ch, 1, 1), "perceive.proj.2.bias": r(O),
        "perceive.image_newline": r(O),
    }
    for i in range(c.depth):
        p = f"layers.{i}."
        t.update({
            p + "input_layernorm.weight": 1.0 + r(D, sc=0.05), p + "input_layernorm.bias": r(D, sc=0.05),
            p + "post_attention_layernorm.weight": 1.0 + r(D, sc=0.05), p + "post_attention_layernorm.bias": r(D, sc=0.05),
            p + "self_attn.q_proj.weight": r(D, D), p + "self_attn.q_proj.bias": r(D, sc=0.05),
            p + "self_attn.k_proj.weight": r(D, D), p + "self_attn.k_proj.bias": r(D, sc=0.05),
            p + "self_attn.v_proj.weight": r(D, D), p + "self_attn.v_proj.bias": r(D, sc=0.05),
            p + "self_attn.o_proj.weight": r(D, D), p + "self_attn.o_proj.bias": r(D, sc=0.05),
            p + "mlp.dense_h_to_4h.weight": r(I, D), p + "mlp.dense_h_to_4h.bias": r(I, sc=0.05),
            p + "mlp.dense_4h_to_h.weight": r(D, I), p + "mlp.dense_4h_to_h.bias": r(D, sc=0.05),
        })
    return t


def _make_tower(out_dim: int = 32) -> tuple[HV.Hy4VisionConfig, HV.Hy4VisionTower]:
    vc = small_vcfg(out_hidden_size=out_dim, image_token_id=PH, image_start_token_id=60, image_end_token_id=59)
    return vc, HV.Hy4VisionTower(vc, random_vit_tensors(vc), device="cpu", dtype=torch.float32)


def _make_img(vc: HV.Hy4VisionConfig, grid=(1, 4, 6), seed: int = 1) -> HV.Hy4Image:
    g = torch.Generator().manual_seed(seed)
    n_p = grid[0] * grid[1] * grid[2]
    pv = torch.randn(n_p, vc.patch_dim, generator=g, dtype=torch.float32)
    return HV.Hy4Image(pv, grid, V.digest_of(pv, grid), "data")


def _make_serving(cap: int = 256) -> Hy4FlashServing:
    cfg = config_from_dict({"image_token_id": PH, "video_token_id": 64,
                            "text_config": dict(TINY, model_type="hy_v4_flash")}, "tiny")
    W, tables = random_weights(cfg)
    eng = Hy4FlashEngine(cfg, W, tables, dtype=torch.float32, max_len=cap)
    return Hy4FlashServing(eng, cap)


def _side_need(ids, images, max_new=128):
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


def test_hy4_side_image_route_uses_context_key_ids_without_encoding():
    vc, tower = _make_tower()
    imgs = [_make_img(vc, (1, 4, 6), seed=1), _make_img(vc, (1, 6, 6), seed=2)]
    ids = [7, 8, 60, PH, 59, 9, 60, PH, 59, 10]
    saved_v = app.STATE.get("vision")
    saved_side = app.SIDE_IMAGES
    me = {"rank": 0, "t": 0.0, "side": None, "own": False, "rec": None}
    try:
        app.STATE["vision"] = tower
        assert tower.side_images is True
        assert getattr(V.VisionTower, "side_images", None) is None

        keys = app._mm_keys(ids, imgs)
        full, mm = tower.context(ids, imgs)
        assert keys == [int(t) for t in mm.key_ids]
        assert app._mm_rows(len(ids), imgs) == len(keys) == len(full)
        assert tower.stats["images"] == 0, "routing must not encode images"

        r1 = HEAD + [1000 + i for i in range(300)] + [7, 8, 9]
        new = HEAD + [2000 + i for i in range(150)] + [60, PH, 59, 7, 8, 9]
        one = imgs[:1]
        n_rows = len(new) - 1 + one[0].tokens(vc.spatial_merge_size)
        with _Slots(r1) as pool:
            app.SIDE_IMAGES = "on"
            need, why = _side_need(new, one, max_new=256)
            assert need == n_rows + 256 + app.SIDE_MARGIN + app.PLAN_MARGIN, (need, why)
            assert why["n_images"] == 1 and why["n_rows"] == n_rows and "images" not in why, why
            assert "images" not in app._queue_why(pool, why, need, 0.0, me)

            app.SIDE_IMAGES = "off"
            need_off, why_off = _side_need(new, one, max_new=256)
            assert need_off is None and why_off == {"images": True}
            assert "only slot 0" in app._queue_why(pool, why_off, need_off, 0.0, me)

            app.SIDE_IMAGES = "on"
            tower.side_images = False
            try:
                assert app._mm_keys(ids, imgs) is None
                need_f, why_f = _side_need(new, one, max_new=256)
                assert need_f is None and why_f == {"images": True}
                assert "slot 0 only" in app._queue_why(pool, why_f, need_f, 0.0, me)
            finally:
                tower.__dict__.pop("side_images", None)

            # Short placeholder count falls back cleanly to slot 0
            assert app._mm_keys(new, imgs) is None
            need_bad, why_bad = _side_need(new, imgs, max_new=256)
            assert need_bad is None and why_bad == {"images": True}
            assert "did not expand" in app._queue_why(pool, why_bad, need_bad, 0.0, me)
        assert tower.stats["images"] == 0
    finally:
        app.STATE["vision"] = saved_v
        app.SIDE_IMAGES = saved_side
    return f"{len(keys)} key ids, side window {n_rows} rows, 0 images encoded during routing"


def _fwd(s: Hy4FlashServing, ids: list[int], pos: int) -> torch.Tensor:
    return s.forward(torch.tensor(ids, dtype=torch.long), pos)


def _greedy(s: Hy4FlashServing, lg: torch.Tensor, n: int = 4) -> list[torch.Tensor]:
    out = []
    for _ in range(n):
        t = int(lg.view(-1).argmax())
        lg = _fwd(s, [t], s.st.length)
        out.append(lg.clone())
    return out


def test_hy4_side_slot_serves_image_with_slot0_bits():
    vc, tower = _make_tower()
    img = _make_img(vc, (1, 4, 6), seed=7)
    ecache = V.EmbedCache(1 << 20)
    req = [7, 8, 9, 60, PH, 59] + [10 + (i % 15) for i in range(18)]
    req_b = [15, 16, 60, PH, 59] + [20 + (i % 12) for i in range(14)]
    text = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]

    # Reference lone slot 0 runs
    s_ref = _make_serving(256)
    full, mm = tower.context(req, [img], cache=ecache)
    s_ref.mm, s_ref.pos_delta = mm, mm.delta
    want_lg = _fwd(s_ref, full, 0).clone()
    want_dec = _greedy(s_ref, want_lg, 4)

    s_ref_b = _make_serving(256)
    full_b, mm_b = tower.context(req_b, [img], cache=ecache)
    s_ref_b.mm, s_ref_b.pos_delta = mm_b, mm_b.delta
    want_lg_b = _fwd(s_ref_b, full_b, 0).clone()
    want_dec_b = _greedy(s_ref_b, want_lg_b, 4)

    s_ref_t = _make_serving(256)
    want_t_lg = _fwd(s_ref_t, text, 0).clone()
    want_t_next = _fwd(s_ref_t, [int(want_t_lg.view(-1).argmax())], len(text)).clone()

    # 1. Slot 0 holds text while side slot serves image request
    s0 = _make_serving(256)
    e2, _ = s0.side_slot(256)
    assert e2.st is not s0.st
    lg0 = _fwd(s0, text, 0)
    full2, mm2 = tower.context(req, [img], cache=ecache)
    e2.mm, e2.pos_delta = mm2, mm2.delta
    lg2 = _fwd(e2, full2, 0)
    assert s0.mm is None and s0.st.mm is None
    assert torch.equal(lg2, want_lg), "side slot image prefill logits differ from lone slot 0"
    for i, (a, b) in enumerate(zip(_greedy(e2, lg2, 4), want_dec)):
        assert torch.equal(a, b), f"side slot decode step {i} differs"
    assert torch.equal(_fwd(s0, [int(lg0.view(-1).argmax())], len(text)), want_t_next)

    # 2. Two image requests interleaving chunks mid-image-span across slot 0 and side slot
    # Compare against lone runs with the same chunk cut (0-bit diff under prefill_v2=False AND prefill_v2=True!)
    cut_a, cut_b = 7, 5
    for v2 in (False, True):
        s_la = _make_serving(256)
        s_la.fn.prefill_v2 = v2
        fa0, mma0 = tower.context(req, [img], cache=ecache)
        s_la.mm, s_la.pos_delta = mma0, mma0.delta
        _fwd(s_la, fa0[:cut_a], 0)
        want_la = _fwd(s_la, fa0[cut_a:], cut_a).clone()

        s_lb = _make_serving(256)
        s_lb.fn.prefill_v2 = v2
        fb0, mmb0 = tower.context(req_b, [img], cache=ecache)
        s_lb.mm, s_lb.pos_delta = mmb0, mmb0.delta
        _fwd(s_lb, fb0[:cut_b], 0)
        want_lb = _fwd(s_lb, fb0[cut_b:], cut_b).clone()
        want_lb_dec = _greedy(s_lb, want_lb, 4)

        s0_i = _make_serving(256)
        s0_i.fn.prefill_v2 = v2
        e2_i, _ = s0_i.side_slot(256)
        f_a, mm_a = tower.context(req, [img], cache=ecache)
        f_b, mm_b2 = tower.context(req_b, [img], cache=ecache)
        s0_i.mm, s0_i.pos_delta = mm_a, mm_a.delta
        e2_i.mm, e2_i.pos_delta = mm_b2, mm_b2.delta
        _fwd(s0_i, f_a[:cut_a], 0)
        _fwd(e2_i, f_b[:cut_b], 0)
        lg_a = _fwd(s0_i, f_a[cut_a:], cut_a)
        lg_b = _fwd(e2_i, f_b[cut_b:], cut_b)
        assert torch.equal(lg_a, want_la), f"interleaved slot 0 image logits differ (v2={v2})"
        assert torch.equal(lg_b, want_lb), f"interleaved side slot image logits differ (v2={v2})"
        for i, (a, b) in enumerate(zip(_greedy(e2_i, lg_b, 4), want_lb_dec)):
            assert torch.equal(a, b), f"interleaved side slot decode step {i} differs (v2={v2})"
    assert ecache.report()["entries"] == 1
    return f"side slot == lone slot 0 ({len(full)} rows + 4 steps), interleaved v1+v2 chunks bit-equal, cache 1 entry"


def test_hy4_two_encodes_on_two_threads_refcount_fp32ops():
    vc = small_vcfg(depth=3)
    vt = random_vit_tensors(vc, seed=31)

    class Hooked(HV.Hy4VisionTower):
        hook = None

        def _mlp(self, x, p):
            if self.hook is not None:
                self.hook(x, p)
            return super()._mlp(x, p)

    tower = Hooked(vc, vt, device="cpu", dtype=torch.float32)
    img = _make_img(vc, (1, 4, 6), seed=9)
    ref = tower.encode(img.pixel_values, img.grid)

    def _flags():
        return torch.backends.cudnn.allow_tf32, torch.get_float32_matmul_precision()

    start = _flags()
    try:
        for prec in ("highest", "high"):
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision(prec)
            caller = _flags()
            a_in, b_in, a_done = threading.Event(), threading.Event(), threading.Event()
            out: dict = {"b_after": [], "err": []}
            me = threading.local()

            def hook(x, p):
                if getattr(me, "who", None) == "A" and not a_in.is_set():
                    a_in.set()
                    assert b_in.wait(10), "B never entered"
                elif getattr(me, "who", None) == "B":
                    if not b_in.is_set():
                        b_in.set()
                        assert a_done.wait(10), "A never finished"
                    else:
                        out["b_after"].append(_flags())

            def run(who):
                me.who = who
                try:
                    out[who] = tower.encode(img.pixel_values, img.grid)
                except BaseException as e:  # noqa: BLE001
                    out["err"].append(f"{who}: {type(e).__name__}: {e}")
                finally:
                    if who == "A":
                        a_done.set()

            tower.hook = hook
            ta = threading.Thread(target=run, args=("A",))
            ta.start()
            assert a_in.wait(10)
            tb = threading.Thread(target=run, args=("B",))
            tb.start()
            ta.join(20)
            tb.join(20)
            assert not out["err"], out["err"]
            assert out["b_after"] and set(out["b_after"]) == {(False, "highest")}, (prec, out["b_after"])
            assert torch.equal(out["A"], ref) and torch.equal(out["B"], ref)
            assert _flags() == caller
            assert HV._Fp32Ops._inside == 0 and HV._Fp32Ops._saved is None
    finally:
        tower.hook = None
        torch.backends.cudnn.allow_tf32 = start[0]
        torch.set_float32_matmul_precision(start[1])
    return f"concurrent threads kept TF32 off for B ({len(out['b_after'])} blocks), bit-equal, flags restored"


if __name__ == "__main__":
    fails = 0
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    for n, f in tests:
        try:
            msg = f()
            print(f"  {n:<68} ok   {msg or ''}", flush=True)
        except Exception:  # noqa: BLE001
            import traceback
            fails += 1
            print(f"  {n:<68} FAIL", flush=True)
            traceback.print_exc()
    print(f"{len(tests) - fails} passed" + (f", {fails} FAILED" if fails else ""))
    sys.exit(1 if fails else 0)
