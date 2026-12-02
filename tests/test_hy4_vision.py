"""Hy4-flash's vision path (`engine/models/hy4_flash/vision.py`): processor, 27-block ViT + `perceive`
merger (plain and EXL3-padded), 3D mRoPE positions with `image_newline`, and `Hy4FlashEngine` / `DFlyHead`
/ `Hy4FlashServing` integration across chunked prefill, decode, tree verify, multi-lane verify, and caches.

Run: python tests/test_hy4_vision.py
"""

from __future__ import annotations

import itertools
import json
import os
import sys
import tempfile
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import test_forward_tree as T  # noqa: E402,F401  (CPU environment before engine imports)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from engine import cache  # noqa: E402
from engine.models.hy4_flash import vision as HV  # noqa: E402
from engine.models.hy4_flash.config import config_from_dict  # noqa: E402
from engine.models.hy4_flash.dfly import DFlyHead  # noqa: E402
from engine.models.hy4_flash.engine import Hy4FlashEngine  # noqa: E402
from engine.models.hy4_flash.ref import Hy4FlashRef, Hy4State  # noqa: E402
from engine.models.hy4_flash.serving import Hy4FlashServing  # noqa: E402
from engine.vision import EmbedCache, digest_of, expand  # noqa: E402
from tests.hy4_tiny import TINY, random_weights  # noqa: E402
from tests.test_hy4_dfly import TOP as DFLY_TOP, dfly_weights  # noqa: E402

G = torch.Generator().manual_seed(17)


def small_vcfg(**kw) -> HV.Hy4VisionConfig:
    base = dict(
        depth=2,
        hidden_size=256,
        num_heads=4,
        intermediate_size=336,       # non-multiple of 128 -> pads to 384 in EXL3, just like 4304 -> 4352!
        out_hidden_size=48,          # matches tiny_config().hidden_size
        patch_size=4,
        temporal_patch_size=1,
        spatial_merge_size=2,
        max_image_size=32,           # position_edge = 8, num_positions = 65
        in_channels=3,
        hidden_act="gelu",
        eps=1e-5,
        image_token_id=61,
        image_start_token_id=60,
        image_end_token_id=62,
        image_newline_token_id=63,
        video_token_id=64,
        min_pixels=64,
        max_pixels=1024,
        rescale_factor=1.0 / 255.0,
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.5, 0.5, 0.5),
    )
    base.update(kw)
    return HV.Hy4VisionConfig(**base)


def random_vit_tensors(c: HV.Hy4VisionConfig, seed: int = 23) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)

    def r(*shape, scale: float = 0.15):
        return torch.randn(*shape, generator=g, dtype=torch.float32) * scale

    D, I, O, ps, ms = c.hidden_size, c.intermediate_size, c.out_hidden_size, c.patch_size, c.spatial_merge_size
    m_ch = D * ms * ms
    t = {
        "embeddings.patch_embedding.weight": r(D, c.in_channels, ps, ps),
        "embeddings.patch_embedding.bias": r(D),
        "embeddings.position_embedding.weight": r(c.num_positions, D),
        "perceive.norm.weight": 1.0 + r(D, scale=0.05),
        "perceive.proj.0.weight": r(m_ch, D, ms, ms),
        "perceive.proj.0.bias": r(m_ch),
        "perceive.proj.2.weight": r(O, m_ch, 1, 1),
        "perceive.proj.2.bias": r(O),
        "perceive.image_newline": r(O),
    }
    for i in range(c.depth):
        p = f"layers.{i}."
        t.update({
            p + "input_layernorm.weight": 1.0 + r(D, scale=0.05),
            p + "input_layernorm.bias": r(D, scale=0.05),
            p + "post_attention_layernorm.weight": 1.0 + r(D, scale=0.05),
            p + "post_attention_layernorm.bias": r(D, scale=0.05),
            p + "self_attn.q_proj.weight": r(D, D),
            p + "self_attn.q_proj.bias": r(D, scale=0.05),
            p + "self_attn.k_proj.weight": r(D, D),
            p + "self_attn.k_proj.bias": r(D, scale=0.05),
            p + "self_attn.v_proj.weight": r(D, D),
            p + "self_attn.v_proj.bias": r(D, scale=0.05),
            p + "self_attn.o_proj.weight": r(D, D),
            p + "self_attn.o_proj.bias": r(D, scale=0.05),
            p + "mlp.dense_h_to_4h.weight": r(I, D),
            p + "mlp.dense_h_to_4h.bias": r(I, scale=0.05),
            p + "mlp.dense_4h_to_h.weight": r(D, I),
            p + "mlp.dense_4h_to_h.bias": r(D, scale=0.05),
        })
    return t


class _RefVisionModel(nn.Module):
    """Direct transcription of Tencent/HF `HYV4VLVisionModel` (`modeling_hy_v4_vl.py`) in fp32."""

    def __init__(self, c: HV.Hy4VisionConfig, t: dict[str, torch.Tensor]):
        super().__init__()
        self.c = c
        self.t = t

    def forward(self, pixel_values: torch.Tensor, grid: tuple[int, int, int]) -> torch.Tensor:
        c, t = self.c, self.t
        tf, h, w = grid
        num_patches = pixel_values.shape[0]
        pv = pixel_values.reshape(1, num_patches, c.in_channels, c.patch_size, c.patch_size)
        pv = pv.reshape(num_patches, c.in_channels, c.patch_size, c.patch_size).float()
        emb = F.conv2d(pv, t["embeddings.patch_embedding.weight"], t["embeddings.patch_embedding.bias"],
                       stride=c.patch_size).flatten(-2).squeeze(-1)
        edge = c.position_edge
        pos = t["embeddings.position_embedding.weight"][1:].reshape(1, edge, edge, c.hidden_size).permute(0, 3, 1, 2).float()
        pos = F.interpolate(pos, scale_factor=((int(h) + 0.1) / edge, (int(w) + 0.1) / edge),
                            mode="bilinear", align_corners=False)
        pos = pos.permute(0, 2, 3, 1).reshape(h * w, c.hidden_size).repeat(tf, 1)
        hs = (emb + pos).unsqueeze(0)   # [1, S, D]
        for i in range(c.depth):
            p = f"layers.{i}."
            res = hs
            y = F.layer_norm(hs, (c.hidden_size,), t[p + "input_layernorm.weight"], t[p + "input_layernorm.bias"], c.eps)
            q = F.linear(y, t[p + "self_attn.q_proj.weight"], t[p + "self_attn.q_proj.bias"]).view(1, num_patches, c.num_heads, c.head_dim).transpose(1, 2)
            k = F.linear(y, t[p + "self_attn.k_proj.weight"], t[p + "self_attn.k_proj.bias"]).view(1, num_patches, c.num_heads, c.head_dim).transpose(1, 2)
            v = F.linear(y, t[p + "self_attn.v_proj.weight"], t[p + "self_attn.v_proj.bias"]).view(1, num_patches, c.num_heads, c.head_dim).transpose(1, 2)
            outs = []
            for qs, ks, vs in zip(q.split(h * w, dim=2), k.split(h * w, dim=2), v.split(h * w, dim=2)):
                att = torch.matmul(qs, ks.transpose(2, 3)) * (c.head_dim ** -0.5)
                att = att - att.max(dim=-1, keepdim=True).values
                probs = F.softmax(att, dim=-1)
                outs.append(torch.matmul(probs, vs).transpose(1, 2).contiguous())
            ao = torch.cat(outs, dim=1).reshape(1, num_patches, c.hidden_size)
            hs = res + F.linear(ao, t[p + "self_attn.o_proj.weight"], t[p + "self_attn.o_proj.bias"])
            res = hs
            y = F.layer_norm(hs, (c.hidden_size,), t[p + "post_attention_layernorm.weight"],
                             t[p + "post_attention_layernorm.bias"], c.eps)
            m = F.gelu(F.linear(y, t[p + "mlp.dense_h_to_4h.weight"], t[p + "mlp.dense_h_to_4h.bias"]))
            hs = res + F.linear(m, t[p + "mlp.dense_4h_to_h.weight"], t[p + "mlp.dense_4h_to_h.bias"])
        # HYV4VLVisionPatchMerger
        var = hs.float().pow(2).mean(-1, keepdim=True)
        hs = t["perceive.norm.weight"] * (hs.float() * torch.rsqrt(var + c.eps))
        hs = hs.reshape(-1, h, w, c.hidden_size).permute(0, 3, 1, 2)
        hs = F.conv2d(hs, t["perceive.proj.0.weight"], t["perceive.proj.0.bias"], stride=c.spatial_merge_size)
        hs = F.gelu(hs)
        hs = F.conv2d(hs, t["perceive.proj.2.weight"], t["perceive.proj.2.bias"])
        bsz, ch, mh, mw = hs.shape
        nl = t["perceive.image_newline"].reshape(1, ch, 1, 1).expand(bsz, ch, mh, 1)
        hs = torch.cat([hs, nl], dim=-1)
        return hs.reshape(bsz, ch, -1).permute(0, 2, 1).reshape(-1, ch)


def test_preprocessor_matches_vendor_pil_logic():
    from PIL import Image as PILImage
    c = small_vcfg(patch_size=16, spatial_merge_size=2, min_pixels=4096, max_pixels=65536)
    pre = HV.Hy4Preprocessor(c)
    rng = np.random.default_rng(42)
    for h, w in ((64, 96), (100, 37), (300, 500), (500, 300)):
        raw = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        pil = PILImage.fromarray(raw)
        im = pre(pil, "data")
        rh, rw = HV.smart_resize(h, w, factor=32, min_pixels=4096, max_pixels=65536)
        assert im.grid == (1, rh // 16, rw // 16)
        assert im.tokens(2) == (rh // 32) * (rw // 32 + 1)
        # Reference PIL pipeline (`HYV4VLImageProcessorPil`)
        pil_r = pil.resize((rw, rh), resample=PILImage.Resampling.BICUBIC) if (h, w) != (rh, rw) else pil
        arr = np.asarray(pil_r, dtype=np.float32).transpose(2, 0, 1) * np.float32(1.0 / 255.0)
        arr = (arr - 0.5) / 0.5
        gh, gw = rh // 16, rw // 16
        ref_p = arr.reshape(3, gh // 2, 2, 16, gw // 2, 2, 16).transpose(1, 2, 4, 5, 0, 3, 6).reshape(gh * gw, 768)
        diff = float((im.pixel_values - torch.from_numpy(ref_p)).abs().max().item())
        assert diff == 0.0, (h, w, diff)
    # RGBA conversion + extreme aspect ratio refusal
    rgba = PILImage.new("RGBA", (64, 64), (255, 0, 128, 200))
    im_rgba = pre(rgba, "data")
    assert im_rgba.grid == (1, 4, 4) and im_rgba.tokens(2) == 2 * 3 == 6
    try:
        HV.smart_resize(1, 250, factor=32)
    except ValueError as e:
        assert "aspect ratio" in str(e)
    else:
        raise AssertionError("aspect ratio > 200 was accepted")
    return "smart_resize, [0.5,0.5,0.5] normalization, patchify & newline token count match vendor PIL processor"


def test_tower_fp32_and_exl3_padded_parity():
    from safetensors.torch import save_file
    from tools.exl3_linear import EXL3Block, MUL1
    c = small_vcfg()
    t_plain = random_vit_tensors(c)
    tower_plain = HV.Hy4VisionTower(c, t_plain, device="cpu", dtype=torch.float32)
    ref = _RefVisionModel(c, t_plain)
    worst_rel = 0.0
    for grid in ((1, 4, 6), (1, 6, 4), (1, 8, 8), (2, 4, 4)):
        pv = torch.randn(grid[0] * grid[1] * grid[2], c.patch_dim, generator=G)
        got = tower_plain.encode(pv, grid)
        want = ref(pv, grid)
        mh, mw = grid[1] // 2, grid[2] // 2
        assert got.shape == (grid[0] * mh * (mw + 1), c.out_hidden_size)
        rel = float(((got - want).abs().max() / want.abs().max()).item())
        worst_rel = max(worst_rel, rel)
        assert rel < 1e-4, (grid, rel)

    # Now build an EXL3-quantized shard with 128-padded MLP (336 -> 384, mirroring 4304 -> 4352!) and verify
    # `load_tower` + `Hy4VisionTower` match `_RefVisionModel` on the exact dequantized weights in fp32!
    g = torch.Generator().manual_seed(99)
    shard = {}
    deq_t = {}
    for k, v in t_plain.items():
        if k.endswith(".weight") and (".self_attn." in k or ".mlp." in k):
            base = k[:-len(".weight")]
            N, K = v.shape
            Np, Kp = -(-N // 128) * 128, -(-K // 128) * 128
            tr = torch.randint(-32768, 32767, (Kp // 16, Np // 16, 16 * 5), dtype=torch.int16, generator=g)
            suh = (torch.randn(Kp, generator=g) * 0.15 + 0.5).to(torch.float16)
            svh = (torch.randn(Np, generator=g) * 0.15 + 0.5).to(torch.float16)
            shard[f"model.vit.{base}.trellis"] = tr
            shard[f"model.vit.{base}.suh"] = suh
            shard[f"model.vit.{base}.svh"] = svh
            shard[f"model.vit.{base}.mul1"] = torch.tensor(MUL1, dtype=torch.uint32).view(torch.int32)
            # Compute exact fp32 dequantized [N, K] weight for `_RefVisionModel`
            blk = EXL3Block(tr, suh, svh, out_fp32=True)
            eye = torch.eye(K, dtype=torch.float32)
            deq_t[k] = HV._exl3_fp32(eye, blk, cut=N).T.contiguous()
        elif k.endswith(".mlp.dense_h_to_4h.bias"):
            bf = v.to(torch.bfloat16)
            Np = -(-bf.numel() // 128) * 128
            shard[f"model.vit.{k}"] = F.pad(bf, (0, Np - bf.numel()))
            deq_t[k] = bf.float()
        else:
            shard[f"model.vit.{k}"] = v.to(torch.bfloat16)
            deq_t[k] = shard[f"model.vit.{k}"].float()

    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump({
                "image_token_id": c.image_token_id,
                "image_start_token_id": c.image_start_token_id,
                "image_end_token_id": c.image_end_token_id,
                "image_newline_token_id": c.image_newline_token_id,
                "video_token_id": c.video_token_id,
                "vision_config": {
                    "model_type": "hy_v4_vl",
                    "num_hidden_layers": c.depth,
                    "hidden_size": c.hidden_size,
                    "num_attention_heads": c.num_heads,
                    "intermediate_size": c.intermediate_size,
                    "out_hidden_size": c.out_hidden_size,
                    "patch_size": c.patch_size,
                    "temporal_patch_size": 1,
                    "spatial_merge_size": c.spatial_merge_size,
                    "max_image_size": c.max_image_size,
                    "hidden_act": "gelu",
                    "rms_norm_eps": c.eps,
                },
            }, f)
        with open(os.path.join(d, "processor_config.json"), "w") as f:
            json.dump({"image_processor": {"min_pixels": c.min_pixels, "max_pixels": c.max_pixels,
                                           "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}}, f)
        save_file(shard, os.path.join(d, "model-00009-of-00009.safetensors"))
        with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
            json.dump({"weight_map": {k: "model-00009-of-00009.safetensors" for k in shard}}, f)

        loaded_fp32 = HV.load_tower(d, device="cpu", dtype=torch.float32)
        loaded_bf16 = HV.load_tower(d, device="cpu", dtype=torch.bfloat16)
        assert loaded_fp32 is not None and loaded_bf16 is not None
        pv = torch.randn(24, c.patch_dim, generator=G)
        got_exl3 = loaded_fp32.encode(pv, (1, 4, 6))
        want_exl3 = _RefVisionModel(c, deq_t)(pv, (1, 4, 6))
        exl3_rel = float(((got_exl3 - want_exl3).abs().max() / want_exl3.abs().max()).item())
        assert exl3_rel < 1e-4, exl3_rel
        out_bf16 = loaded_bf16.encode(pv, (1, 4, 6))
        assert out_bf16.dtype == torch.bfloat16 and torch.equal(out_bf16, got_exl3.to(torch.bfloat16))
    return f"plain tower rel diff {worst_rel:.2e}, EXL3 K5 padded-MLP tower rel diff {exl3_rel:.2e}"


def _vendor_get_rope_index(input_ids: list[int], image_token_id: int, grids: list[tuple[int, int, int]],
                           merge: int) -> tuple[torch.Tensor, int]:
    """Direct transcription of `HYV4FlashModel.get_rope_index` (`modeling_hy_v4_flash.py:1248-1366`)."""
    mm_types = [1 if t == image_token_id else 0 for t in input_ids]
    g_iter = iter(grids)
    groups = []
    for key, grp in itertools.groupby(enumerate(mm_types), lambda x: x[1]):
        grp = list(grp)
        groups.append((key, grp[0][0], grp[-1][0] + 1))
    cur = 0
    parts = []
    for mod, s, e in groups:
        if mod == 0:
            L = e - s
            parts.append(torch.arange(L, dtype=torch.long).view(1, -1).expand(3, -1) + cur)
            cur += L
        else:
            gt, gh, gw = next(g_iter)
            lt, lh, lw = gt, gh // merge, gw // merge
            pt = torch.arange(lt, dtype=torch.long) * max(lh, lw + 1)
            ph = torch.arange(lh, dtype=torch.long)
            pw = torch.arange(lw + 1, dtype=torch.long)
            tg, hg, wg = torch.meshgrid(pt, ph, pw, indexing="ij")
            vp = torch.stack([tg, hg + tg, wg + tg], dim=0).reshape(3, -1) + cur
            parts.append(vp)
            cur = int(vp.max().item()) + 1
    pos = torch.cat(parts, dim=1)
    delta = int(pos.max().item()) + 1 - len(input_ids)
    return pos, delta


def test_rope_positions_match_vendor_get_rope_index_bit_for_bit():
    c = small_vcfg()
    im1 = HV.Hy4Image(torch.zeros(24, c.patch_dim), (1, 4, 6), b"a" * 16, "data")   # mh=2, mw=3 -> 2*4 = 8 rows
    im2 = HV.Hy4Image(torch.zeros(36, c.patch_dim), (1, 6, 6), b"b" * 16, "data")   # mh=3, mw=3 -> 3*4 = 12 rows
    for raw_ids, imgs in (
        ([10, 60, 61, 62, 11, 12], [im1]),
        ([61], [im1]),                                                               # ends right on image span!
        ([5, 60, 61, 62, 7, 8, 60, 61, 62, 9], [im1, im2]),                          # two images + surrounding text
    ):
        full, spans = expand(raw_ids, imgs, c.image_token_id, c.spatial_merge_size)
        pos, delta = HV.hy4_rope_positions(len(full), spans, [im.grid for im in imgs], c.spatial_merge_size)
        v_pos, v_delta = _vendor_get_rope_index(full, c.image_token_id, [im.grid for im in imgs], c.spatial_merge_size)
        assert torch.equal(pos, v_pos) and delta == v_delta, (pos, v_pos, delta, v_delta)
    return "single-image, image-ending, and multi-image 3D mRoPE positions + delta equal vendor get_rope_index"


def test_engine_and_dfly_and_serving_with_images():
    """End-to-end parity of `Hy4FlashEngine` (v1 & v2 prefill, chunk splits inside image spans, Engram masking,
    sparse indexer group-key rotation across image spans, decode + tree verify + multi-lane verify with mixed
    `delta`s, `DFlyHead` drafting with non-zero `delta`, `_force_close` past `mm.n`, and Turn-2 `ResidentPrefix`
    + `EmbedCache` reuse) against `Hy4FlashRef` in fp32!"""
    cfg = config_from_dict({**DFLY_TOP, "image_token_id": 61, "video_token_id": 62,
                            "text_config": dict(TINY, model_type="hy_v4_flash")}, "tiny")
    W, tables = random_weights(cfg)
    W.update(dfly_weights(cfg))
    ref = Hy4FlashRef(cfg, W, tables, dtype=torch.float32)
    eng = Hy4FlashEngine(cfg, W, tables, dtype=torch.float32, max_len=256)

    vc = small_vcfg(out_hidden_size=cfg.hidden_size, image_token_id=61, image_start_token_id=60, image_end_token_id=59)
    tower = HV.Hy4VisionTower(vc, random_vit_tensors(vc), device="cpu", dtype=torch.float32)
    pv1 = torch.randn(24, vc.patch_dim, generator=G)
    im1 = HV.Hy4Image(pv1, (1, 4, 6), digest_of(pv1, (1, 4, 6)), "data")            # 8 rows, max(2, 4)=4 -> delta = -4

    # Prompt long enough (> index_topk=8) so sparse indexer selects closed groups across the image span!
    raw_ids = [7, 8, 9, 60, 61, 59] + [10 + (i % 20) for i in range(20)]            # 4 + 8 + 1 + 20 = 33 rows (ends mid-group!)
    ecache = EmbedCache(1 << 20)
    full, mm = tower.context(raw_ids, [im1], cache=ecache)
    assert len(full) == 33 and mm.delta == -4 and mm.image_tokens == 8

    # Build reference embeddings + positions for `Hy4FlashRef`
    ref_st = Hy4State(delta=mm.delta)
    full_t = torch.tensor(full, dtype=torch.long)
    ref_emb = ref.embed(full_t).clone()
    s0 = mm.spans[0]
    ref_emb[s0.start:s0.start + s0.n] = mm.embeds(0)
    ref_lg = ref.forward(full_t, ref_st, positions=mm.pos3, embeds=ref_emb)

    # 1. `Hy4FlashEngine` prefill v1 AND prefill v2, split right through the middle of the image span!
    for v2 in (False, True):
        eng.prefill_v2 = v2
        st = eng.new_state(128)
        st.mm, st.delta = mm, mm.delta
        # Chunk at 0..6 (inside image span 4..12!), 6..15, 15..33
        eng.forward_chunk(full_t[:6], st)
        eng.forward_chunk(full_t[6:15], st)
        h_last = eng.forward_chunk(full_t[15:], st)
        lg = eng.head(h_last[-1:])
        diff = float((lg - ref_lg[-1:]).abs().max().item())
        assert diff < 1e-4, (v2, diff)
    eng.prefill_v2 = True

    # 2. Decode + tree verify across group-closing step 35 (`g0 = 32 < mm.n = 33`, straddling prompt & decode!)
    st_dec = eng.new_state(128)
    st_dec.mm, st_dec.delta = mm, mm.delta
    eng.prefill(full_t, st_dec)
    st_tree = eng.new_state(128)
    eng.copy_state(st_dec, st_tree)
    assert st_tree.mm is mm and st_tree.delta == mm.delta

    dec_toks = [14, 15, 16, 17]
    ref_dec_lgs = []
    for t in dec_toks:
        ref_dec_lgs.append(ref.forward(torch.tensor([t]), ref_st))
        lg_step = eng.step(t, st_dec)
        assert float((lg_step - ref_dec_lgs[-1]).abs().max().item()) < 1e-4

    # Tree with a wrong branch on `st_tree`, committed along `[0, 2, 3, 4]` -> must match `st_dec` bit-for-bit!
    tree_lg, _ = eng.rows([14, 29, 15, 16, 17], [-1, 0, 0, 2, 3], st_tree)
    eng.commit(st_tree, [0, 2, 3, 4])
    assert torch.equal(tree_lg[0], ref_dec_lgs[0][0]) or float((tree_lg[0] - ref_dec_lgs[0][0]).abs().max().item()) < 1e-4
    assert torch.equal(st_tree.lat_all[:, :37], st_dec.lat_all[:, :37])
    assert torch.equal(st_tree.ik_all[:, :37], st_dec.ik_all[:, :37])

    # 3. Forward past `mm.n` after `mm.release()` (`_force_close` / `_ask_in_place` scenario!)
    mm.release()
    close_toks = torch.tensor([21, 22, 23], dtype=torch.long)
    h_close = eng.forward_chunk(close_toks, st_dec)
    lg_close = eng.head(h_close[-1:])
    ref_close = ref.forward(close_toks, ref_st)
    assert float((lg_close - ref_close[-1:]).abs().max().item()) < 1e-4

    # 4. Multi-lane `verify_multi` with mixed `delta`s (image lane `delta=-4` + text lane `delta=0`)
    st_txt = eng.new_state(128)
    eng.prefill(torch.tensor([7 + (i % 15) for i in range(25)], dtype=torch.long), st_txt)
    st_img_solo = eng.new_state(128)
    eng.copy_state(st_tree, st_img_solo)
    st_txt_solo = eng.new_state(128)
    eng.copy_state(st_txt, st_txt_solo)
    lg_img_solo, _ = eng.rows([18, 19], [-1, 0], st_img_solo)
    lg_txt_solo, _ = eng.rows([25, 26], [-1, 0], st_txt_solo)
    rbs = eng.verify_multi([([18, 19], [-1, 0], st_tree), ([25, 26], [-1, 0], st_txt)])
    assert float((rbs[0]["logits"][:2] - lg_img_solo).abs().max().item()) < 1e-5
    assert float((rbs[1]["logits"][:2] - lg_txt_solo).abs().max().item()) < 1e-5
    assert rbs[0]["next"][:2].tolist() == lg_img_solo.argmax(-1).tolist()

    # 5. `DFlyHead` single-lane and `run_packed` with non-zero `st.delta`
    srv_img = Hy4FlashServing(eng, 128)
    srv_txt = Hy4FlashServing(eng, 128)
    srv_img.mm, srv_img.pos_delta = mm, mm.delta
    srv_img.forward(full_t, start=0, prompt=True)
    srv_txt.forward(torch.tensor([7 + (i % 15) for i in range(25)], dtype=torch.long), start=0, prompt=True)
    h_img = DFlyHead(srv_img, graphs=False)
    h_txt = DFlyHead(srv_txt, graphs=False)
    t_solo, p_solo = h_img.draft(14, srv_img.last_streams(), srv_img.st)
    assert len(t_solo) == cfg.dfly.draft_tokens and srv_img.st.delta == -4
    # Packed DFly round across image lane + text lane must produce identical tokens to solo!
    h_img.stage(14, srv_img.last_streams(), srv_img.st)
    h_txt.stage(25, srv_txt.last_streams(), srv_txt.st)
    DFlyHead.run_packed([h_img, h_txt])
    assert h_img.buf["tok"].tolist() == t_solo
    assert float((h_img.buf["prob"] - torch.tensor(p_solo)).abs().max().item()) < 1e-5

    # 6. `Hy4FlashServing` + `cache.prefill` + `ResidentPrefix` + `EmbedCache` Turn 1 -> Turn 2!
    srv_c = Hy4FlashServing(eng, 128)
    res = cache.ResidentPrefix(1 << 24, 16, stash_bytes=1 << 24, end=True, chat_first=True, end_reread=True)
    enc_before = tower.stats["images"]
    _, mm_t1 = tower.context(raw_ids, [im1], cache=ecache)
    srv_c.mm, srv_c.pos_delta = mm_t1, mm_t1.delta
    lg_t1, reused1, _ = cache.prefill(srv_c, None, full, "cpu", chunk=16, resident=res, key_ids=mm_t1.key_ids)
    assert reused1 == 0 and tower.stats["images"] == enc_before                  # hit `ecache`!
    assert srv_c.pos_delta == -4                                                 # `reset()` kept `pos_delta`!
    # Turn 2 appends assistant + follow-up user text onto the same image conversation
    raw_ids2 = raw_ids + [30, 31, 32, 33, 34]
    full2, mm_t2 = tower.context(raw_ids2, [im1], cache=ecache)
    srv_c.mm, srv_c.pos_delta = mm_t2, mm_t2.delta
    lg_t2, reused2, fwd2 = cache.prefill(srv_c, None, full2, "cpu", chunk=16, resident=res, key_ids=mm_t2.key_ids, end_mm=True)
    assert reused2 == len(full) and fwd2 == 5                                    # resumed right at Turn 1's pend!
    assert tower.stats["images"] == enc_before                                   # zero extra tower encodes!
    # Cold check for Turn 2
    srv_cold = Hy4FlashServing(eng, 128)
    _, mm_cold = tower.context(raw_ids2, [im1], cache=ecache)
    srv_cold.mm, srv_cold.pos_delta = mm_cold, mm_cold.delta
    lg_cold, _, _ = cache.prefill(srv_cold, None, full2, "cpu", chunk=16, key_ids=mm_cold.key_ids)
    assert float((lg_t2 - lg_cold).abs().max().item()) < 1e-4

    # Different image content under the same placeholder layout MUST NOT reuse past the image span!
    pv2 = torch.randn(24, vc.patch_dim, generator=G)
    im2 = HV.Hy4Image(pv2, (1, 4, 6), digest_of(pv2, (1, 4, 6)), "data")
    full_diff, mm_diff = tower.context(raw_ids2, [im2], cache=ecache)
    srv_c.mm, srv_c.pos_delta = mm_diff, mm_diff.delta
    _, reused_diff, _ = cache.prefill(srv_c, None, full_diff, "cpu", chunk=16, resident=res, key_ids=mm_diff.key_ids)
    assert reused_diff <= mm_diff.spans[0].start
    return ("v1/v2 chunked prefill, straddling decode/tree verify, post-release forward, mixed-delta verify_multi, "
            "DFlyHead packed/solo, and Turn-2 ResidentPrefix + EmbedCache all match reference")


def test_server_load_vision_hook():
    from server import app
    c = small_vcfg()
    t = HV.Hy4VisionTower(c, random_vit_tensors(c), device="cpu", dtype=torch.bfloat16)
    keep = {k: app.STATE.get(k) for k in ("vision", "image_pre", "image_cache", "image_limits", "image_act_budget", "engine")}
    try:
        app.STATE.update(vision=t, image_cache=EmbedCache(1 << 20), engine=types.SimpleNamespace(cfg=None))
        im = HV.Hy4Image(torch.zeros(16, c.patch_dim), (1, 4, 4), b"z" * 16, "data")
        ids, mm = app._vision_context([10, c.image_start_token_id, c.image_token_id, c.image_end_token_id, 11],
                                      [im], app.STATE["engine"])
        assert ids == [10, c.image_start_token_id] + [c.image_token_id] * 6 + [c.image_end_token_id, 11]
        assert isinstance(mm, HV.Hy4MMContext) and mm.delta == -3
        with tempfile.TemporaryDirectory() as d:
            for mt in ("hy_v4_flash", "hy_v4_vl"):
                with open(os.path.join(d, "config.json"), "w") as f:
                    json.dump({"image_token_id": c.image_token_id,
                               "vision_config": {"model_type": mt, "num_hidden_layers": c.depth,
                                                 "hidden_size": c.hidden_size, "num_attention_heads": c.num_heads,
                                                 "intermediate_size": c.intermediate_size,
                                                 "out_hidden_size": c.out_hidden_size, "patch_size": c.patch_size}}, f)
                assert HV.load_hy4_vision_config(d) is not None
            a = types.SimpleNamespace(vision="on", image_max_pixels=0, image_cache_mb=1, image_max_mb=1,
                                      image_max_decode_pixels=1 << 20, max_images=4, image_fetch_timeout=1,
                                      image_https="off", image_https_private="off", max_image_rows=4096, image_act_gb=1)
            app._load_vision(a, d, lambda vcfg: t, HV.load_hy4_vision_config)
            assert app.STATE["vision"] is t and isinstance(app.STATE["image_pre"], HV.Hy4Preprocessor)
            assert t.stats["images"] == 0
    finally:
        app.STATE.update(keep)
    return "_load_vision and _vision_context wire Hy4VisionTower, Hy4Preprocessor, and Hy4MMContext cleanly"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
