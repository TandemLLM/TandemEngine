"""LingSante-3.1-air-VL's image half: what is the family's own beside the shared tower and image context
(engine/vision.py, engine/methods/mm_layout.py).

  Preprocessor     the server's image processor for this tower (server/images.py's interface: `merge`, `backend`,
                   `proc`, `__call__(pil, source) -> Image`): the vendor's resize rule as data (`PROCESSING`) on
                   transformers' own Qwen2-VL PIL processor, no remote code
  rope_positions   every prompt row's (t, h, w) rotary coordinates and the delta after the prompt, by the vendor's
                   rule (`get_rope_index`), with engine/vision.py's `rope_positions` signature
  rope_axes        which axis each rotary pair reads (`apply_video_rope`), with `mrope_axes`' signature
  vision_config    the tower's engine/vision.py `VisionConfig` from the vision folder's vl-config.json
  tower_tensors    the folder's tensors under the names engine/vision.py's `VisionTower` reads (`NAMES`)
  load_tower       the folder's tower: engine/vision.py's `VisionTower`, its code unchanged, over those tensors,
                   in fp32 by default with TF32 off while it runs (`Tower`; round 4 ruling R4-S3-2)

The vendor is inclusionAI/LingSante-3.1-air-VL at 1f398c93: image_processing_bailingmm2.py and
modeling_bailing_moe_v3_vl.py, read as data. Its image processor is Qwen2-VL's: one smart resize to a multiple of
patch x merge (32) inside [min_pixels, max_pixels], bicubic, rescale 1/255, the CLIP mean and std, the frame tiled to
the temporal patch, patches in merge-block order. Qwen2VLImageProcessorPil computes those same steps; on 6 images
its patches equal the vendor's bit for bit in fp32 (round 4 VR1).

THE POSITIONS are not Qwen's. An image whose first row stands at rotary position s, of H x W merged patches, gives
every row t = s, h = s + row - (H - 1) // 2 and w = s + col - (W - 1) // 2 (both can be negative); the text after
it resumes at s + 1. The delta is read from t alone (the vendor's `llm_positions[0].max() + 1 - n`).

THE AXES are not Qwen's. Of the rotary's pairs (qk_rope_head_dim / 2 = 32 for `mrope_section` [8, 12, 12]), the
first h + w alternate h and w (even pairs h, odd pairs w) and the last t read t; the vendor's second half of the
duplicated-half table repeats the pattern, which is what `mrope_cos_sin`'s `cat([ff, ff])` computes.

THE TOWER is engine/vision.py's (round 4 V2). The vendor's BailingMoeV3VLVisionModel is Qwen3's ViT without DeepStack
(27 blocks of 1,152, 16 heads, patch 16, temporal patch 2, merge 2, the learned 48 x 48 position table resampled
bilinearly, the 2-D rotary at theta 10,000, `gelu_pytorch_tanh`) whose merger only norms (`disable_merger_proj`);
the projector the vendor's ForConditionalGeneration holds beside it, `linear_proj` = Linear(4,608 -> 2,560), exact
GELU, Linear(2,560 -> 2,560), is the tail of `VisionTower.encode` (the merged rows' fc1, exact GELU, fc2) with
`linear_proj.0` as `merger.linear_fc1` and `linear_proj.2` as `merger.linear_fc2`. So the tower is a name map and
no code. One known difference: the vendor embeds patches by unfold and a linear, the tower by conv3d (the same
products, summed in another order; round 4 VR2 bounds it). The weights are stored bf16, as released (the bucket's
lingsante-exl3/vision/, never the pack); the served tower computes in fp32 (round 4 ruling R4-S3-2, `load_tower`).
The rows leave it at the text model's hidden size (2,560).
"""

from __future__ import annotations

import json
import os

import torch

from engine.vision import Image, Span, VisionConfig, VisionTower, digest_of

#: The vendor's preprocessor_config.json (BailingMM2ImageProcessor) at 1f398c93, the values that set the patches.
#: Not in the pack (its repo holds no processor config); the vision folder carries the same file beside the tower.
PROCESSING = {
    "patch_size": 16,
    "temporal_patch_size": 2,
    "merge_size": 2,
    "min_pixels": 4096,
    "max_pixels": 4194304,                     # 4,096 merged rows: one image's limit
    "image_mean": [0.48145466, 0.4578275, 0.40821073],
    "image_std": [0.26862954, 0.26130258, 0.27577711],
}
#: keys of the vendor's file that set nothing the patches depend on, or that this processor fixes to the vendor's
#: defaults (bicubic, rescale 1/255, RGB): read and ignored
_INERT = {"auto_map", "image_processor_type", "processor_class", "image_token", "video_token",
          "use_interleaved_frame_timestamp"}
_TYPE = "BailingMM2ImageProcessor"


def processing_from(conf: dict) -> dict:
    """`PROCESSING` from a vendor preprocessor_config.json's dict (the vision folder's), refusing another processor
    or a key that would set the patches some other way."""
    if conf.get("image_processor_type", _TYPE) != _TYPE:
        raise ValueError(f"image processor {conf['image_processor_type']!r}: this family reads {_TYPE}'s rule")
    unknown = sorted(set(conf) - set(PROCESSING) - _INERT)
    if unknown:
        raise ValueError(f"preprocessor_config key(s) this processor does not implement: {', '.join(unknown)}")
    return {k: conf.get(k, v) for k, v in PROCESSING.items()}


class Preprocessor:
    """The server's image processor for this family's tower (server/app.py `_load_vision` calls the tower's
    `preprocessor(max_pixels)`). `max_pixels` (the server's --image-max-pixels; 0 = the vendor's) can lower the
    vendor's cap, never raise it. Patches are kept in `dtype` (the tower's: its first op casts to it), as
    server/images.py's Preprocessor keeps them; the digest is of the kept patches and the grid."""

    backend = "pil"

    def __init__(self, max_pixels: int = 0, dtype=None, processing: dict | None = None):
        from transformers.image_utils import PILImageResampling
        from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
        p = dict(PROCESSING if processing is None else processing)
        cap = int(p["max_pixels"])
        if max_pixels:
            cap = min(cap, int(max_pixels))
        lo = min(int(p["min_pixels"]), cap)
        self.processing = {**p, "max_pixels": cap, "min_pixels": lo}
        self.merge = int(p["merge_size"])
        self.dtype = dtype
        self.proc = Qwen2VLImageProcessorPil(
            do_resize=True, resample=PILImageResampling.BICUBIC, do_rescale=True, rescale_factor=1 / 255,
            do_normalize=True, image_mean=list(p["image_mean"]), image_std=list(p["image_std"]),
            do_convert_rgb=True, patch_size=int(p["patch_size"]), temporal_patch_size=int(p["temporal_patch_size"]),
            merge_size=self.merge, min_pixels=lo, max_pixels=cap)

    def __call__(self, pil, source: str = "") -> Image:
        out = self.proc(images=[pil], return_tensors="pt")
        pv = out["pixel_values"]
        grid = tuple(int(x) for x in out["image_grid_thw"][0].tolist())
        pv = pv.float() if self.dtype is None else pv.to(self.dtype)
        pv = pv.contiguous()
        return Image(pixel_values=pv, grid=grid, digest=digest_of(pv, grid), source=source)


def rope_positions(n: int, spans: list[Span], grids: list[tuple[int, int, int]],
                   merge: int) -> tuple[torch.Tensor, int]:
    """`([3, n] long, delta)`: every prompt row's (t, h, w) rotary coordinates and the offset of the rows after the
    prompt (position = index + delta), by the vendor's `get_rope_index`: text rows count on from the last row's t; an
    image of t x H x W merged rows at s takes t = s + 2 * frame, h = t + row - (H - 1) // 2, w = t + col - (W - 1) // 2,
    rows in (frame, row, col) order; after it the text resumes at its largest t plus one (s + 1 for an image)."""
    parts: list[torch.Tensor] = []
    cur = 0            # next rotary position
    row = 0            # next prompt row
    for s in spans:
        if s.start < row:
            raise ValueError(f"image span at row {s.start} overlaps the rows before it (up to {row})")
        if s.start > row:
            L = s.start - row
            parts.append(torch.arange(L).view(1, -1).expand(3, -1) + cur)
            cur += L
        t, h, w = grids[s.image]
        lt, lh, lw = t, h // merge, w // merge
        if lt * lh * lw != s.n:
            raise ValueError(f"span of {s.n} rows for a {lt}x{lh}x{lw} merged grid")
        pt = torch.arange(lt).repeat_interleave(lh * lw) * 2 + cur
        ph = torch.arange(lh).repeat_interleave(lw).repeat(lt) - (lh - 1) // 2 + pt
        pw = torch.arange(lw).repeat(lh * lt) - (lw - 1) // 2 + pt
        parts.append(torch.stack([pt, ph, pw], dim=0))
        cur = int(pt.max()) + 1
        row = s.start + s.n
    if n > row:
        parts.append(torch.arange(n - row).view(1, -1).expand(3, -1) + cur)
    pos = torch.cat(parts, dim=1) if parts else torch.zeros(3, 0, dtype=torch.long)
    if pos.shape[1] != n:
        raise ValueError(f"spans past the prompt's {n} rows")
    delta = int(pos[0].max()) + 1 - n if n else 0
    return pos.long(), delta


def rope_axes(rotary_dim: int, section: list[int]) -> list[int]:
    """Which axis (0 = t, 1 = h, 2 = w) each rotary pair reads, the vendor's `apply_video_rope` on `section`
    [t, h, w]: the first h + w pairs alternate h and w (even h, odd w), the last t read t."""
    nf = rotary_dim // 2
    t, h, w = (int(x) for x in section)
    if t + h + w != nf:
        raise ValueError(f"mrope_section {list(section)} sums to {t + h + w}, not the rotary's {nf} pairs")
    return [1 if j % 2 == 0 else 2 for j in range(h + w)] + [0] * t


# ------------------------------------------------------------------ the tower (round 4 V2)
#: the vision folder's files (the bucket's lingsante-exl3/vision/: kit/vision_extract.py's output)
TOWER_FILE, CONFIG_FILE, PREPROCESSOR_FILE = "vision.safetensors", "vl-config.json", "preprocessor_config.json"
#: the folder's names -> VisionTower's: the tower under `model.visual.` (block, patch embedding, position table and
#: merger norm names as the 27B's), the projector's two linears as the merger's
NAMES = (("model.visual.", ""), ("linear_proj.0.", "merger.linear_fc1."), ("linear_proj.2.", "merger.linear_fc2."))
_VIT = "qwen3_moe_vit"


def vision_config(conf: dict) -> VisionConfig:
    """The tower's `VisionConfig` from the vendor's VL config.json (the folder's vl-config.json), refusing a tower
    that is not this one: another model type, a merger with its own projection, DeepStack layers."""
    v = conf.get("vision_config") or {}
    if v.get("model_type") != _VIT:
        raise ValueError(f"vision model_type {v.get('model_type')!r}: this family's tower is {_VIT}")
    if v.get("disable_merger_proj") is not True:
        raise ValueError("a merger with its own projection: this tower's merger only norms (disable_merger_proj)")
    if v.get("deepstack_visual_indexes"):
        raise ValueError("DeepStack vision layers: this tower has none")
    if v.get("hidden_act", "gelu_pytorch_tanh") != "gelu_pytorch_tanh":
        raise ValueError(f"vision hidden_act {v.get('hidden_act')!r}: the vendor's blocks are gelu_pytorch_tanh")
    text = conf["text_config"]
    return VisionConfig(
        depth=int(v["depth"]), hidden_size=int(v["hidden_size"]), num_heads=int(v["num_heads"]),
        intermediate_size=int(v["intermediate_size"]), patch_size=int(v["patch_size"]),
        temporal_patch_size=int(v.get("temporal_patch_size", 2)), spatial_merge_size=int(v.get("spatial_merge_size", 2)),
        in_channels=int(v.get("in_channels", 3)),
        # the projector's output: the text model's hidden size (the vendor's linear_proj), not vision out_hidden_size
        out_hidden_size=int(text["hidden_size"]), num_position_embeddings=int(v["num_position_embeddings"]),
        hidden_act="gelu_pytorch_tanh",
        # the vendor's rot_pos_emb builds its table at theta 10,000 (modeling_bailing_moe_v3_vl.py rot_pos_emb)
        rope_theta=10000.0,
        image_token_id=int(conf.get("image_token_id", -1)), video_token_id=int(conf.get("video_token_id", -1)),
        vision_start_token_id=int(conf.get("vision_start_token_id", -1)),
        vision_end_token_id=int(conf.get("vision_end_token_id", -1)), deepstack=[])


def tower_tensors(tensors: dict) -> dict:
    """The folder's tensors (vendor names) under VisionTower's names (`NAMES`); a name no entry maps is refused."""
    out = {}
    for k, t in tensors.items():
        for pre, to in NAMES:
            if k.startswith(pre):
                name = to + k[len(pre):]
                if name in out:
                    raise ValueError(f"{k}: {name} twice")
                out[name] = t
                break
        else:
            raise ValueError(f"vision tensor {k!r}: no name in VisionTower's (NAMES)")
    return out


class _Fp32Ops:
    """TF32 off for cuBLAS matmuls and cuDNN convolutions while the tower runs, and the caller's settings back after.
    Both are process-wide flags, not contexts (engine/gdn.py `_tf32_ctx` makes the matmul flag one, the other way).
    A setting already off is not touched. The matmul side goes by `torch.set_float32_matmul_precision("highest")`
    and the cuDNN side by `cudnn.allow_tf32`: on torch 2.13 that keeps `cuda.matmul.allow_tf32`,
    `cudnn.allow_tf32` and `get_float32_matmul_precision()` readable inside and every setting as it was after, from
    the default state, after `allow_tf32 = True` and after a precision of "high" (setting `cuda.matmul.allow_tf32`
    after "high" makes the precision unreadable; the new `fp32_precision` API makes `cudnn.allow_tf32` unreadable).
    The flags are read and set on the calling thread's process; the tower runs on the forward's thread (the prompt
    chunk's `embed.image_rows`, the server's warm-up), as every other op does."""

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


class Tower(VisionTower):
    """engine/vision.py's `VisionTower`, its code unchanged, whose `encode` runs with TF32 off (`_Fp32Ops`). The
    served tower computes in fp32 (round 4 ruling R4-S3-2); TF32 keeps 10 mantissa bits, and a TF32 conv3d is the
    kind of rounding that moved the vendor's own bf16 tower's worst row by 0.076 to 0.590 (round 4 VR2's A/B). The
    flags are the tower's alone: set on entry, given back on exit, so no other family's ops see them."""

    def encode(self, pixel_values: torch.Tensor, grid: tuple[int, int, int]) -> torch.Tensor:
        with _Fp32Ops():
            return super().encode(pixel_values, grid)


def load_tower(folder: str, device="cuda", dtype=torch.float32) -> Tower:
    """The vision folder's tower and projector as engine/vision.py's `VisionTower` (its code unchanged; it refuses a
    missing tensor), in `dtype`: fp32 by default, the served tower (round 4 ruling R4-S3-2: the bf16 weights cast
    once, 1,736,995,776 B), whose `encode` runs with TF32 off (`Tower`); bf16 by argument."""
    from safetensors.torch import load_file
    with open(os.path.join(folder, CONFIG_FILE)) as f:
        cfg = vision_config(json.load(f))
    return Tower(cfg, tower_tensors(load_file(os.path.join(folder, TOWER_FILE), device="cpu")), device=device,
                 dtype=dtype)
