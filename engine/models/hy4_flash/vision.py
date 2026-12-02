"""Hy4-flash's vision tower (`model.vit.*`), image processor, and 3D mRoPE prompt rows.

An EXL3 (or BF16) Hy4-flash checkpoint carries Tencent's 27-layer SigLIP-family vision transformer and
its `perceive` 2x2 patch merger (`model.vit.*`, 927 tensors in the EXL3 packs: 5-bit EXL3 projections
with biases, BF16/FP16 embeddings, LayerNorms, RMSNorm, 2x2 stride-2 + 1x1 Conv2d merger, and learned
`image_newline`). `Hy4Pack` skips `vit.*` when loading the trunk; this module loads them from the
shard(s) that hold `model.vit.*` and runs the entire vision forward in fp32 with CUDA TF32 disabled
inside `encode()` (`_no_tf32`), casting once to the trunk's dtype (`bf16`) at the merger's output.

Three differences from Qwen3.5's `engine/vision.py` (matched step for step against Tencent's
`HYV4VLVisionModel`, `HYV4VLImageProcessorPil`, `HYV4FlashProcessor`, and `HYV4FlashModel.get_rope_index`):

  * **Normalization & patch grid (`Hy4Preprocessor`).** `smart_resize` rounds to `patch_size * merge_size = 32`
    within `[min_pixels, max_pixels]` (`4,096..4,194,304`), resizes with PIL `BICUBIC`, rescales by `1/255`,
    and normalizes with `mean = [0.5, 0.5, 0.5]`, `std = [0.5, 0.5, 0.5]` (from `processor_config.json`, not
    CLIP). Patches are packed in `(gh // 2, 2, gw // 2, 2, 3, 16, 16)` order -> `[gh * gw, 768]` fp32.
  * **Tower & merger (`Hy4VisionTower`).** `patch_embedding` `Conv2d(3, 1152, 16, stride=16)` plus bilinearly
    interpolated `position_embedding[1:]` (`128x128` grid, `scale_factor = ((h + 0.1) / 128, (w + 0.1) / 128)`,
    `align_corners=False`); 27 non-causal ViT blocks without rotary or sinks (`eps = 1e-5`, exact erf `gelu`,
    EXL3 projections rotated and accumulated in fp32, `dense_h_to_4h` sliced to `4,304` before bias + `gelu`
    and zero-padded back to `4,352` for `dense_4h_to_h`); `perceive` RMSNorm (`eps = 1e-5`), `Conv2d(1152,
    4608, 2, stride=2)`, `gelu`, `Conv2d(4608, 3072, 1)`, and `image_newline` appended at the end of each
    merged row -> `[mh * (mw + 1), 3072]`.
  * **Prompt rows & 3D mRoPE (`Hy4Image`, `hy4_rope_positions`, `Hy4MMContext`).** Each image placeholder
    (`120120`) expands to `mh * (mw + 1)` rows (leaving `<|image_start|>` and `<|image_end|>` as single text
    tokens around the span). Inside a span starting at rotary coordinate `cur`, row `(r, c)` (`0 <= r < mh`,
    `0 <= c <= mw`) carries `(cur, cur + r, cur + c)`, and text after the span resumes at
    `cur + max(mh, mw + 1)` (`delta = pos3.max() + 1 - len(ids)`).
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from engine.vision import EmbedCache, Image, MMContext, Span, _sdpa, digest_of, expand, key_id

VIT_PREFIXES = ("model.vit.", "vit.")


class _Fp32Ops:
    """Disable TF32 for fp32 matmuls and cuDNN convolutions while any vision encode is active.

    With side-slot images enabled, concurrent slots may encode on separate threads. A reference count
    under a lock ensures TF32 stays off until the last active encode exits, restoring the caller's
    exact matmul precision and cuDNN flag afterwards.
    """

    _lk = threading.Lock()
    _inside = 0
    _saved = None

    def __enter__(self):
        cls = type(self)
        with cls._lk:
            if cls._inside == 0:
                prec, cudnn = torch.get_float32_matmul_precision(), torch.backends.cudnn.allow_tf32
                if prec != "highest":
                    torch.set_float32_matmul_precision("highest")
                if cudnn:
                    torch.backends.cudnn.allow_tf32 = False
                cls._saved = (prec, cudnn)
            cls._inside += 1
        return self

    def __exit__(self, *exc):
        cls = type(self)
        with cls._lk:
            cls._inside -= 1
            if cls._inside == 0:
                prec, cudnn = cls._saved
                cls._saved = None
                if cudnn:
                    torch.backends.cudnn.allow_tf32 = True
                if prec != "highest":
                    torch.set_float32_matmul_precision(prec)
        return False


def _no_tf32():
    return _Fp32Ops()


# ------------------------------------------------------------------------------------ config
@dataclass
class Hy4VisionConfig:
    depth: int
    hidden_size: int
    num_heads: int
    intermediate_size: int
    out_hidden_size: int
    patch_size: int = 16
    temporal_patch_size: int = 1
    spatial_merge_size: int = 2
    max_image_size: int = 2048
    in_channels: int = 3
    hidden_act: str = "gelu"
    eps: float = 1e-5
    interpolate_mode: str = "bilinear"
    image_token_id: int = 120120
    image_start_token_id: int = 120118
    image_end_token_id: int = 120119
    image_newline_token_id: int = 120121
    video_token_id: int = 120124
    min_pixels: int = 4096
    max_pixels: int = 4194304
    rescale_factor: float = 1.0 / 255.0
    image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    image_std: tuple[float, float, float] = (0.5, 0.5, 0.5)

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def patch_dim(self) -> int:
        return self.in_channels * self.temporal_patch_size * self.patch_size ** 2

    @property
    def position_edge(self) -> int:
        return self.max_image_size // self.patch_size

    @property
    def num_positions(self) -> int:
        return self.position_edge ** 2 + 1

    @property
    def factor(self) -> int:
        return self.patch_size * self.spatial_merge_size


def load_hy4_vision_config(snapshot: str) -> Hy4VisionConfig | None:
    """Read Hy4-flash's `vision_config` and `processor_config.json`; None if the checkpoint has no tower."""
    cfg_path = os.path.join(snapshot, "config.json")
    if not os.path.isfile(cfg_path):
        return None
    with open(cfg_path) as f:
        raw = json.load(f)
    v = raw.get("vision_config")
    if not v:
        return None
    mt = v.get("model_type")
    if mt not in (None, "hy_v4_flash", "hy_v4_vl", "hunyuan_vl"):
        return None
    hidden_act = str(v.get("hidden_act", "gelu"))
    if hidden_act not in ("gelu", "gelu_new_exact"):
        raise NotImplementedError(f"Hy4 vision hidden_act={hidden_act!r} is not implemented")
    interp = str(v.get("interpolate_mode", "bilinear"))
    if interp != "bilinear":
        raise NotImplementedError(f"Hy4 vision interpolate_mode={interp!r} is not implemented")
    tpatch = int(v.get("temporal_patch_size", 1))
    if tpatch != 1:
        raise NotImplementedError(f"Hy4 vision temporal_patch_size={tpatch} is not implemented")

    ip: dict = {}
    for name in ("processor_config.json", "preprocessor_config.json"):
        p = os.path.join(snapshot, name)
        if os.path.isfile(p):
            with open(p) as f:
                loaded = json.load(f)
            ip = loaded.get("image_processor") if isinstance(loaded.get("image_processor"), dict) else loaded
            break
    size = ip.get("size") if isinstance(ip.get("size"), dict) else {}
    min_px = int(ip.get("min_pixels") or size.get("shortest_edge") or 4096)
    max_px = int(ip.get("max_pixels") or size.get("longest_edge") or 4194304)
    # HYV4VLVisionConfig.attribute_map maps layer_norm_eps -> rms_norm_eps; both norms read the same epsilon.
    eps = float(v.get("rms_norm_eps", v.get("layer_norm_eps", 1e-5)))
    merge = int(v.get("spatial_merge_size", raw.get("spatial_merge_size", ip.get("merge_size", 2))))
    return Hy4VisionConfig(
        depth=int(v["num_hidden_layers"]),
        hidden_size=int(v["hidden_size"]),
        num_heads=int(v.get("num_attention_heads", v.get("attention_heads", 16))),
        intermediate_size=int(v["intermediate_size"]),
        out_hidden_size=int(v["out_hidden_size"]),
        patch_size=int(v.get("patch_size", 16)),
        temporal_patch_size=tpatch,
        spatial_merge_size=merge,
        max_image_size=int(v.get("max_image_size", 2048)),
        in_channels=int(v.get("num_channels", v.get("in_channels", 3))),
        hidden_act=hidden_act,
        eps=eps,
        interpolate_mode=interp,
        image_token_id=int(raw["image_token_id"]),
        image_start_token_id=int(raw.get("image_start_token_id", -1)),
        image_end_token_id=int(raw.get("image_end_token_id", -1)),
        image_newline_token_id=int(raw.get("image_newline_token_id", -1)),
        video_token_id=int(raw.get("video_token_id", -1)),
        min_pixels=min_px,
        max_pixels=max_px,
        rescale_factor=float(ip.get("rescale_factor", 1.0 / 255.0)),
        image_mean=tuple(float(x) for x in ip.get("image_mean", (0.5, 0.5, 0.5))),
        image_std=tuple(float(x) for x in ip.get("image_std", (0.5, 0.5, 0.5))),
    )


# ------------------------------------------------------------------------------------ processor
class Hy4Image(Image):
    """Preprocessed Hy4 image whose prompt row count includes the `image_newline` at the end of every merged row."""

    def tokens(self, merge: int) -> int:
        t, h, w = self.grid
        return int(t) * (int(h) // int(merge)) * (int(w) // int(merge) + 1)


def smart_resize(height: int, width: int, factor: int = 32, min_pixels: int = 4096,
                 max_pixels: int = 4194304) -> tuple[int, int]:
    """`HYV4VLImageProcessorPil`'s `smart_resize` step for step."""
    if min(height, width) <= 0:
        raise ValueError(f"image dimensions must be positive, got {height}x{width}")
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}"
        )
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


def patchify(image: np.ndarray, patch_size: int, merge_size: int,
             temporal_patch_size: int = 1) -> tuple[torch.Tensor, tuple[int, int, int]]:
    """`[3, H, W]` fp32 -> `([gh * gw, 3 * t * ps * ps]` fp32, `(1, gh, gw))` (`HYV4VLImageProcessorPil.patchify`)."""
    arr = np.asarray(image, dtype=np.float32)
    ch, rh, rw = arr.shape
    gh, gw = rh // patch_size, rw // patch_size
    patches = arr.reshape(ch, gh // merge_size, merge_size, patch_size, gw // merge_size, merge_size, patch_size)
    patches = np.transpose(patches, (1, 2, 4, 5, 0, 3, 6))
    if temporal_patch_size != 1:
        patches = np.broadcast_to(
            patches[:, :, :, :, :, None, :, :],
            (*patches.shape[:5], temporal_patch_size, *patches.shape[5:]),
        )
    flat = np.ascontiguousarray(patches.reshape(gh * gw, ch * temporal_patch_size * patch_size * patch_size),
                                dtype=np.float32)
    return torch.from_numpy(flat), (1, gh, gw)


class Hy4Preprocessor:
    """PIL-backed native image processor matching `HYV4VLImageProcessorPil` with `processor_config.json`."""

    backend = "pil"

    def __init__(self, cfg: Hy4VisionConfig, max_pixels: int = 0):
        self.cfg = cfg
        self.merge = cfg.spatial_merge_size
        self.min_pixels = cfg.min_pixels
        self.max_pixels = min(cfg.max_pixels, max(cfg.min_pixels, int(max_pixels))) if max_pixels else cfg.max_pixels
        self.proc = self

    def __call__(self, pil, source: str = "") -> Hy4Image:
        from PIL import Image as PILImage
        c = self.cfg
        if pil.mode != "RGB":
            pil = pil.convert("RGB")
        rh, rw = smart_resize(pil.height, pil.width, factor=c.factor, min_pixels=self.min_pixels,
                              max_pixels=self.max_pixels)
        if (pil.height, pil.width) != (rh, rw):
            pil = pil.resize((rw, rh), resample=PILImage.Resampling.BICUBIC)
        arr = np.asarray(pil, dtype=np.float32).transpose(2, 0, 1) * np.float32(c.rescale_factor)
        mean = np.asarray(c.image_mean, dtype=np.float32).reshape(3, 1, 1)
        std = np.asarray(c.image_std, dtype=np.float32).reshape(3, 1, 1)
        arr = (arr - mean) / std
        pv, grid = patchify(arr, c.patch_size, c.spatial_merge_size, c.temporal_patch_size)
        return Hy4Image(pixel_values=pv, grid=grid, digest=digest_of(pv, grid), source=source)


# ------------------------------------------------------------------------------------ prompt & mRoPE
def hy4_rope_positions(n: int, spans: list[Span], grids: list[tuple[int, int, int]],
                       merge: int) -> tuple[torch.Tensor, int]:
    """`([3, n] long, delta)` matching `HYV4FlashModel.get_rope_index`: each image frame is a
    `lh x (lw + 1)` grid (the last column is `image_newline`), advancing `cur` by `max(lh, lw + 1)` per frame."""
    parts: list[torch.Tensor] = []
    cur = 0
    row = 0
    for s in spans:
        if s.start > row:
            L = s.start - row
            parts.append(torch.arange(L, dtype=torch.long).view(1, -1).expand(3, -1) + cur)
            cur += L
        t, h, w = (int(g) for g in grids[s.image])
        lt, lh, lw = t, h // merge, w // merge
        if lt * lh * (lw + 1) != s.n:
            raise ValueError(f"span of {s.n} rows for a {lt}x{lh}x({lw}+1) merged Hy4 grid")
        blk = max(lh, lw + 1)
        pt = torch.arange(lt, dtype=torch.long) * blk
        ph = torch.arange(lh, dtype=torch.long)
        pw = torch.arange(lw + 1, dtype=torch.long)
        tg, hg, wg = torch.meshgrid(pt, ph, pw, indexing="ij")
        vpos = torch.stack([tg, hg + tg, wg + tg], dim=0).reshape(3, -1) + cur
        parts.append(vpos)
        cur = int(vpos.max().item()) + 1
        row = s.start + s.n
    if n > row:
        L = n - row
        parts.append(torch.arange(L, dtype=torch.long).view(1, -1).expand(3, -1) + cur)
        cur += L
    pos = torch.cat(parts, dim=1) if parts else torch.zeros(3, 0, dtype=torch.long)
    delta = (int(pos.max().item()) + 1 - n) if n else 0
    return pos.long(), delta


class Hy4MMContext(MMContext):
    """One request's images for `Hy4FlashEngine`: `pos3` `[3, n]` on the host, `delta`, `key_ids`, and
    lazy `embeds(j)` backed by `EmbedCache`."""

    def __init__(self, ids: list[int], spans: list[Span], images: list[Image], tower: "Hy4VisionTower", *,
                 cache: EmbedCache | None = None, on_encode=None):
        self.n = len(ids)
        self.spans = spans
        self.images = images
        self.tower = tower
        self.merge = tower.cfg.spatial_merge_size
        self.pos3, self.delta = hy4_rope_positions(self.n, spans, [im.grid for im in images], self.merge)
        self.cache = cache
        self.on_encode = on_encode
        self._emb: dict[int, torch.Tensor] = {}
        self.encoded = 0
        self.key_ids = list(ids)
        for s in spans:
            kid = key_id(images[s.image].digest)
            self.key_ids[s.start:s.start + s.n] = [kid] * s.n

    def rows(self, eng, h, start: int, T: int):
        raise TypeError("Hy4FlashEngine reads image rows through `_embed_chunk` and `_pos3_at`")


# ------------------------------------------------------------------------------------ tower
def _exl3_fp32(x: torch.Tensor, w, cut: int | None = None) -> torch.Tensor:
    """Evaluate an `EXL3Block` in pure fp32 (`hadamard128` input/output rotations and fp32 GEMM against the
    decoded trellis slab; caller holds `_no_tf32()`)."""
    from tools.exl3_linear import hadamard128, segments
    if x.shape[-1] < w.K:
        x = F.pad(x, (0, w.K - x.shape[-1]))
    M = x.shape[0]
    H = hadamard128(x.device)
    outs = []
    for g, n0, n1 in segments(w):
        xs = x * w.suh[g].float()
        xh = (xs.view(M, -1, 128) @ H).view(M, w.K)
        wi = w.inner(n0, n1).float()
        yp = xh @ wi
        y = (yp.view(M, -1, 128) @ H).view(M, n1 - n0) * w.svh[n0:n1].float()
        outs.append(y)
    y = outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)
    return y if cut is None else y[:, :cut]


class Hy4VisionTower:
    """Tencent's `HYV4VLVisionModel` over checkpoint `vit.*` tensors (plain or EXL3), executed in fp32 with
    CUDA TF32 disabled and cast to `dtype` (`bf16`) at the merger output."""

    side_images = True

    def __init__(self, cfg: Hy4VisionConfig, tensors: dict, device="cuda",
                 dtype: torch.dtype = torch.bfloat16):
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.t: dict = {}
        for k, v in tensors.items():
            if hasattr(v, "suh"):
                self.t[k] = v
            else:
                self.t[k] = v.to(device=device, dtype=torch.float32).contiguous()
        req = set(self._required())
        missing = sorted(req - set(self.t))
        if missing:
            raise RuntimeError(f"Hy4 vision tower is missing {len(missing)} tensors, e.g. {missing[:3]}")
        extra = sorted(set(self.t) - req)
        if extra:
            raise RuntimeError(f"Hy4 vision tower has {len(extra)} unexpected tensors, e.g. {extra[:3]}")
        edge = cfg.position_edge
        pos_w = self.t["embeddings.position_embedding.weight"]
        if tuple(pos_w.shape) != (cfg.num_positions, cfg.hidden_size):
            raise ValueError(f"position_embedding.weight is {tuple(pos_w.shape)}, expected {(cfg.num_positions, cfg.hidden_size)}")
        self._pos_grid = pos_w[1:].reshape(1, edge, edge, cfg.hidden_size).permute(0, 3, 1, 2).contiguous()
        self._stats_lk = threading.Lock()
        self.stats = {"images": 0, "patches": 0, "ms": 0.0}

    def _required(self) -> list[str]:
        out = [
            "embeddings.patch_embedding.weight", "embeddings.patch_embedding.bias",
            "embeddings.position_embedding.weight",
            "perceive.norm.weight",
            "perceive.proj.0.weight", "perceive.proj.0.bias",
            "perceive.proj.2.weight", "perceive.proj.2.bias",
            "perceive.image_newline",
        ]
        for i in range(self.cfg.depth):
            p = f"layers.{i}."
            out += [
                p + "input_layernorm.weight", p + "input_layernorm.bias",
                p + "post_attention_layernorm.weight", p + "post_attention_layernorm.bias",
                p + "self_attn.q_proj.weight", p + "self_attn.q_proj.bias",
                p + "self_attn.k_proj.weight", p + "self_attn.k_proj.bias",
                p + "self_attn.v_proj.weight", p + "self_attn.v_proj.bias",
                p + "self_attn.o_proj.weight", p + "self_attn.o_proj.bias",
                p + "mlp.dense_h_to_4h.weight", p + "mlp.dense_h_to_4h.bias",
                p + "mlp.dense_4h_to_h.weight", p + "mlp.dense_4h_to_h.bias",
            ]
        return out

    @property
    def nbytes(self) -> int:
        return sum(v.nbytes if hasattr(v, "suh") else v.numel() * v.element_size() for v in self.t.values())

    def activation_bytes(self, n_patches: int) -> int:
        """Upper-bound peak activation bytes in fp32 for one image of `n_patches` patches."""
        c = self.cfg
        wide = max(c.intermediate_size, -(-c.intermediate_size // 128) * 128)
        per = 4 * (8 * c.hidden_size + 3 * wide + 2 * c.patch_dim)
        slab = 4 * wide * c.hidden_size
        return int(n_patches) * per + slab

    def _lin(self, x: torch.Tensor, base: str, cut: int | None = None) -> torch.Tensor:
        w = self.t[base + ".weight"]
        b = self.t[base + ".bias"]
        if cut is not None and b.shape[-1] != cut:
            b = b[..., :cut]
        if hasattr(w, "suh"):
            return _exl3_fp32(x, w, cut=cut) + b
        return F.linear(x, w[:cut] if cut is not None else w, b)

    def _positions(self, t_frames: int, h: int, w: int) -> torch.Tensor:
        edge = self.cfg.position_edge
        pos = F.interpolate(
            self._pos_grid,
            scale_factor=((int(h) + 0.1) / edge, (int(w) + 0.1) / edge),
            mode="bilinear",
            align_corners=False,
        )
        return pos.permute(0, 2, 3, 1).reshape(h * w, self.cfg.hidden_size).repeat(t_frames, 1)

    def _attn(self, x: torch.Tensor, p: str, seglen: int) -> torch.Tensor:
        c = self.cfg
        S = x.shape[0]
        q = self._lin(x, p + "self_attn.q_proj").view(1, S, c.num_heads, c.head_dim).transpose(1, 2)
        k = self._lin(x, p + "self_attn.k_proj").view(1, S, c.num_heads, c.head_dim).transpose(1, 2)
        v = self._lin(x, p + "self_attn.v_proj").view(1, S, c.num_heads, c.head_dim).transpose(1, 2)
        scale = c.head_dim ** -0.5
        outs = []
        for qs, ks, vs in zip(q.split(seglen, dim=2), k.split(seglen, dim=2), v.split(seglen, dim=2)):
            outs.append(_sdpa(qs, ks, vs, scale).transpose(1, 2).contiguous())
        o = (outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)).reshape(S, c.hidden_size)
        return self._lin(o, p + "self_attn.o_proj")

    def _mlp(self, x: torch.Tensor, p: str) -> torch.Tensor:
        h = F.gelu(self._lin(x, p + "mlp.dense_h_to_4h", cut=self.cfg.intermediate_size))
        return self._lin(h, p + "mlp.dense_4h_to_h", cut=self.cfg.hidden_size)

    def _perceive(self, x: torch.Tensor, t_frames: int, h: int, w: int) -> torch.Tensor:
        c, t = self.cfg, self.t
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + c.eps) * t["perceive.norm.weight"]
        x = x.reshape(t_frames, h, w, c.hidden_size).permute(0, 3, 1, 2).contiguous()
        x = F.conv2d(x, t["perceive.proj.0.weight"], t["perceive.proj.0.bias"], stride=c.spatial_merge_size)
        x = F.gelu(x)
        x = F.conv2d(x, t["perceive.proj.2.weight"], t["perceive.proj.2.bias"])
        bsz, ch, mh, mw = x.shape
        nl = t["perceive.image_newline"].reshape(1, ch, 1, 1).expand(bsz, ch, mh, 1)
        x = torch.cat([x, nl], dim=-1)
        return x.reshape(bsz, ch, -1).permute(0, 2, 1).reshape(-1, ch)

    @torch.no_grad()
    def encode(self, pixel_values: torch.Tensor, grid: tuple[int, int, int]) -> torch.Tensor:
        """Encode one image (`pixel_values` `[t*h*w, patch_dim]`, `grid = (t, h, w)`) -> `[t * mh * (mw + 1), out_hidden]`."""
        t0 = time.perf_counter()
        c = self.cfg
        t_frames, h, w = (int(g) for g in grid)
        n = t_frames * h * w
        if pixel_values.shape != (n, c.patch_dim):
            raise ValueError(f"{tuple(pixel_values.shape)} patches for a {t_frames}x{h}x{w} grid")
        if h % c.spatial_merge_size or w % c.spatial_merge_size:
            raise ValueError(f"grid {h}x{w} must be divisible by merge {c.spatial_merge_size}")
        with _no_tf32():
            px = pixel_values.to(device=self.device, dtype=torch.float32).reshape(
                n, c.in_channels, c.patch_size, c.patch_size
            )
            x = F.conv2d(
                px, self.t["embeddings.patch_embedding.weight"], self.t["embeddings.patch_embedding.bias"],
                stride=c.patch_size,
            ).reshape(n, c.hidden_size)
            x = x + self._positions(t_frames, h, w)
            seglen = h * w
            for i in range(c.depth):
                p = f"layers.{i}."
                y = F.layer_norm(x, (c.hidden_size,), self.t[p + "input_layernorm.weight"],
                                 self.t[p + "input_layernorm.bias"], c.eps)
                x = x + self._attn(y, p, seglen)
                y = F.layer_norm(x, (c.hidden_size,), self.t[p + "post_attention_layernorm.weight"],
                                 self.t[p + "post_attention_layernorm.bias"], c.eps)
                x = x + self._mlp(y, p)
            out = self._perceive(x, t_frames, h, w).to(self.dtype)
        with self._stats_lk:
            self.stats["images"] += 1
            self.stats["patches"] += n
            self.stats["ms"] += (time.perf_counter() - t0) * 1e3
        return out

    # --- server/app.py `_load_vision` & `_vision_context` hooks ---
    def preprocessor(self, max_pixels: int = 0) -> Hy4Preprocessor:
        return Hy4Preprocessor(self.cfg, max_pixels=max_pixels)

    def warm(self) -> None:
        m = self.cfg.spatial_merge_size * 2
        self.encode(torch.zeros(m * m, self.cfg.patch_dim, dtype=torch.float32), (1, m, m))

    def context(self, ids: list[int], images: list[Image], cache: EmbedCache | None = None,
                on_encode=None) -> tuple[list[int], Hy4MMContext]:
        full, spans = expand(list(ids), images, self.cfg.image_token_id, self.cfg.spatial_merge_size)
        return full, Hy4MMContext(full, spans, images, self, cache=cache, on_encode=on_encode)


def _strip_vit(key: str) -> str | None:
    for pre in VIT_PREFIXES:
        if key.startswith(pre):
            return key[len(pre):]
    return None


def load_tower(snapshot: str, cfg: Hy4VisionConfig | None = None, device="cuda",
               dtype: torch.dtype = torch.bfloat16) -> Hy4VisionTower | None:
    """Load `model.vit.*` (EXL3 or plain) from `snapshot`'s safetensors shards; None if no `vit.*` tensors exist."""
    from safetensors import safe_open
    from tools.exl3_linear import EXL3Block, MUL1, unpack_signs

    cfg = cfg or load_hy4_vision_config(snapshot)
    if cfg is None or not os.path.isdir(snapshot):
        return None
    idx_path = os.path.join(snapshot, "model.safetensors.index.json")
    if os.path.isfile(idx_path):
        with open(idx_path) as f:
            wm = json.load(f)["weight_map"]
        files = sorted(v for v in {v for k, v in wm.items() if _strip_vit(k) is not None}
                       if os.path.isfile(os.path.join(snapshot, v)))
    else:
        files = sorted(n for n in os.listdir(snapshot) if n.endswith(".safetensors"))
    if not files:
        return None

    raw_tensors: dict[str, torch.Tensor] = {}
    for fn in files:
        with safe_open(os.path.join(snapshot, fn), framework="pt", device="cpu") as f:
            for key in f.keys():
                sub = _strip_vit(key)
                if sub is not None:
                    raw_tensors[sub] = f.get_tensor(key)
    if not raw_tensors:
        return None

    exl3_bases = sorted(k[:-len(".trellis")] for k in raw_tensors if k.endswith(".trellis"))
    skip = set()
    tensors: dict = {}
    for base in exl3_bases:
        if (base + ".mcg") in raw_tensors:
            raise ValueError(f"vit.{base}: the mcg codebook is not supported (mul1 only)")
        mul1_k = base + ".mul1"
        if mul1_k not in raw_tensors:
            raise ValueError(f"vit.{base}: missing mul1 marker")
        m = int(raw_tensors[mul1_k].view(torch.int32).reshape(-1)[0].item()) & 0xFFFFFFFF
        if m != MUL1:
            raise ValueError(f"vit.{base}: mul1 {m:#x} != {MUL1:#x}")
        suh = raw_tensors[base + ".suh"] if (base + ".suh") in raw_tensors else unpack_signs(raw_tensors[base + ".su"])
        svh = raw_tensors[base + ".svh"] if (base + ".svh") in raw_tensors else unpack_signs(raw_tensors[base + ".sv"])
        tensors[base + ".weight"] = EXL3Block(
            raw_tensors[base + ".trellis"].to(device), suh.to(device), svh.to(device), out_fp32=True
        )
        skip |= {f"{base}.{s}" for s in ("trellis", "suh", "svh", "su", "sv", "mul1")}

    for k, v in raw_tensors.items():
        if k not in skip:
            tensors[k] = v
    return Hy4VisionTower(cfg, tensors, device=device, dtype=dtype)
