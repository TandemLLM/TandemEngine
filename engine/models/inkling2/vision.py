"""Inkling 2 23-layer Vision Transformer (`inkling2_vision`), patch preprocessor & 1D MMContext."""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.vision import EmbedCache, Image, Span, digest_of, expand, key_id

_VISUAL_PREFIXES = ("model.visual.", "visual.", "vision_tower.")
_CLIP_MEAN_NP = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_CLIP_STD_NP = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


class _Fp32VisionGuard:
    """Thread-safe guard forcing fp32 without TF32 on CUDA while vision tower encodes."""
    _lk = threading.Lock()
    _inside = 0
    _saved = None

    def __enter__(self):
        with self._lk:
            if type(self)._inside == 0:
                prec = torch.get_float32_matmul_precision()
                cudnn = torch.backends.cudnn.allow_tf32
                cuda_mm = torch.backends.cuda.matmul.allow_tf32
                if prec != "highest":
                    torch.set_float32_matmul_precision("highest")
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                type(self)._saved = (prec, cudnn, cuda_mm)
            type(self)._inside += 1
        return self

    def __exit__(self, *exc):
        with self._lk:
            type(self)._inside -= 1
            if type(self)._inside == 0 and type(self)._saved is not None:
                prec, cudnn, cuda_mm = type(self)._saved
                torch.set_float32_matmul_precision(prec)
                torch.backends.cuda.matmul.allow_tf32 = cuda_mm
                torch.backends.cudnn.allow_tf32 = cudnn
                type(self)._saved = None


@dataclass
class Inkling2VisionConfig:
    depth: int
    hidden_size: int
    num_heads: int
    out_hidden_size: int
    patch_size: int = 20
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    image_token_id: int = 200054

    @property
    def super_patch(self) -> int:
        return self.patch_size * self.spatial_merge_size

    @property
    def patch_dim(self) -> int:
        return self.temporal_patch_size * self.super_patch * self.super_patch * 3


class Inkling2Preprocessor:
    """Preprocessor matching `Inkling2ImageProcessor` (`patch_size=40` black-padded, CLIP mean/std)."""

    backend = "pil"

    def __init__(self, vcfg: Inkling2VisionConfig, max_pixels: int = 0):
        self.vcfg = vcfg
        self.max_pixels = int(max_pixels)
        self.proc = self
        self.merge = int(vcfg.spatial_merge_size)
        self.sp = vcfg.super_patch
        self.tp = vcfg.temporal_patch_size

    def __call__(self, pil, source: str = "") -> Image:
        from PIL import Image as PILImage
        if pil.mode in ("RGBA", "LA") or (pil.mode == "P" and "transparency" in pil.info):
            rgba = np.array(pil.convert("RGBA"), dtype=np.uint16)
            h, w, _ = rgba.shape
            yy, xx = np.ogrid[:h, :w]
            bg = np.where((xx // 8 + yy // 8) % 2 == 0, 204, 153).astype(np.uint16)
            a = rgba[:, :, 3:4]
            pixels = ((rgba[:, :, :3] * a + bg[:, :, None] * (255 - a) + 127) // 255).astype(np.uint8)
        else:
            pixels = np.array(pil.convert("RGB"), dtype=np.uint8)

        h, w, _ = pixels.shape
        if self.max_pixels > 0 and h * w > self.max_pixels:
            scale = (self.max_pixels / float(h * w)) ** 0.5
            nh = max(self.sp, int(h * scale))
            nw = max(self.sp, int(w * scale))
            pixels = np.array(PILImage.fromarray(pixels).resize((nw, nh), PILImage.Resampling.BICUBIC), dtype=np.uint8)
            h, w, _ = pixels.shape

        sp = self.sp
        rows, cols = (h + sp - 1) // sp, (w + sp - 1) // sp
        padded = np.full((rows * sp, cols * sp, 3), -1.0, dtype=np.float32)
        padded[:h, :w] = pixels
        normed = (padded / np.float32(255.0) - _CLIP_MEAN_NP) / _CLIP_STD_NP
        patches = (
            torch.from_numpy(normed)
            .reshape(rows, sp, cols, sp, 3)
            .permute(0, 2, 1, 3, 4)
            .reshape(rows * cols, 1, sp, sp, 3)
            .to(torch.bfloat16)
            .repeat(1, self.tp, 1, 1, 1)
            .contiguous()
        )
        m = self.vcfg.spatial_merge_size
        grid = (1, rows * m, cols * m)
        return Image(pixel_values=patches, grid=grid, digest=digest_of(patches, grid), source=source)


class Inkling2MMContext:
    """1D relative-position `MMContext` for Inkling 2 (`ImageRows` + server cache key contract)."""

    def __init__(self, ids: list[int], spans: list[Span], images: list[Image], tower,
                 cache: EmbedCache | None = None, on_encode=None):
        self.n = len(ids)
        self.spans = spans
        self.images = images
        self.tower = tower
        self.merge = tower.cfg.spatial_merge_size
        self.pos3 = torch.arange(self.n, dtype=torch.long).view(1, -1).expand(3, -1).contiguous()
        self.delta = 0
        self.axes: list[int] = []
        self.cache = cache
        self.on_encode = on_encode
        self._emb: dict[int, torch.Tensor] = {}
        self.encoded = 0
        self.key_ids = list(ids)
        for s in spans:
            kid = key_id(images[s.image].digest)
            self.key_ids[s.start:s.start + s.n] = [kid] * s.n

    @property
    def image_tokens(self) -> int:
        return sum(s.n for s in self.spans)

    def release(self) -> None:
        self._emb.clear()

    def embeds(self, j: int) -> torch.Tensor:
        x = self._emb.get(j)
        if x is not None:
            return x
        img = self.images[j]
        x = self.cache.get(img.digest) if self.cache is not None else None
        if x is None:
            if self.on_encode is not None:
                self.on_encode(j + 1, len(self.images))
            try:
                t, gh, gw = img.grid
                m = self.merge
                grid_t = torch.tensor([[t, gh // m, gw // m]], dtype=torch.int64)
                x = self.tower.encode(img.pixel_values, grid_t)
            finally:
                if self.on_encode is not None:
                    self.on_encode(None, None)
            self.encoded += 1
            if self.cache is not None:
                self.cache.put(img.digest, x)
        self._emb[j] = x
        return x


def bilinear_pos_emb(grid: torch.Tensor, y: torch.Tensor, x: torch.Tensor,
                     heights: torch.Tensor, widths: torch.Tensor) -> torch.Tensor:
    def _weights(indices, targets, size):
        center = (size / targets.float()) * (indices.float() + 0.5)
        dist = torch.arange(size, device=grid.device)[None, :] + 0.5
        w = (1.0 - (dist - center[:, None]).abs()).clamp(min=0.0)
        return w / w.sum(dim=1, keepdim=True)

    return torch.einsum(
        "ni,nj,ijd->nd",
        _weights(y, heights, grid.shape[0]),
        _weights(x, widths, grid.shape[1]),
        grid.float(),
    ).to(grid.dtype)


def rotary_2d(q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dim = q.shape[-1]
    freqs = 1.0 / (10000.0 ** (torch.arange(0, dim, 4, device=q.device, dtype=torch.float32) / dim))
    angles = torch.cat((positions[:, 1, None] * freqs, positions[:, 0, None] * freqs), dim=-1)
    phase = torch.polar(torch.ones_like(angles), angles)
    cos, sin = phase.real[:, None, :], phase.imag[:, None, :]

    def _rot(val: torch.Tensor) -> torch.Tensor:
        pairs = val.float().reshape(*val.shape[:-1], -1, 2)
        ev, od = pairs[..., 0], pairs[..., 1]
        return torch.stack((ev * cos - od * sin, ev * sin + od * cos), dim=-1).flatten(-2).to(val.dtype)

    return _rot(q), _rot(k)


class Inkling2VisionEncoder(nn.Module):
    """Exact 23-layer Inkling 2 ViT matching `sgl_inkling2_vision.py` (fp32 + TF32 off during encode)."""

    side_images = True

    def __init__(self, vision_config: dict, text_hidden_size: int):
        super().__init__()
        self.config = dict(vision_config)
        self.text_hidden_size = int(text_hidden_size)
        self.patch_size = int(vision_config["native_patch_size"])
        self.merge_size = int(vision_config["adapter_merge_size"])
        self.temporal_patch_size = int(vision_config["temporal_patch_size"])
        width = int(vision_config["hidden_size"])
        heads = int(vision_config["num_attention_heads"])
        eps = float(vision_config["layer_norm_eps"])
        mlp_inter = int(width * float(vision_config["mlp_ratio"]))
        grid_sz = int(vision_config["posemb_grid_size"])
        proj_h = int(vision_config["projection_hidden_dim"])
        proj_bias = bool(vision_config["projector_bias"])

        self.cfg = Inkling2VisionConfig(
            depth=int(vision_config["num_hidden_layers"]),
            hidden_size=width,
            num_heads=heads,
            out_hidden_size=self.text_hidden_size,
            patch_size=self.patch_size,
            temporal_patch_size=self.temporal_patch_size,
            spatial_merge_size=self.merge_size,
            image_token_id=int(vision_config.get("image_token_id", 200054)),
        )
        self.dtype = torch.bfloat16
        self.stats = {"images": 0, "patches": 0, "ms": 0.0}
        self.t: dict = {}
        self.nbytes = 0

        self.backbone = nn.Module()
        emb = nn.Module()
        emb.patch_embedding = nn.Linear(3 * self.patch_size ** 2, width, bias=False)
        emb.position_embedding = nn.Parameter(torch.empty(grid_sz ** 2, width))
        emb.class_embedding = nn.Parameter(torch.empty(width))
        emb.cls_position_embedding = nn.Parameter(torch.empty(width))
        self.backbone.embeddings = emb
        self.backbone.ln_pre = nn.LayerNorm(width, eps=eps)

        layers = []
        for _ in range(int(vision_config["num_hidden_layers"])):
            lyr = nn.Module()
            lyr.ln_1 = nn.LayerNorm(width, eps=eps)
            attn = nn.Module()
            attn.num_heads = heads
            attn.head_dim = width // heads
            attn.q_proj = nn.Linear(width, width)
            attn.k_proj = nn.Linear(width, width)
            attn.v_proj = nn.Linear(width, width)
            attn.out_proj = nn.Linear(width, width)
            lyr.self_attn = attn
            lyr.ln_2 = nn.LayerNorm(width, eps=eps)
            mlp = nn.Module()
            mlp.c_fc = nn.Linear(width, mlp_inter)
            mlp.c_proj = nn.Linear(mlp_inter, width)
            lyr.mlp = mlp
            lyr.ls_1 = nn.Module()
            lyr.ls_1.gamma = nn.Parameter(torch.empty(width))
            lyr.ls_2 = nn.Module()
            lyr.ls_2.gamma = nn.Parameter(torch.empty(width))
            layers.append(lyr)
        self.backbone.layers = nn.ModuleList(layers)
        self.proj_in = nn.Linear(self.merge_size ** 2 * width, proj_h, bias=proj_bias)
        self.proj_out = nn.Linear(proj_h, self.text_hidden_size, bias=proj_bias)

        self.register_buffer("_clip_mean", torch.tensor((0.48145466, 0.4578275, 0.40821073),
                                                       dtype=torch.float32).reshape(1, 1, 1, 1, 3), persistent=False)
        self.register_buffer("_clip_std", torch.tensor((0.26862954, 0.26130258, 0.27577711),
                                                      dtype=torch.float32).reshape(1, 1, 1, 1, 3), persistent=False)

    def encode(self, patches_bthwc: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        t0 = time.perf_counter()
        dev = next(self.parameters()).device
        with _Fp32VisionGuard(), torch.no_grad():
            x = patches_bthwc.to(device=dev, dtype=torch.float32)
            rgb = x * self._clip_std.to(dev) + self._clip_mean.to(dev)
            x = (2.0 * rgb - 1.0).mean(dim=1).permute(0, 3, 1, 2).contiguous()

            m, p = self.merge_size, self.patch_size
            grid = grid_thw.cpu().tolist()
            if not grid:
                return x.new_empty((0, self.text_hidden_size), dtype=self.dtype)
            pixels, positions, heights, widths = [], [], [], []
            for image, (_, height, width) in zip(x.split([h * w for _, h, w in grid]), grid):
                native = image.reshape(height, width, 3, m, p, m, p)
                native = native.permute(0, 3, 1, 5, 4, 6, 2).reshape(-1, p * p * 3)
                pixels.extend((native.new_zeros((1, native.shape[1])), native))
                rows = torch.arange(height * width * m * m, device=dev)
                coords = torch.stack((rows // (width * m), rows % (width * m)), -1)
                positions.extend((coords.new_zeros((1, 2)), coords))
                heights.append(rows.new_full((rows.numel() + 1,), height * m))
                widths.append(rows.new_full((rows.numel() + 1,), width * m))

            pixels_t = torch.cat(pixels)
            pos_t = torch.cat(positions)
            lengths = [h * w * m * m + 1 for _, h, w in grid]
            cu_seqlens = torch.tensor([0, *lengths], dtype=torch.int32, device=dev).cumsum(0, dtype=torch.int32)

            emb = self.backbone.embeddings
            hidden = F.linear(pixels_t, emb.patch_embedding.weight.float())
            gsz = int(self.config["posemb_grid_size"])
            hidden = hidden + bilinear_pos_emb(
                emb.position_embedding.float().reshape(gsz, gsz, -1),
                pos_t[:, 0], pos_t[:, 1], torch.cat(heights), torch.cat(widths),
            )
            cls_rows = cu_seqlens[:-1].long()
            hidden[cls_rows] = emb.class_embedding.float() + emb.cls_position_embedding.float()
            pos_t = (pos_t + 1).to(torch.int32)
            pos_t[cls_rows] = 0
            hidden = F.layer_norm(hidden, (hidden.shape[-1],), self.backbone.ln_pre.weight.float(),
                                  self.backbone.ln_pre.bias.float(), self.backbone.ln_pre.eps)

            for lyr in self.backbone.layers:
                h1 = F.layer_norm(hidden, (hidden.shape[-1],), lyr.ln_1.weight.float(),
                                  lyr.ln_1.bias.float(), lyr.ln_1.eps)
                sa = lyr.self_attn
                sh = (-1, sa.num_heads, sa.head_dim)
                q = F.linear(h1, sa.q_proj.weight.float(), sa.q_proj.bias.float()).reshape(sh)
                k = F.linear(h1, sa.k_proj.weight.float(), sa.k_proj.bias.float()).reshape(sh)
                v = F.linear(h1, sa.v_proj.weight.float(), sa.v_proj.bias.float()).reshape(sh)
                q, k = rotary_2d(q, k, pos_t)
                attn_o = torch.cat([
                    F.scaled_dot_product_attention(
                        qi.transpose(0, 1).unsqueeze(0),
                        ki.transpose(0, 1).unsqueeze(0),
                        vi.transpose(0, 1).unsqueeze(0),
                        scale=sa.head_dim ** -0.5,
                    ).squeeze(0).transpose(0, 1)
                    for qi, ki, vi in zip(q.split(lengths), k.split(lengths), v.split(lengths))
                ])
                attn_o = F.linear(attn_o.reshape(h1.shape), sa.out_proj.weight.float(), sa.out_proj.bias.float())
                hidden = hidden + attn_o * lyr.ls_1.gamma.float()

                h2 = F.layer_norm(hidden, (hidden.shape[-1],), lyr.ln_2.weight.float(),
                                  lyr.ln_2.bias.float(), lyr.ln_2.eps)
                mlp_h = F.gelu(F.linear(h2, lyr.mlp.c_fc.weight.float(), lyr.mlp.c_fc.bias.float()))
                mlp_o = F.linear(mlp_h, lyr.mlp.c_proj.weight.float(), lyr.mlp.c_proj.bias.float())
                hidden = hidden + mlp_o * lyr.ls_2.gamma.float()

            w_h = hidden.shape[-1]
            pooled = torch.cat([
                img[1:].reshape(h, m, w, m, w_h).permute(0, 2, 1, 3, 4).reshape(h * w, m * m * w_h)
                for img, (_, h, w) in zip(hidden.split(lengths), grid)
            ])
            p_in = F.gelu(F.linear(pooled, self.proj_in.weight.float(),
                                   None if self.proj_in.bias is None else self.proj_in.bias.float()))
            out = F.linear(p_in, self.proj_out.weight.float(),
                           None if self.proj_out.bias is None else self.proj_out.bias.float())
        self.stats["images"] += len(grid)
        self.stats["patches"] += int(patches_bthwc.shape[0])
        self.stats["ms"] += (time.perf_counter() - t0) * 1e3
        return out.to(self.dtype) if dev.type == "cuda" else out

    def activation_bytes(self, n_patches: int) -> int:
        """Upper-bound peak activation bytes in fp32 for one image of `n_patches` patches."""
        h = int(self.config.get("hidden_size", 1024))
        wide = int(round(h * float(self.config.get("mlp_ratio", 4.0))))
        t = int(self.config.get("temporal_patch_size", 2))
        p = int(self.config.get("native_patch_size", 20))
        patch_dim = 3 * t * p * p
        per = 4 * (8 * h + 3 * wide + 2 * patch_dim)
        slab = 4 * wide * h
        return int(n_patches) * per + slab

    def forward(self, patches_bthwc: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        return self.encode(patches_bthwc, grid_thw)

    # --- server/app.py `_load_vision` & `_vision_context` hooks ---
    def preprocessor(self, max_pixels: int = 0) -> Inkling2Preprocessor:
        return Inkling2Preprocessor(self.cfg, max_pixels=max_pixels)

    def warm(self) -> None:
        sp = self.cfg.super_patch
        self.encode(torch.zeros((1, self.temporal_patch_size, sp, sp, 3), dtype=self.dtype),
                    torch.tensor([[1, 1, 1]], dtype=torch.int64))

    def context(self, ids: list[int], images: list[Image], cache: EmbedCache | None = None,
                on_encode=None) -> tuple[list[int], Inkling2MMContext]:
        full, spans = expand(list(ids), images, self.cfg.image_token_id, self.cfg.spatial_merge_size)
        return full, Inkling2MMContext(full, spans, images, self, cache=cache, on_encode=on_encode)


def _strip_visual(key: str) -> str | None:
    for pre in _VISUAL_PREFIXES:
        if key.startswith(pre):
            return key[len(pre):]
    return None


def load_tower(snapshot: str, vc: dict, text_hidden_size: int, image_token_id: int = 200054,
               device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> Inkling2VisionEncoder | None:
    from safetensors import safe_open
    if not os.path.isdir(snapshot):
        return None
    idx_path = os.path.join(snapshot, "model.safetensors.index.json")
    if os.path.isfile(idx_path):
        with open(idx_path) as f:
            wm = json.load(f)["weight_map"]
        shards = sorted(v for v in {v for k, v in wm.items() if _strip_visual(k) is not None}
                        if os.path.isfile(os.path.join(snapshot, v)))
    else:
        shards = sorted(n for n in os.listdir(snapshot) if n.endswith(".safetensors") and n != "mtp.safetensors")
    if not shards:
        return None
    vis_sd: dict[str, torch.Tensor] = {}
    for s in shards:
        with safe_open(os.path.join(snapshot, s), framework="pt", device="cpu") as f:
            for k in f.keys():
                sub = _strip_visual(k)
                if sub is not None:
                    vis_sd[sub] = f.get_tensor(k)
    if not vis_sd:
        return None
    vcfg_dict = {**vc, "image_token_id": image_token_id}
    enc = Inkling2VisionEncoder(vcfg_dict, text_hidden_size)
    enc.load_state_dict(vis_sd, strict=True)
    enc = enc.to(device=device, dtype=dtype)
    enc.dtype = dtype
    enc.t = vis_sd
    enc.nbytes = sum(p.numel() * p.element_size() for p in enc.parameters())
    return enc


def serve_hooks(path: str, cfg, device: str):
    """Server `ctx.vision` hooks returning `(tower_of, config_of)`."""
    if getattr(cfg, "vision_config", None) is None:
        return None, lambda p: None

    img_tok = int(getattr(cfg, "image_token_id", None) or 200054)

    def config_of(snap: str):
        vc = getattr(cfg, "vision_config", None)
        if not vc:
            return None
        return Inkling2VisionConfig(
            depth=int(vc["num_hidden_layers"]),
            hidden_size=int(vc["hidden_size"]),
            num_heads=int(vc["num_attention_heads"]),
            out_hidden_size=int(cfg.hidden_size),
            patch_size=int(vc["native_patch_size"]),
            temporal_patch_size=int(vc["temporal_patch_size"]),
            spatial_merge_size=int(vc["adapter_merge_size"]),
            image_token_id=img_tok,
        )

    def tower_of(vcfg):
        return load_tower(cfg.path, cfg.vision_config, cfg.hidden_size, image_token_id=img_tok,
                          device=str(device), dtype=torch.bfloat16)

    return tower_of, config_of
