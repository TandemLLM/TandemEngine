"""MiniCPM-o 5.5 Mid-Merge SigLIP Vision Tower, 448px Dynamic Slicer, Canvas 3D M-RoPE, and OmniMMContext.

Pure PyTorch (zero `trust_remote_code`) implementation matching `openbmb/MiniCPM-o-5_5` and
`TEngine/models/vit_midmerge_vision.tdm`:
  - 27-layer SigLIP ViT (`hidden_size=1152`, `num_heads=16`, `head_dim=72`, `eps=1e-6`, `gelu_pytorch_tanh`)
  - Nearest-neighbor 2D position embedding interpolation from the 70x70 table (`bucketize(..., right=True)`)
  - Mid-merge 2x2 windowed self-attention + mean residual + MLP (`vpm.vit_merger`) after layer `insert_layer_id=6`
  - Post-layernorm + second 2x2 spatial gather + `resampler.mlp.0` (`exact erf gelu`) -> `out_hidden_size=2048`
  - Dynamic 448px slicer (`size_divisor=56`, up to 9 slices) + Canvas 3D M-RoPE `(T, H, W)`
  - Unified `OmniMMContext` supporting both vision spans (Canvas 3D M-RoPE) and audio spans (1D RoPE)
    with per-media content-digest `key_ids` for exact prefix-cache isolation.
"""

from __future__ import annotations

import hashlib
import io
import math
import threading
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from engine.vision import EmbedCache, Span, _sdpa, key_id, mrope_axes
from engine.models.minicpm_o.config import MiniCPMOVisionConfig

VPM_PREFIXES = ("vpm.", "resampler.")


def _round_half_even(x: float) -> int:
    return int(round(x))


def ensure_divide(length: float, divisor: int) -> int:
    return max(divisor, int(round(length / divisor) * divisor))


def find_best_resize(orig_wh: tuple[int, int], scale_resolution: int,
                     size_divisor: int, allow_upscale: bool = False) -> tuple[int, int]:
    w, h = float(orig_wh[0]), float(orig_wh[1])
    if (w * h > scale_resolution * scale_resolution) or allow_upscale:
        r = w / max(h, 1.0)
        h = math.sqrt(scale_resolution * scale_resolution / max(r, 1e-12))
        w = h * r
    return ensure_divide(w, size_divisor), ensure_divide(h, size_divisor)


def get_sliced_grid(w: int, h: int, max_slice_nums: int = 9,
                    scale_resolution: int = 448) -> tuple[int, int] | None:
    """Return `(cols, rows)` slice grid or `None` when the image needs no slicing."""
    log_ratio = math.log(max(w, 1) / max(h, 1))
    ratio = (w * h) / float(scale_resolution * scale_resolution)
    multiple = min(math.ceil(ratio), max_slice_nums)
    if multiple <= 1:
        return None
    candidates = []
    for n in (multiple - 1, multiple, multiple + 1):
        if 1 < n <= max_slice_nums:
            candidates.append(n)
    if not candidates:
        return None
    grids = []
    for n in candidates:
        for r in range(1, n + 1):
            if n % r == 0:
                grids.append((n // r, r))  # (cols, rows)
    best = None
    best_err = float("inf")
    for cols, rows in grids:
        err = abs(log_ratio - math.log(cols / rows))
        if err < best_err - 1e-12:
            best_err = err
            best = (cols, rows)
    return best


def slice_image_pil(pil_img, max_slice_nums: int = 9, scale_resolution: int = 448,
                    size_divisor: int = 56, slice_mode: bool = True):
    """Return `(thumb_pil, slice_pils_row_major, grid_cols_rows_or_None)`."""
    from PIL import Image as PILImage
    w, h = pil_img.size
    thumb_wh = find_best_resize((w, h), scale_resolution, size_divisor, allow_upscale=True)
    thumb = pil_img.resize(thumb_wh, PILImage.Resampling.BICUBIC)
    if not slice_mode or max_slice_nums <= 1:
        return thumb, [], None
    grid = get_sliced_grid(w, h, max_slice_nums=max_slice_nums, scale_resolution=scale_resolution)
    if grid is None:
        return thumb, [], None
    cols, rows = grid
    # Resize source so each tile aligns cleanly to size_divisor.
    rw = ensure_divide(w, cols * size_divisor)
    rh = ensure_divide(h, rows * size_divisor)
    # Keep each slice bounded around scale_resolution area.
    tile_w, tile_h = find_best_resize((rw // cols, rh // rows), scale_resolution, size_divisor, allow_upscale=True)
    full = pil_img.resize((tile_w * cols, tile_h * rows), PILImage.Resampling.BICUBIC)
    slices = []
    for r in range(rows):
        for c in range(cols):
            slices.append(full.crop((c * tile_w, r * tile_h, (c + 1) * tile_w, (r + 1) * tile_h)))
    return thumb, slices, (cols, rows)


def _pil_to_patches(pil_img, patch_size: int, mean: tuple[float, ...],
                    std: tuple[float, ...]) -> tuple[torch.Tensor, tuple[int, int]]:
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    m = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    s = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - m) / s
    H, W, C = arr.shape
    gh, gw = H // patch_size, W // patch_size
    arr = arr[:gh * patch_size, :gw * patch_size, :]
    # [gh, ps, gw, ps, 3] -> [gh, gw, 3, ps, ps] -> [gh*gw, 3*ps*ps]
    patches = arr.reshape(gh, patch_size, gw, patch_size, 3).transpose(0, 2, 4, 1, 3)
    return torch.from_numpy(np.ascontiguousarray(patches.reshape(gh * gw, 3 * patch_size * patch_size))), (gh, gw)


@dataclass
class MiniCPMOImage:
    """One preprocessed image (thumbnail + optional 448px slices) for `MiniCPMOVisionTower`."""
    patches: list[torch.Tensor]          # per-unit [gh*gw, 3*ps*ps] float32 on host
    tgt_sizes: list[tuple[int, int]]     # per-unit (gh, gw) in ViT patches
    slice_grid: tuple[int, int] | None   # (cols, rows) or None
    digest: bytes
    source: str = ""
    downsample: int = 16

    @property
    def grid(self) -> tuple[int, int, int]:
        th, tw = self.tgt_sizes[0]
        return (len(self.tgt_sizes), th, tw)

    @property
    def pixel_values(self) -> torch.Tensor:
        return self.patches[0] if len(self.patches) == 1 else torch.cat(self.patches, dim=0)

    def unit_tokens(self, idx: int) -> int:
        gh, gw = self.tgt_sizes[idx]
        return (gh * gw) // self.downsample

    def tokens(self, merge: int = 4) -> int:
        return sum(self.unit_tokens(i) for i in range(len(self.tgt_sizes)))


class MiniCPMOPreprocessor:
    """Host-side image decoder & 448px slicer conforming to `server/images.py`'s preprocessor hook."""

    def __init__(self, vcfg: MiniCPMOVisionConfig, max_pixels: int = 0):
        self.vcfg = vcfg
        self.max_pixels = max_pixels
        self.merge = 4 if vcfg.downsample_mode == "16x" else 2
        self.backend = "pil"
        self.proc = self

    def __call__(self, pil_img, source: str = "") -> MiniCPMOImage:
        c = self.vcfg
        use_16x = (c.downsample_mode == "16x")
        div = c.patch_size * (4 if use_16x else 2)  # 56 for 16x, 28 for 4x
        thumb, slices, sgrid = slice_image_pil(
            pil_img, max_slice_nums=c.max_slice_nums,
            scale_resolution=c.scale_resolution, size_divisor=div, slice_mode=c.slice_mode,
        )
        units = [thumb] + slices
        patches, tgts = [], []
        h = hashlib.blake2b(digest_size=16)
        h.update(repr((sgrid, c.downsample_mode)).encode())
        for u in units:
            p, (gh, gw) = _pil_to_patches(u, c.patch_size, c.norm_mean, c.norm_std)
            patches.append(p)
            tgts.append((gh, gw))
            h.update(f"{gh}x{gw}:".encode())
            h.update(p.numpy().tobytes())
        return MiniCPMOImage(
            patches=patches, tgt_sizes=tgts, slice_grid=sgrid,
            digest=h.digest(), source=source, downsample=16 if use_16x else 4,
        )

    def prepare_stream_frame(self, jpeg_bytes: bytes, mode: int = 1) -> tuple[MiniCPMOImage, int, int]:
        """Resize a realtime video JPEG frame without slicing (`mode=1` listening 336px, `mode=2` speaking 224px)."""
        from PIL import Image as PILImage
        pil_img = PILImage.open(io.BytesIO(jpeg_bytes)).convert("RGB")
        c = self.vcfg
        use_16x = (c.downsample_mode == "16x")
        div = c.patch_size * (4 if use_16x else 2)
        target = 224 if mode == 2 else 336
        limit = min(c.scale_resolution, target)
        edge = max(1, limit // div)
        scale = edge * div
        tw, th = find_best_resize(pil_img.size, scale, div, allow_upscale=True)
        cols, rows = max(1, tw // div), max(1, th // div)
        short = min(cols, rows)
        max_side = min((edge * edge) // short, 64)
        tw = min(cols, max_side) * div
        th = min(rows, max_side) * div
        pil_r = pil_img.resize((tw, th), PILImage.Resampling.BICUBIC)
        p, (gh, gw) = _pil_to_patches(pil_r, c.patch_size, c.norm_mean, c.norm_std)
        h = hashlib.blake2b(digest_size=16)
        h.update(f"stream:{mode}:{gh}x{gw}:".encode())
        h.update(p.numpy().tobytes())
        img = MiniCPMOImage(
            patches=[p], tgt_sizes=[(gh, gw)], slice_grid=None,
            digest=h.digest(), source="stream", downsample=16 if use_16x else 4,
        )
        return img, gh, gw


# ---------------------------------------------------------------------------- Canvas 3D M-RoPE
def _compute_llm_grid(n_tokens: int, vh: int, vw: int) -> tuple[int, int]:
    if n_tokens <= 0 or vh <= 0 or vw <= 0:
        return (0, 0)
    vit_tot = vh * vw
    if vit_tot == n_tokens:
        return (vh, vw)
    if vit_tot < n_tokens:
        return (0, 0)
    factor = _round_half_even(math.sqrt(vit_tot / float(n_tokens)))
    if factor > 0 and vh % factor == 0 and vw % factor == 0:
        hh, ww = vh // factor, vw // factor
        if hh * ww == n_tokens:
            return (hh, ww)
    ratio = float(vh) / float(vw)
    ww2 = max(1, _round_half_even(math.sqrt(float(n_tokens) / max(ratio, 1e-12))))
    hh2 = n_tokens // ww2
    if hh2 * ww2 == n_tokens and hh2 > 0:
        return (hh2, ww2)
    return (0, 0)


def _assign_canvas_frame(pos3: np.ndarray, bounds: list[tuple[int, int, int, int]],
                         g_start_b: int, g_n_slices: int,
                         im_start_pos: int, frame_end: int, base: int) -> int:
    halo_lo = max(0, base - 1)
    t_bs, t_be, t_vh, t_vw = bounds[g_start_b]
    n_thumb = t_be - t_bs
    llm_th, llm_tw = _compute_llm_grid(n_thumb, t_vh, t_vw)
    f_cols = f_rows = llm_sh = llm_sw = 0
    canvas_h = max(1, llm_th)
    canvas_w = max(1, llm_tw)

    if g_n_slices > 0:
        f_cols = g_n_slices
        for kk in range(g_n_slices - 1):
            b0 = bounds[g_start_b + 1 + kk]
            b1 = bounds[g_start_b + 2 + kk]
            if (b1[0] - b0[1]) > 2:
                f_cols = kk + 1
                break
        f_rows = g_n_slices // f_cols if f_cols > 0 else 1
        if f_rows * f_cols != g_n_slices:
            f_rows, f_cols = 1, g_n_slices
        s0 = bounds[g_start_b + 1]
        llm_sh, llm_sw = _compute_llm_grid(s0[1] - s0[0], s0[2], s0[3])
        canvas_h = max(1, f_rows * llm_sh)
        canvas_w = max(1, f_cols * llm_sw)

    pos3[:, im_start_pos:frame_end] = base
    pos3[0, im_start_pos] = base
    pos3[1, im_start_pos] = halo_lo
    pos3[2, im_start_pos] = halo_lo
    if t_be < frame_end:
        pos3[0, t_be] = base
        pos3[1, t_be] = base + canvas_h
        pos3[2, t_be] = base + canvas_w

    if llm_th > 0 and llm_tw > 0 and llm_th * llm_tw == n_thumb:
        if g_n_slices > 0:
            hc = [_round_half_even(i * (canvas_h - 1) / (llm_th - 1)) if llm_th > 1 else 0 for i in range(llm_th)]
            wc = [_round_half_even(j * (canvas_w - 1) / (llm_tw - 1)) if llm_tw > 1 else 0 for j in range(llm_tw)]
        else:
            hc = list(range(llm_th))
            wc = list(range(llm_tw))
        for i in range(llm_th):
            for j in range(llm_tw):
                idx = t_bs + i * llm_tw + j
                pos3[0, idx] = base
                pos3[1, idx] = base + hc[i]
                pos3[2, idx] = base + wc[j]
    else:
        for k in range(n_thumb):
            pos3[:, t_bs + k] = base + k

    for k in range(g_n_slices):
        s_bs, s_be, s_vh, s_vw = bounds[g_start_b + 1 + k]
        n_s = s_be - s_bs
        sh_k, sw_k = _compute_llm_grid(n_s, s_vh, s_vw)
        gr, gc = divmod(k, f_cols)
        h_off, w_off = gr * llm_sh, gc * llm_sw
        if s_bs > 0 and (s_bs - 1) >= im_start_pos:
            pos3[0, s_bs - 1] = base
            pos3[1, s_bs - 1] = base + h_off
            pos3[2, s_bs - 1] = base + w_off
        end_h = (h_off + sh_k - 1) if (sh_k > 0 and sw_k > 0) else h_off
        end_w = (w_off + sw_k - 1) if (sh_k > 0 and sw_k > 0) else w_off
        if s_be < frame_end:
            pos3[0, s_be] = base
            pos3[1, s_be] = base + end_h
            pos3[2, s_be] = base + end_w
        if sh_k > 0 and sw_k > 0 and sh_k * sw_k == n_s:
            for i in range(sh_k):
                for j in range(sw_k):
                    idx = s_bs + i * sw_k + j
                    pos3[0, idx] = base
                    pos3[1, idx] = base + h_off + i
                    pos3[2, idx] = base + w_off + j
        else:
            for idx_f in range(n_s):
                pos3[:, s_bs + idx_f] = base + idx_f

    if g_n_slices > 1:
        for k in range(g_n_slices - 1):
            b0 = bounds[g_start_b + 1 + k]
            b1 = bounds[g_start_b + 2 + k]
            gap_s, gap_e = b0[1], b1[0]
            if (gap_e - gap_s) > 2:
                row_ended = k // f_cols
                boundary_h = (row_ended + 1) * llm_sh - 1
                right_edge_w = f_cols * llm_sw
                for nl_p in range(gap_s + 1, gap_e - 1):
                    pos3[0, nl_p] = base
                    pos3[1, nl_p] = base + boundary_h
                    pos3[2, nl_p] = base + right_edge_w

    return base + max(canvas_h, canvas_w) + 1


def build_canvas_mrope_3d(ids: list[int], bounds: list[tuple[int, int, int, int]],
                          spec: tuple[int, int, int, int, int],
                          start_pos: int = 0) -> tuple[torch.Tensor, int]:
    """Compute Canvas 3D M-RoPE `([3, L] long, delta)` matching `vmm_build_canvas_mrope_3d`."""
    total_len = len(ids)
    if total_len == 0:
        return torch.zeros(3, 0, dtype=torch.long), 0
    pos3 = np.zeros((3, total_len), dtype=np.int64)
    if not bounds:
        p = np.arange(start_pos, start_pos + total_len, dtype=np.int64)
        pos3[0] = pos3[1] = pos3[2] = p
        delta = (start_pos + total_len) - total_len
        return torch.from_numpy(pos3), int(delta)

    im_start_id, im_end_id, slice_start_id, slice_end_id, nl_id = spec
    structural = {x for x in (im_start_id, im_end_id, slice_start_id, slice_end_id) if x >= 0}

    # Partition bounds into raw image groups (thumbnail + following <slice> units).
    raw_groups: list[list[int]] = []  # [start_b, n_slices, group_start, group_end]
    for bi, (bs, be, _, _) in enumerate(bounds):
        is_slice = (slice_start_id >= 0 and bs > 0 and ids[bs - 1] == slice_start_id and len(raw_groups) > 0)
        if is_slice:
            raw_groups[-1][1] += 1
        else:
            im_s = bs - 1 if (im_start_id >= 0 and bs > 0 and ids[bs - 1] == im_start_id) else bs
            raw_groups.append([bi, 0, im_s, be])
    for rg in raw_groups:
        last_b = bounds[rg[0] + rg[1]]
        end = last_b[1]
        while end < total_len and ids[end] in structural:
            end += 1
            if ids[end - 1] in (im_end_id, slice_end_id) and (end >= total_len or ids[end] not in structural):
                break
        rg[3] = end

    # Group tightly-adjacent raw groups separated only by structural/newline tokens (video frames).
    vid_groups: list[list[list[int]]] = []
    for rg in raw_groups:
        if vid_groups:
            prev_end = vid_groups[-1][-1][3]
            gap_toks = ids[prev_end:rg[2]]
            if all(t in structural or (nl_id >= 0 and t == nl_id) for t in gap_toks):
                vid_groups[-1].append(rg)
                continue
        vid_groups.append([rg])

    cur_tok = 0
    cur_pos = start_pos
    for vg in vid_groups:
        first_start = vg[0][2]
        if first_start > cur_tok:
            L = first_start - cur_tok
            p = np.arange(cur_pos, cur_pos + L, dtype=np.int64)
            pos3[:, cur_tok:first_start] = p[None, :]
            cur_pos += L
            cur_tok = first_start
        for fi, rg in enumerate(vg):
            if fi > 0:
                gap_s = vg[fi - 1][3]
                gap_e = rg[2]
                if gap_e > gap_s:
                    L = gap_e - gap_s
                    p = np.arange(cur_pos, cur_pos + L, dtype=np.int64)
                    pos3[:, gap_s:gap_e] = p[None, :]
                    cur_pos += L
                # +1 inter-frame halo buffer so halo_lo never collides with previous frame
                cur_pos += 1
            cur_pos = _assign_canvas_frame(pos3, bounds, rg[0], rg[1], rg[2], rg[3], cur_pos)
            cur_tok = rg[3]
    if cur_tok < total_len:
        L = total_len - cur_tok
        p = np.arange(cur_pos, cur_pos + L, dtype=np.int64)
        pos3[:, cur_tok:total_len] = p[None, :]
        cur_pos += L

    next_1d = int(pos3.max()) + 1 if total_len else start_pos
    delta = next_1d - total_len
    return torch.from_numpy(pos3), int(delta)


# ---------------------------------------------------------------------------- Vision Tower
class MiniCPMOVisionTower:
    """Mid-merge SigLIP ViT + 16x spatial MLP projector (`vpm.*` + `resampler.*`)."""

    side_images = True

    def __init__(self, cfg: MiniCPMOVisionConfig, tensors: dict[str, torch.Tensor],
                 device: str = "cuda", dtype: torch.dtype = torch.bfloat16,
                 audio_encoder=None, tok=None):
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.audio_encoder = audio_encoder
        self.tok = tok
        self._lock = threading.Lock()
        self.t = {k: v.to(device=device, dtype=dtype).contiguous() for k, v in tensors.items()}
        # Pre-reshape patch_embedding [H, 3, ps, ps] -> [H, 3*ps*ps] for direct linear GEMM.
        pw = self.t["vpm.embeddings.patch_embedding.weight"]
        self._patch_w = pw.reshape(cfg.hidden_size, -1).contiguous()
        self._patch_b = self.t["vpm.embeddings.patch_embedding.bias"]
        self._pos_table = self.t["vpm.embeddings.position_embedding.weight"]
        self._pos_cache: dict[tuple[int, int], torch.Tensor] = {}
        self.processor = MiniCPMOPreprocessor(cfg)
        self.stats = {"images": 0, "patches": 0, "ms": 0.0}

    @classmethod
    def from_index(cls, idx, device: str = "cuda", dtype: torch.dtype = torch.bfloat16,
                   audio_encoder=None, tok=None) -> "MiniCPMOVisionTower | None":
        if not idx.vision:
            return None
        from safetensors import safe_open
        by_file: dict[str, list[str]] = {}
        for k, info in idx.vision.items():
            by_file.setdefault(info.file, []).append(k)
        tensors: dict[str, torch.Tensor] = {}
        for fp, keys in sorted(by_file.items()):
            with safe_open(fp, framework="pt", device="cpu") as f:
                for k in keys:
                    tensors[k] = f.get_tensor(k)
        return cls(idx.cfg.vision_cfg, tensors, device=device, dtype=dtype,
                   audio_encoder=audio_encoder, tok=tok)

    @property
    def nbytes(self) -> int:
        return sum(v.numel() * v.element_size() for v in self.t.values())

    def preprocessor(self, max_pixels: int = 0) -> MiniCPMOPreprocessor:
        return MiniCPMOPreprocessor(self.cfg, max_pixels=max_pixels)

    def activation_bytes(self, n_patches: int) -> int:
        c = self.cfg
        per = 2 * (8 * c.hidden_size + 2 * c.intermediate_size) + 4 * c.patch_size * c.patch_size * 3
        return int(n_patches) * per

    def _nearest_pos(self, gh: int, gw: int) -> torch.Tensor:
        key = (gh, gw)
        cached = self._pos_cache.get(key)
        if cached is not None:
            return cached
        edge = self.cfg.pos_edge
        # Matches PyTorch bucketize(..., right=True) / vmm_nearest_pos_one_f32
        bd = torch.arange(1, edge, dtype=torch.float32, device=self.device) / float(edge)
        f_h = torch.arange(gh, dtype=torch.float32, device=self.device) / float(gh)
        f_w = torch.arange(gw, dtype=torch.float32, device=self.device) / float(gw)
        ih = torch.bucketize(f_h, bd, right=True)
        iw = torch.bucketize(f_w, bd, right=True)
        idx = (ih[:, None] * edge + iw[None, :]).reshape(-1)
        emb = self._pos_table.index_select(0, idx).contiguous()
        self._pos_cache[key] = emb
        return emb

    @staticmethod
    def _gather_2x2(x: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
        c = x.shape[-1]
        return x.view(gh // 2, 2, gw // 2, 2, c).permute(0, 2, 1, 3, 4).reshape((gh // 2) * (gw // 2), 4, c)

    def _encoder_layer(self, x: torch.Tensor, li: int, seqlens: list[int]) -> torch.Tensor:
        c = self.cfg
        p = f"vpm.encoder.layers.{li}"
        eps = c.layer_norm_eps
        h = F.layer_norm(x, (c.hidden_size,), self.t[f"{p}.layer_norm1.weight"], self.t[f"{p}.layer_norm1.bias"], eps)
        q = F.linear(h, self.t[f"{p}.self_attn.q_proj.weight"], self.t[f"{p}.self_attn.q_proj.bias"])
        k = F.linear(h, self.t[f"{p}.self_attn.k_proj.weight"], self.t[f"{p}.self_attn.k_proj.bias"])
        v = F.linear(h, self.t[f"{p}.self_attn.v_proj.weight"], self.t[f"{p}.self_attn.v_proj.bias"])
        scale = c.head_dim ** -0.5
        outs = []
        off = 0
        for sl in seqlens:
            qs = q[off:off + sl].view(1, sl, c.num_attention_heads, c.head_dim).transpose(1, 2)
            ks = k[off:off + sl].view(1, sl, c.num_attention_heads, c.head_dim).transpose(1, 2)
            vs = v[off:off + sl].view(1, sl, c.num_attention_heads, c.head_dim).transpose(1, 2)
            o = _sdpa(qs, ks, vs, scale).transpose(1, 2).reshape(sl, c.hidden_size)
            outs.append(o)
            off += sl
        attn_out = F.linear(torch.cat(outs, dim=0), self.t[f"{p}.self_attn.out_proj.weight"],
                            self.t[f"{p}.self_attn.out_proj.bias"])
        x = x + attn_out
        h2 = F.layer_norm(x, (c.hidden_size,), self.t[f"{p}.layer_norm2.weight"], self.t[f"{p}.layer_norm2.bias"], eps)
        ff = F.linear(h2, self.t[f"{p}.mlp.fc1.weight"], self.t[f"{p}.mlp.fc1.bias"])
        ff = F.gelu(ff, approximate="tanh")
        ff = F.linear(ff, self.t[f"{p}.mlp.fc2.weight"], self.t[f"{p}.mlp.fc2.bias"])
        return x + ff

    def _vit_merger(self, x: torch.Tensor, grids: list[tuple[int, int]]) -> tuple[torch.Tensor, list[tuple[int, int]]]:
        c = self.cfg
        eps = c.layer_norm_eps
        y = F.layer_norm(x, (c.hidden_size,), self.t["vpm.vit_merger.layer_norm1.weight"],
                         self.t["vpm.vit_merger.layer_norm1.bias"], eps)
        y_wins, x_wins, next_grids = [], [], []
        off = 0
        for gh, gw in grids:
            n = gh * gw
            y_wins.append(self._gather_2x2(y[off:off + n], gh, gw))
            x_wins.append(self._gather_2x2(x[off:off + n], gh, gw))
            next_grids.append((gh // 2, gw // 2))
            off += n
        yw = torch.cat(y_wins, dim=0)  # [N_win, 4, H]
        xw = torch.cat(x_wins, dim=0)
        nw = yw.shape[0]
        q = F.linear(yw, self.t["vpm.vit_merger.self_attn.q_proj.weight"],
                     self.t["vpm.vit_merger.self_attn.q_proj.bias"]).view(nw, 4, c.num_attention_heads, c.head_dim).transpose(1, 2)
        k = F.linear(yw, self.t["vpm.vit_merger.self_attn.k_proj.weight"],
                     self.t["vpm.vit_merger.self_attn.k_proj.bias"]).view(nw, 4, c.num_attention_heads, c.head_dim).transpose(1, 2)
        v = F.linear(yw, self.t["vpm.vit_merger.self_attn.v_proj.weight"],
                     self.t["vpm.vit_merger.self_attn.v_proj.bias"]).view(nw, 4, c.num_attention_heads, c.head_dim).transpose(1, 2)
        o = _sdpa(q, k, v, c.head_dim ** -0.5).transpose(1, 2).reshape(nw, 4, c.hidden_size)
        o = F.linear(o, self.t["vpm.vit_merger.self_attn.out_proj.weight"],
                     self.t["vpm.vit_merger.self_attn.out_proj.bias"])
        xw = xw + o
        res = xw.mean(dim=1)  # [N_win, H]
        flat = xw.reshape(nw, 4 * c.hidden_size)
        flat = F.layer_norm(flat, (4 * c.hidden_size,), self.t["vpm.vit_merger.pre_norm.weight"],
                            self.t["vpm.vit_merger.pre_norm.bias"], eps)
        flat = F.linear(flat, self.t["vpm.vit_merger.linear_1.weight"], self.t["vpm.vit_merger.linear_1.bias"])
        flat = F.gelu(flat, approximate="tanh")
        flat = F.linear(flat, self.t["vpm.vit_merger.linear_2.weight"], self.t["vpm.vit_merger.linear_2.bias"])
        return res + flat, next_grids

    @torch.no_grad()
    def encode_image(self, img: MiniCPMOImage) -> torch.Tensor:
        t0 = time.perf_counter()
        c = self.cfg
        eps = c.layer_norm_eps
        use_16x = (c.downsample_mode == "16x") and ("vpm.vit_merger.linear_1.weight" in self.t)
        with self._lock:
            patches = torch.cat(img.patches, dim=0).to(device=self.device, dtype=self.dtype)
            x = F.linear(patches, self._patch_w, self._patch_b)
            pos = torch.cat([self._nearest_pos(gh, gw) for gh, gw in img.tgt_sizes], dim=0)
            x = x + pos
            grids = list(img.tgt_sizes)
            for li in range(c.num_hidden_layers):
                seqlens = [gh * gw for gh, gw in grids]
                x = self._encoder_layer(x, li, seqlens)
                if use_16x and li == c.insert_layer_id:
                    x, grids = self._vit_merger(x, grids)
            x = F.layer_norm(x, (c.hidden_size,), self.t["vpm.post_layernorm.weight"],
                             self.t["vpm.post_layernorm.bias"], eps)
            merged = []
            off = 0
            for gh, gw in grids:
                n = gh * gw
                merged.append(self._gather_2x2(x[off:off + n], gh, gw).reshape((gh // 2) * (gw // 2), 4 * c.hidden_size))
                off += n
            m = torch.cat(merged, dim=0)
            m = F.layer_norm(m, (4 * c.hidden_size,), self.t["resampler.mlp.0.pre_norm.weight"],
                             self.t["resampler.mlp.0.pre_norm.bias"], eps)
            m = F.linear(m, self.t["resampler.mlp.0.linear_1.weight"], self.t["resampler.mlp.0.linear_1.bias"])
            m = F.gelu(m)  # exact erf GELU in resampler
            out = F.linear(m, self.t["resampler.mlp.0.linear_2.weight"], self.t["resampler.mlp.0.linear_2.bias"])
            self.stats["images"] += 1
            self.stats["patches"] += int(patches.shape[0])
            self.stats["ms"] += (time.perf_counter() - t0) * 1e3
            return out

    def encode(self, pixel_values: torch.Tensor, grid: tuple[int, int, int]) -> torch.Tensor:
        """Fallback single-unit interface for compatibility with generic `EmbedCache` warm-up."""
        _, gh, gw = (int(g) for g in grid)
        img = MiniCPMOImage(patches=[pixel_values], tgt_sizes=[(gh, gw)], slice_grid=None,
                            digest=b"\x00" * 16, downsample=16 if self.cfg.downsample_mode == "16x" else 4)
        return self.encode_image(img)

    @torch.no_grad()
    def warm(self) -> None:
        m = 4 if self.cfg.downsample_mode == "16x" else 2
        self.encode(torch.zeros(m * m, 3 * self.cfg.patch_size * self.cfg.patch_size), (1, m, m))

    def _tok_id(self, s: str, default: int = -1) -> int:
        if self.tok is None:
            return default
        tid = self.tok.convert_tokens_to_ids(s)
        return int(tid) if isinstance(tid, int) and tid >= 0 else default

    def _find_subseq(self, ids: list[int], pat: list[int], start: int) -> int:
        lp = len(pat)
        if lp == 0:
            return -1
        for i in range(start, len(ids) - lp + 1):
            if ids[i:i + lp] == pat:
                return i
        return -1

    def context(self, ids: list[int], images: list[MiniCPMOImage], *,
                audios: list | None = None, cache: EmbedCache | None = None,
                on_encode=None) -> tuple[list[int], "OmniMMContext"]:
        """Expand `(<image>./</image>)` and `<audio>./</audio>` template placeholders into exact
        MiniCPM-o visual/slice/audio token spans and build Canvas 3D M-RoPE `OmniMMContext`."""
        audios = list(audios or ())
        im_s = self._tok_id("<image>", 248078)
        im_e = self._tok_id("</image>", 248079)
        sl_s = self._tok_id("<slice>", 248080)
        sl_e = self._tok_id("</slice>", 248081)
        im_pad = self._tok_id("<|image_pad|>", self.cfg.image_token_id)
        aud_s = self._tok_id("<|audio_start|>", 248070)
        aud_e = self._tok_id("<|audio_end|>", 248071)
        aud_pad = self._tok_id("<|audio_pad|>", 248076)
        nl_ids = self.tok.encode("\n", add_special_tokens=False) if self.tok is not None else [198]
        nl_id = int(nl_ids[0]) if nl_ids else -1

        img_pat = self.tok.encode("(<image>./</image>)", add_special_tokens=False) if self.tok is not None else [im_pad]
        aud_pat = self.tok.encode("<audio>./</audio>", add_special_tokens=False) if self.tok is not None else [aud_pad]

        # Locate all image and audio template occurrences in prompt order.
        markers: list[tuple[int, int, str]] = []  # (pos, pat_len, kind)
        pos = 0
        while pos < len(ids):
            i_img = self._find_subseq(ids, img_pat, pos) if images else -1
            i_aud = self._find_subseq(ids, aud_pat, pos) if audios else -1
            if i_img < 0 and i_aud < 0:
                break
            if i_img >= 0 and (i_aud < 0 or i_img <= i_aud):
                markers.append((i_img, len(img_pat), "img"))
                pos = i_img + len(img_pat)
            else:
                markers.append((i_aud, len(aud_pat), "aud"))
                pos = i_aud + len(aud_pat)

        n_img_m = sum(1 for _, _, k in markers if k == "img")
        n_aud_m = sum(1 for _, _, k in markers if k == "aud")
        if n_img_m != len(images):
            raise ValueError(f"prompt has {n_img_m} image placeholder(s) for {len(images)} image(s)")
        if n_aud_m != len(audios):
            raise ValueError(f"prompt has {n_aud_m} audio placeholder(s) for {len(audios)} audio clip(s)")

        out: list[int] = []
        spans: list[Span] = []
        items: list[tuple[str, object]] = []
        bounds: list[tuple[int, int, int, int]] = []
        prev = 0
        img_i = 0
        aud_i = 0

        for m_pos, m_len, kind in markers:
            out.extend(ids[prev:m_pos])
            if kind == "img":
                img = images[img_i]
                img_i += 1
                item_idx = len(items)
                items.append(("img", img))
                # Thumbnail
                n_thumb = img.unit_tokens(0)
                out.append(im_s)
                t_start = len(out)
                out.extend([im_pad] * n_thumb)
                out.append(im_e)
                spans.append(Span(t_start, n_thumb, item_idx, offset=0))
                bounds.append((t_start, t_start + n_thumb, img.tgt_sizes[0][0], img.tgt_sizes[0][1]))
                # Optional slices in row-major order with newline between slice rows
                if img.slice_grid is not None and len(img.tgt_sizes) > 1:
                    cols, rows = img.slice_grid
                    emb_off = n_thumb
                    if nl_id >= 0:
                        out.append(nl_id)
                    for r in range(rows):
                        for c in range(cols):
                            ui = 1 + r * cols + c
                            n_sl = img.unit_tokens(ui)
                            out.append(sl_s)
                            s_start = len(out)
                            out.extend([im_pad] * n_sl)
                            out.append(sl_e)
                            spans.append(Span(s_start, n_sl, item_idx, offset=emb_off))
                            bounds.append((s_start, s_start + n_sl, img.tgt_sizes[ui][0], img.tgt_sizes[ui][1]))
                            emb_off += n_sl
                        if r + 1 < rows and nl_id >= 0:
                            out.append(nl_id)
            else:
                clip = audios[aud_i]
                aud_i += 1
                item_idx = len(items)
                items.append(("aud", clip))
                n_aud = clip.tokens
                out.append(aud_s)
                a_start = len(out)
                out.extend([aud_pad] * n_aud)
                out.append(aud_e)
                spans.append(Span(a_start, n_aud, item_idx, offset=0))
            prev = m_pos + m_len
        out.extend(ids[prev:])

        spec5 = (im_s, im_e, sl_s, sl_e, nl_id)
        pos3, delta = build_canvas_mrope_3d(out, bounds, spec5, start_pos=0)
        mm = OmniMMContext(
            out, spans, items, pos3, delta,
            vision_tower=self, audio_encoder=self.audio_encoder,
            cache=cache, on_encode=on_encode,
        )
        return out, mm


class OmniMMContext:
    """Unified multimodal context for MiniCPM-o 5.5 holding both image and audio spans."""

    def __init__(self, ids: list[int], spans: list[Span], items: list[tuple[str, object]],
                 pos3: torch.Tensor, delta: int, *, vision_tower=None, audio_encoder=None,
                 cache: EmbedCache | None = None, on_encode=None, pre_embeds: dict[int, torch.Tensor] | None = None):
        self.n = int(pos3.shape[1]) if pos3 is not None and pos3.ndim == 2 else len(ids)
        self.spans = spans
        self.items = items
        self.images = [obj for _, obj in items]
        self.pos3 = pos3
        self.delta = int(delta)
        self.vision_tower = vision_tower
        self.audio_encoder = audio_encoder
        self.cache = cache
        self.on_encode = on_encode
        self._emb: dict[int, torch.Tensor] = dict(pre_embeds or {})
        self.encoded = 0
        self.key_ids = list(ids)
        for s in spans:
            _, obj = items[s.image]
            if obj is not None and hasattr(obj, "digest"):
                kid = key_id(obj.digest)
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
        kind, obj = self.items[j]
        x = self.cache.get(obj.digest) if self.cache is not None else None
        if x is None:
            if self.on_encode is not None:
                self.on_encode(j + 1, len(self.items))
            try:
                if kind == "img":
                    x = self.vision_tower.encode_image(obj)
                else:
                    x = self.audio_encoder.encode_clip(obj)
            finally:
                if self.on_encode is not None:
                    self.on_encode(None, None)
            self.encoded += 1
            if self.cache is not None:
                self.cache.put(obj.digest, x)
        self._emb[j] = x
        return x


def load_tower(idx, path: str, *, tok=None, audio_encoder=None,
               device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> MiniCPMOVisionTower | None:
    """Load `MiniCPMOVisionTower` from `MiniCPMOPackIndex` for `ctx.vision(...)`."""
    return MiniCPMOVisionTower.from_index(
        idx, device=device, dtype=dtype, audio_encoder=audio_encoder, tok=tok,
    )
