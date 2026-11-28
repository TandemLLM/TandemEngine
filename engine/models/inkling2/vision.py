"""Inkling 2 23-layer Vision Transformer (`inkling2_vision`): fp32 + allow_tf32=False inside encode()."""

from __future__ import annotations

import math
import threading

import torch
import torch.nn as nn
import torch.nn.functional as F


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
        with _Fp32VisionGuard(), torch.no_grad():
            x = patches_bthwc.float()
            rgb = x * self._clip_std.to(x.device) + self._clip_mean.to(x.device)
            x = (2.0 * rgb - 1.0).mean(dim=1).permute(0, 3, 1, 2).contiguous()

            m, p = self.merge_size, self.patch_size
            grid = grid_thw.cpu().tolist()
            if not grid:
                return x.new_empty((0, self.text_hidden_size))
            pixels, positions, heights, widths = [], [], [], []
            for image, (_, height, width) in zip(x.split([h * w for _, h, w in grid]), grid):
                native = image.reshape(height, width, 3, m, p, m, p)
                native = native.permute(0, 3, 1, 5, 4, 6, 2).reshape(-1, p * p * 3)
                pixels.extend((native.new_zeros((1, native.shape[1])), native))
                rows = torch.arange(height * width * m * m, device=x.device)
                coords = torch.stack((rows // (width * m), rows % (width * m)), -1)
                positions.extend((coords.new_zeros((1, 2)), coords))
                heights.append(rows.new_full((rows.numel() + 1,), height * m))
                widths.append(rows.new_full((rows.numel() + 1,), width * m))

            pixels_t = torch.cat(pixels)
            pos_t = torch.cat(positions)
            lengths = [h * w * m * m + 1 for _, h, w in grid]
            cu_seqlens = torch.tensor([0, *lengths], dtype=torch.int32, device=x.device).cumsum(0, dtype=torch.int32)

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
            return F.linear(p_in, self.proj_out.weight.float(),
                            None if self.proj_out.bias is None else self.proj_out.bias.float())

    def forward(self, patches_bthwc: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        return self.encode(patches_bthwc, grid_thw)


def serve_hooks(path: str, cfg, device: str):
    """Server `ctx.vision` hooks returning `(tower_of, config_of)`."""
    if getattr(cfg, "vision_config", None) is None:
        return None, lambda p: None

    def config_of(snap: str):
        return cfg.vision_config

    def tower_of(snap: str):
        enc = Inkling2VisionEncoder(cfg.vision_config, cfg.hidden_size)
        return enc.to(device)

    return tower_of, config_of
