"""Inkling 2 (`inkling2_loop` and `inkling2`) model description on TandemEngine ops/passes/serving."""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from engine.methods.formats.base import Format, Product, pick
from engine.methods.formats.bf16 import Plain
from engine.methods.formats.mxfp8 import MXFP8Linear, MXFP8MoEBank
from engine.methods.formats.nvfp4 import NVFP4MoEBank, Nvfp4, dequant_nvfp4_block16
from engine.methods.manifest import Manifest
from engine.methods.ops.base import Op, Props, ROWS, Section, StateDecl, Step, View, check_regime, composite
from engine.methods.ops.embed import Embed
from engine.methods.ops.image_rows import ImageRows
from engine.methods.ops.linear import Linear
from engine.methods.ops.mlp_combine import Combine
from engine.methods.ops.mlp_moe import Experts, MoE
from engine.methods.ops.pick import Pick
from engine.methods.ops.residual_attn_blocks import ResidualAttnBlocks
from engine.methods.ops.route_topk import RouteTopK
from engine.methods.ops.tap import EndTap, Tap, sink_of
from engine.methods.passes import stage
from engine.methods.passes.plan import Model, Site
from engine.methods.serving import build
from engine.models.adapter import Capabilities
from engine.models.inkling2 import knobs as _knobs  # noqa: F401
from engine.models.inkling2 import names as N
from engine.models.inkling2.config import Inkling2Config, VisitSpec
from engine.models.inkling2.tokenizer import load_tokenizer
from engine.settings import SETTINGS as _S

BLOCK_ROWS = 96
CHUNK_ROWS = 8448

_R = Props(True, "R", True)
_G = Props(False, "G", False)


def _norm_rms_fp32(x: torch.Tensor, weight: torch.Tensor | None, eps: float,
                   out_dtype: torch.dtype | None = None) -> torch.Tensor:
    dt = out_dtype or torch.float32
    if x.is_cuda:
        from tools.k_attn_res import rms_norm_row
        return rms_norm_row(x, weight, eps, out_dtype=dt)
    if x.shape[0] > 1 and x.dim() >= 2:
        return torch.cat([_norm_rms_fp32(x[i:i + 1], weight, eps, out_dtype=dt) for i in range(x.shape[0])], dim=0)
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight.float()
    return y if dt == torch.float32 else y.to(dt)


def host_rows(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False) -> torch.Tensor:
    """Row-wise linear projection on CPU so verify/decode rows are bitwise identical."""
    wf = w.float()
    if x.shape[0] == 0:
        y = torch.empty(0, w.shape[0], dtype=torch.float32, device=x.device)
    elif x.shape[0] == 1:
        y = F.linear(x.float(), wf)
    else:
        y = torch.cat([F.linear(x[i:i + 1].float(), wf) for i in range(x.shape[0])], dim=0)
    y = y if f32 else y.to(x.dtype)
    return y if out is None else out.copy_(y)


def dev_rows(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False) -> torch.Tensor:
    """Row-invariant CUDA linear for small row counts (`M <= BLOCK_ROWS`) so decode and verify match bit-for-bit."""
    xc = x.contiguous()
    if xc.dtype == torch.bfloat16 and w.dtype == torch.bfloat16:
        if (xc.shape[1] & 7) == 0:
            from tools.k_nvfp4_moe import bf16_linear_rows_cuda
            return bf16_linear_rows_cuda(xc, w, out=out, f32=f32)
        from tools.k_attn_res import linear_rows
        return linear_rows(xc, w, out=out, f32=f32)
    from tools import k_gemv_tile as KT
    y = KT.gemv(xc.to(torch.bfloat16), w)
    y = y if f32 else y.to(x.dtype)
    return y if out is None else out.copy_(y)


def _cpu_row_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    if x.is_cuda or x.shape[0] <= 1:
        return F.linear(x, w)
    return torch.cat([F.linear(x[i:i + 1], w) for i in range(x.shape[0])], dim=0)


def _l2_clip(x: torch.Tensor, thr: float) -> torch.Tensor:
    if x.is_cuda and x.dim() == 3:
        from tools.k_attn_res import qk_clip_log_row
        return qk_clip_log_row(x, thr)
    if not x.is_cuda and x.shape[0] > 1:
        return torch.cat([_l2_clip(x[i:i + 1], thr) for i in range(x.shape[0])], dim=0)
    dt = x.dtype
    xf = x.float()
    n = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (thr / (n + 1e-6)).clamp(max=1.0)).to(dt)


def _log_scale(x: torch.Tensor, pos: torch.Tensor, alpha: float, n_floor: int) -> torch.Tensor:
    if not x.is_cuda and x.shape[0] > 1:
        return torch.cat([_log_scale(x[i:i + 1], pos[i:i + 1], alpha, n_floor) for i in range(x.shape[0])], dim=0)
    dt = x.dtype
    scale = 1.0 + alpha * torch.log(((pos + 1).float() / float(n_floor)).clamp(min=1.0))
    return (x.float() * scale.view(-1, *([1] * (x.dim() - 1)))).to(dt)


def tree_window_src(parents: list[int], taps: int) -> list[list[int]]:
    """Matching `stage.chain_window`: oldest lag S first, `-1 - state_col` (`0` = oldest state row)."""
    S = int(taps) - 1
    out: list[list[int]] = []
    for i, _ in enumerate(parents):
        row = []
        cur = i
        neg_step = 0
        for _ in range(S):
            cur = parents[cur] if cur >= 0 else -1
            if cur >= 0:
                row.append(cur)
            else:
                row.append(-1 - (S - 1 - neg_step))
                neg_step += 1
        row.reverse()
        out.append(row)
    return out


class _ConvCols:
    def __init__(self, S: int):
        self.S = S
        self.__qualname__ = f"inkling2_conv_cols.{S}"

    def __call__(self, path):
        S = self.S
        return (list(range(S)) + [S + r for r in path])[-S:]


class _ConvSrc:
    def __init__(self, taps: int):
        self.taps = int(taps)
        self.__qualname__ = f"inkling2_conv_window_src.{taps}"

    def __call__(self, w):
        if w.chain:
            return stage.chain_window(w.M, self.taps - 1)
        return np.asarray(tree_window_src(w.parents, self.taps), dtype=np.int32)


def _sconv_static_step(x: torch.Tensor, state: torch.Tensor, w_conv: torch.Tensor,
                       csrc: torch.Tensor, scratch: torch.Tensor | None, taps: int,
                       write: bool = False, update_in_place: bool = False) -> torch.Tensor:
    """Static causal short conv (`k=taps`), exact match to HF ShortConvolution in fp32."""
    if x.is_cuda and taps == 4:
        from tools.k_sconv_dyn import sconv_static_cuda
        return sconv_static_cuda(x, state, w_conv, csrc, scratch, taps, write=write, update_in_place=update_in_place)
    S = taps - 1
    dt = x.dtype
    xf = x.float()
    if scratch is not None:
        scratch[:xf.shape[0]].copy_(xf)
    cat = torch.cat([state.float(), xf], dim=0)
    idx = torch.where(csrc >= 0, S + csrc, -1 - csrc).long()
    prev = cat.index_select(0, idx.reshape(-1)).view(xf.shape[0], S, xf.shape[1])
    cur = xf.unsqueeze(1)
    win = torch.cat([prev, cur], dim=1)  # [M, k, C], oldest -> newest
    wc = w_conv.float().reshape(xf.shape[1], taps).t()  # [k, C]
    if not x.is_cuda and xf.shape[0] > 1:
        y = torch.cat([(((win[r:r + 1] * wc.unsqueeze(0)).sum(dim=1) + xf[r:r + 1]) / math.sqrt(taps + 1)).to(dt)
                       for r in range(xf.shape[0])], dim=0)
    else:
        conv_out = (win * wc.unsqueeze(0)).sum(dim=1)
        y = ((conv_out + xf) / math.sqrt(taps + 1)).to(dt)
    if update_in_place:
        state.copy_(cat[-S:])
    elif write and xf.shape[0] == 1:
        state.copy_(cat[-S:])
    return y


def _sconv_dynamic_step(x: torch.Tensor, dyn_w: torch.Tensor, state: torch.Tensor,
                        static_w: torch.Tensor, num_heads: int, csrc: torch.Tensor,
                        scratch: torch.Tensor | None, taps: int,
                        write: bool = False, update_in_place: bool = False) -> torch.Tensor:
    """Dynamic causal short conv (`k=taps`), exact match to HF DynamicShortConvolution in fp32."""
    if x.is_cuda and taps == 4:
        from tools.k_sconv_dyn import sconv_dynamic_cuda
        return sconv_dynamic_cuda(x, dyn_w, state, static_w, num_heads, csrc, scratch, taps,
                                  write=write, update_in_place=update_in_place)
    S = taps - 1
    M, C = x.shape
    dt = x.dtype
    dw = dyn_w.float().view(M, num_heads, 1, taps)
    st_flat = static_w.float().t() if static_w.shape[0] == taps else static_w.float()
    weights = st_flat.view(num_heads, C // num_heads, taps) + dw
    xf = x.float()
    if scratch is not None:
        scratch[:M].copy_(xf)
    cat = torch.cat([state.float(), xf], dim=0)
    idx = torch.where(csrc >= 0, S + csrc, -1 - csrc).long()
    prev = cat.index_select(0, idx.reshape(-1)).view(M, S, C)
    win_chron = torch.cat([prev, xf.unsqueeze(1)], dim=1)  # [M, k, C] oldest..newest
    win_lag = win_chron.flip(1).permute(0, 2, 1).contiguous().view(M, num_heads, C // num_heads, taps)
    if not x.is_cuda and M > 1:
        y = torch.cat([(((win_lag[r:r + 1] * weights[r:r + 1]).sum(dim=-1).reshape(1, C) + xf[r:r + 1])
                        / math.sqrt(2 * taps + 1)).to(dt) for r in range(M)], dim=0)
    else:
        conv_out = (win_lag * weights).sum(dim=-1).reshape(M, C)
        y = ((conv_out + xf) / math.sqrt(2 * taps + 1)).to(dt)
    if update_in_place:
        state.copy_(cat[-S:])
    elif write and M == 1:
        state.copy_(cat[-S:])
    return y


class Inkling2EmbedOp(Op):
    name = "embed.normed"

    def __init__(self, embed_w: torch.Tensor, norm_w: torch.Tensor, eps: float, dtype: torch.dtype):
        self.embed_w = embed_w
        self.norm_w = norm_w
        self.eps = float(eps)
        self.dtype = dtype

    def weights(self) -> dict:
        return {"embed": self.embed_w, "norm": self.norm_w}

    def columns(self) -> tuple:
        return ("tok",)

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)

        def run(ctx, x=None):
            xs = [F.embedding(p.d["tok"], self.embed_w) for p in ctx.parts]
            raw = xs[0] if len(xs) == 1 else torch.cat(xs, dim=0)
            return _norm_rms_fp32(raw, self.norm_w, self.eps, out_dtype=self.dtype)

        return [Step(self.name, f"{self.name}/{regime}", run, _R, launches=("embedding", "rms_norm"),
                     scalars={"vocab": int(self.embed_w.shape[0])})]


class _FP8PCWeight:
    """Per-output-channel static FP8 E4M3 weight for decode/verify (`fp8_mma_linear_rows_cuda`) + BF16 chunk GEMM."""

    __slots__ = ("N", "K", "w_u8", "scale", "w_bf16", "use_mma", "dtype", "device")

    def __init__(self, w_u8: torch.Tensor, scale: torch.Tensor, w_bf16: torch.Tensor, use_mma: bool = True):
        self.N = int(w_u8.shape[0])
        self.K = int(w_u8.shape[1])
        self.w_u8 = w_u8
        self.scale = scale
        self.w_bf16 = w_bf16
        self.use_mma = bool(use_mma)
        self.dtype = torch.float8_e4m3fn
        self.device = w_u8.device

    @classmethod
    def from_bf16(cls, w: torch.Tensor, use_mma: bool = True) -> "_FP8PCWeight":
        wf = w.float()
        sc = (wf.abs().amax(dim=1).clamp(min=1e-12) / 448.0).contiguous()
        q = (wf / sc[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        return cls(q.view(torch.uint8), sc, w, use_mma=use_mma)

    def slice_rows(self, a: int, b: int) -> "_FP8PCWeight":
        return _FP8PCWeight(self.w_u8[a:b].contiguous(), self.scale[a:b].contiguous(), self.w_bf16[a:b], use_mma=self.use_mma)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.N, self.K)

    def numel(self) -> int:
        return int(self.w_u8.numel())

    def element_size(self) -> int:
        return 1


class FP8PCFormat(Format):
    """SM121a row-invariant per-channel FP8 linear for decode/verify (`M <= 64`) + cuBLAS BF16 for large prefill chunks."""

    name = "fp8_pc"

    def handles(self, w) -> bool:
        return isinstance(w, _FP8PCWeight)

    def bind(self, w: _FP8PCWeight, regime: str, device=None, rows: int | None = None) -> Product:
        check_regime(regime)
        chunk = (regime == "chunk")

        def prod(x: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False) -> torch.Tensor:
            from tools.k_sm121_mma import fp8_linear_mma_rows_cuda, fp8_mma_linear_rows_cuda
            M = int(x.shape[0])
            if M == 0:
                dt = torch.float32 if f32 else x.dtype
                return torch.empty((0, w.N), dtype=dt, device=x.device) if out is None else out
            if not chunk or M <= BLOCK_ROWS:
                if w.use_mma:
                    return fp8_mma_linear_rows_cuda(x.contiguous(), w.w_u8, w.scale, out=out, f32=f32)
                return fp8_linear_mma_rows_cuda(x.contiguous(), w.w_u8, w.scale, out=out, f32=f32)
            y = F.linear(x, w.w_bf16)
            if f32:
                y = y.float()
            return y if out is None else out.copy_(y)

        return Product(
            prod, _R if not chunk else Props(True, "R", False),
            launches=("linear",) if chunk else ("fp8_mma_linear_rows",),
            scalars={"N": w.N, "K": w.K},
        )


class _NVFP4PCWeight:
    """Per-output-channel + block-16 NVFP4 weight for SM121a MMA decode/verify (`M <= 64`) + fast prefill chunk GEMM."""

    __slots__ = ("N", "K", "w_q", "w_sf", "w_rs", "w_bf16", "dtype", "device", "_fi_nv4", "_fp8_pf", "_pre_amax")

    def __init__(self, w_q: torch.Tensor, w_sf: torch.Tensor, w_rs: torch.Tensor, w_bf16: torch.Tensor):
        self.N = int(w_q.shape[0])
        self.K = int(w_q.shape[1]) * 2
        self.w_q = w_q
        self.w_sf = w_sf
        self.w_rs = w_rs
        self.w_bf16 = w_bf16
        self.dtype = torch.uint8
        self.device = w_q.device
        self._fi_nv4 = None
        self._fp8_pf = None
        self._pre_amax = None

    def ensure_fi_nv4(self):
        if self._fi_nv4 is not None:
            return self._fi_nv4
        import flashinfer
        N, K = self.N, self.K
        Np = ((N + 127) // 128) * 128
        if Np != N:
            wp = torch.zeros((Np, K), dtype=torch.bfloat16, device=self.device)
            wp[:N].copy_(self.w_bf16)
        else:
            wp = self.w_bf16.contiguous().to(torch.bfloat16)
        amax = wp.abs().amax().float().clamp(min=1e-12)
        gs_b = (2688.0 / amax).reshape(1).contiguous()
        inv_gs_b = (1.0 / gs_b).contiguous()
        wb, wsf = flashinfer.fp4_quantize(wp, gs_b, sf_vec_size=16, is_sf_swizzled_layout=True)
        bkd = "cutlass" if (N <= 2560 and K >= 3072) else "b12x"
        self._fi_nv4 = (wb.t(), wsf.t(), inv_gs_b, Np, bkd)
        return self._fi_nv4

    def ensure_fp8_pf(self):
        if self._fp8_pf is not None:
            return self._fp8_pf
        N, K = self.N, self.K
        Np = ((N + 127) // 128) * 128
        if Np != N:
            wp = torch.zeros((Np, K), dtype=torch.bfloat16, device=self.device)
            wp[:N].copy_(self.w_bf16)
        else:
            wp = self.w_bf16.contiguous().to(torch.bfloat16)
        wf = wp.float()
        ws = (wf.abs().amax(dim=1).clamp(min=1e-12) / 448.0).view(1, Np).contiguous()
        w8t = (wf / ws.t()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous().t()
        self._fp8_pf = (w8t, ws, Np)
        return self._fp8_pf

    @classmethod
    def from_bf16(cls, w: torch.Tensor) -> "_NVFP4PCWeight":
        from tools.k_sm121_mma import quant_nvfp4_rows_cuda
        q, sf, rs = quant_nvfp4_rows_cuda(w.contiguous().to(torch.bfloat16))
        return cls(q, sf, rs, w)

    def slice_rows(self, a: int, b: int) -> "_NVFP4PCWeight":
        return _NVFP4PCWeight(self.w_q[a:b].contiguous(), self.w_sf[a:b].contiguous(), self.w_rs[a:b].contiguous(), self.w_bf16[a:b])

    @property
    def shape(self) -> tuple[int, int]:
        return (self.N, self.K)

    def numel(self) -> int:
        return int(self.w_q.numel())

    def element_size(self) -> int:
        return 1


class NVFP4PCFormat(Format):
    """SM121a row-invariant NVFP4xNVFP4 MMA linear for decode/verify (`M <= 64`) + NVFP4/FP8/BF16 prefill chunk GEMM."""

    name = "nvfp4_pc"

    def handles(self, w) -> bool:
        return isinstance(w, _NVFP4PCWeight)

    def bind(self, w: _NVFP4PCWeight, regime: str, device=None, rows: int | None = None) -> Product:
        check_regime(regime)
        chunk = (regime == "chunk")
        pf_mode = (_S.get("INKLING2_PREFILL_DENSE") or "fp8").strip().lower()

        def prod(x: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False) -> torch.Tensor:
            from tools.k_sm121_mma import nvfp4_linear_mma_rows_cuda
            M = int(x.shape[0])
            if M == 0:
                dt = torch.float32 if f32 else x.dtype
                return torch.empty((0, w.N), dtype=dt, device=x.device) if out is None else out
            if not chunk or M <= BLOCK_ROWS:
                return nvfp4_linear_mma_rows_cuda(x.contiguous(), w.w_q, w.w_sf, w.w_rs, out=out, f32=f32)
            if (
                not f32
                and x.is_cuda
                and x.dtype == torch.bfloat16
                and M >= 256
                and (1024 if pf_mode == "nvfp4" else 2048) <= w.N <= 16384
                and (w.K % 128) == 0
            ):
                if pf_mode == "nvfp4":
                    import flashinfer
                    from tools.k_sm121_mma import nvfp4_scales_from_amax_buf_cuda, nvfp4_scales_from_bf16_cuda
                    xc = x.contiguous()
                    wb_t, wsf_t, inv_gs_b, Np, bkd = w.ensure_fi_nv4()
                    pre_amax = w._pre_amax
                    w._pre_amax = None
                    if pre_amax is not None:
                        gs_a, alpha = nvfp4_scales_from_amax_buf_cuda(pre_amax, inv_gs_b)
                    else:
                        gs_a, alpha = nvfp4_scales_from_bf16_cuda(xc, inv_gs_b)
                    xa, xsf = flashinfer.fp4_quantize(xc, gs_a, sf_vec_size=16, is_sf_swizzled_layout=True)
                    y = flashinfer.mm_fp4(xa, wb_t, xsf, wsf_t, alpha, torch.bfloat16, backend=bkd)
                    if Np != w.N:
                        y = y[:, :w.N]
                    return y if out is None else out.copy_(y)
                if pf_mode == "fp8":
                    from tools.k_sm121_mma import quant_fp8_rows_cuda
                    w._pre_amax = None
                    w8t, ws_b, Np = w.ensure_fp8_pf()
                    xq, xs = quant_fp8_rows_cuda(x.contiguous())
                    y = torch._scaled_mm(xq.view(torch.float8_e4m3fn), w8t, scale_a=xs.view(M, 1), scale_b=ws_b, out_dtype=torch.bfloat16)
                    if Np != w.N:
                        y = y[:, :w.N]
                    return y if out is None else out.copy_(y)
            w._pre_amax = None
            y = F.linear(x, w.w_bf16)
            if f32:
                y = y.float()
            return y if out is None else out.copy_(y)

        return Product(
            prod, _R if not chunk else Props(True, "R", False),
            launches=("linear",) if chunk else ("nvfp4_linear_mma_rows",),
            scalars={"N": w.N, "K": w.K},
        )


class Inkling2HeadOp(Op):
    name = "head.softcap"

    def __init__(self, unembed_w, softcap: float, formats=(), end_tap_key: int | None = None):
        self.w = unembed_w
        self.softcap = float(softcap)
        self.formats = tuple(formats)
        self.end_tap_key = end_tap_key

    def weights(self) -> dict:
        return {"head": self.w}

    def columns(self) -> tuple:
        return ("slot",) if self.end_tap_key is not None else ()

    def _apply(self, n: torch.Tensor, prod, out=None):
        if (
            isinstance(self.w, _NVFP4PCWeight)
            and n.is_cuda
            and n.dtype == torch.bfloat16
            and n.shape[0] <= BLOCK_ROWS
            and (n.shape[1] % 128) == 0
        ):
            from tools.k_sm121_mma import nvfp4_linear_mma_rows_cuda
            return nvfp4_linear_mma_rows_cuda(
                n.contiguous(), self.w.w_q, self.w.w_sf, self.w.w_rs, out=out, f32=True, softcap=self.softcap
            )
        if (
            isinstance(self.w, _FP8PCWeight)
            and n.is_cuda
            and n.dtype == torch.bfloat16
            and n.shape[0] <= BLOCK_ROWS
            and (n.shape[1] % 64) == 0
        ):
            from tools.k_sm121_mma import fp8_linear_mma_rows_cuda, fp8_mma_linear_rows_cuda
            fn = fp8_mma_linear_rows_cuda if self.w.use_mma else fp8_linear_mma_rows_cuda
            return fn(
                n.contiguous(), self.w.w_u8, self.w.scale, out=out, f32=True, softcap=self.softcap
            )
        if (
            n.is_cuda
            and n.dtype == torch.bfloat16
            and isinstance(self.w, torch.Tensor)
            and self.w.dtype == torch.bfloat16
            and n.shape[0] <= BLOCK_ROWS
            and (n.shape[1] % 64) == 0
        ):
            from tools.k_sm121_mma import bf16_linear_mma_rows_cuda, is_sm12x_cuda
            if is_sm12x_cuda(n.device):
                return bf16_linear_mma_rows_cuda(
                    n.contiguous(), self.w, out=out, f32=True, softcap=self.softcap
                )
        lg = prod(n, None, True).float()
        if self.softcap > 0:
            if not n.is_cuda and lg.shape[0] > 1:
                lg = torch.cat([torch.tanh(lg[i:i + 1] / self.softcap) * self.softcap for i in range(lg.shape[0])], 0)
            else:
                lg = torch.tanh(lg / self.softcap) * self.softcap
        return lg if out is None else out.copy_(lg)

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        prod = pick(self.formats, self.w).bind(self.w, regime, device, rows)

        def run(ctx, n, out=None):
            return self._apply(n, prod, out)
        return [Step(self.name, f"{self.name}/{regime}", run, prod.props, launches=prod.launches + ("softcap",),
                     scalars={"softcap": self.softcap, "end_tap": self.end_tap_key})]

    def outputs(self, regime: str, device=None, rows: int | None = None) -> Step:
        step = self.bind(regime, device, rows)[0]
        tap_key = self.end_tap_key

        def run(ctx, n):
            parts = ctx.parts
            if tap_key is not None:
                cap = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
                for q in parts:
                    sink = sink_of(q)
                    if sink is not None and tap_key in sink.rows:
                        rows_n = n[q.sl] if len(parts) > 1 else n[:int(q.M)]
                        slot_col = q.d.get("slot")
                        if slot_col is not None and slot_col.numel() >= rows_n.shape[0]:
                            idx = slot_col[:rows_n.shape[0]].long()
                            if sink.ring:
                                idx = idx % sink.cap
                            sink.rows[tap_key].index_copy_(0, idx, rows_n)
                            if not cap:
                                sink.hi[tap_key] = int(q.start) + int(rows_n.shape[0])
                        else:
                            sink.put(tap_key, int(q.start), rows_n)
            if len(parts) == 1:
                rb = parts[0].rb
                rb["hidden"].copy_(n)
                step(ctx, n, rb["logits"])
                return
            logits = step(ctx, n)
            for q in parts:
                q.rb["hidden"].copy_(n[q.sl])
                q.rb["logits"].copy_(logits[q.sl])
        return Step(self.name, f"{self.name}.outputs/{regime}", run, step.props, launches=step.launches,
                    scalars=dict(step.scalars), subs=(step,))

    def chunk_outputs(self, device=None, rows: int | None = None) -> Step:
        step = self.bind("chunk", device, rows)[0]
        tap_key = self.end_tap_key

        def run(ctx, n):
            for q in ctx.parts:
                nq = n if len(ctx.parts) == 1 else n[q.sl]
                if tap_key is not None:
                    sink = sink_of(q)
                    if sink is not None and tap_key in sink.rows:
                        a = int(q.start)
                        b = a + int(nq.shape[0])
                        sink.write_range(tap_key, a, nq)
                        cb = getattr(sink, "on_chunk", None)
                        if cb is not None:
                            cb(a, b)
                mode = q.rb.get("head", "last")
                q.rb["hidden"] = nq
                q.rb["logits"] = None if mode == "none" else step(ctx, nq[-1:] if mode == "last" else nq)
        return Step(self.name, f"{self.name}.chunk/chunk", run, step.props, launches=step.launches,
                    scalars=dict(step.scalars), lanes="each", subs=(step,))


def _is_cuda_capturing(dev: torch.device) -> bool:
    if dev.type != "cuda":
        return False
    fn = getattr(torch.cuda, "is_current_stream_capturing", None)
    return bool(fn()) if fn is not None else False


def _get_multi_desc(owner, cache_attr: str, pinned_attr: str, dkey: tuple, dev: torch.device,
                    builder, max_eager: int = 1024) -> dict:
    """Return a cached GPU pointer-table descriptor, pinning any descriptor captured into a CUDA graph.

    Captured CUDA graphs bake the raw device addresses of descriptor tensors, so evicting them from a
    bounded cache allows the caching allocator to overwrite their storage while live graphs still read
    them (Xid 13 on replay). Descriptors observed during stream capture stay pinned permanently.
    """
    pinned = owner.__dict__.setdefault(pinned_attr, {})
    desc = pinned.get(dkey)
    if desc is not None:
        return desc
    cache = owner.__dict__.setdefault(cache_attr, {})
    desc = cache.get(dkey)
    if desc is not None:
        if _is_cuda_capturing(dev):
            pinned[dkey] = cache.pop(dkey)
        else:
            cache[dkey] = cache.pop(dkey)
        return desc
    desc = builder()
    if _is_cuda_capturing(dev):
        pinned[dkey] = desc
    else:
        while len(cache) >= max_eager:
            cache.pop(next(iter(cache)))
        cache[dkey] = desc
    return desc


class Inkling2AttnOp(Op):
    """Stateful Inkling 2 causal/sliding attention with SConv, L2Clip, LogScale, RelPosBias, Sinks & Gate."""
    name = "inkling2.attn"
    stateful = True

    def __init__(self, visit: VisitSpec, cfg: Inkling2Config, W: dict, formats=(), dtype: torch.dtype = torch.bfloat16,
                 pack_cache: dict | None = None, dense_mode: str = "0", defer_post_conv: bool = False):
        self.visit = visit
        self.cfg = cfg
        self.dtype = dtype
        self.formats = tuple(formats)
        self.defer_post_conv = bool(defer_post_conv)
        li = visit.phys_layer
        vi = visit.conv_slot
        sa = f"layers.{li}.self_attn."
        lp = f"layers.{li}."
        self.is_global = visit.is_global
        self.hq = cfg.num_attention_heads if self.is_global else cfg.swa_num_attention_heads
        self.hk = cfg.num_key_value_heads if self.is_global else cfg.swa_num_key_value_heads
        self.D = cfg.head_dim if self.is_global else cfg.swa_head_dim
        self.window = None if self.is_global else cfg.sliding_window_size
        self.rel_extent = cfg.rel_extent if self.is_global else cfg.sliding_window_size
        self.taps_kv = cfg.sconv_kernel_size
        self.taps_post = cfg.conv_kernel_size
        self.qk_clip = cfg.qk_l2_clip_threshold
        self.rel_clip = cfg.rel_l2_clip_threshold
        self.eps = cfg.rms_norm_eps

        self.wq = W[sa + "q_proj.linear.weight"]
        self.q_scale = W[sa + "q_proj.norm.scale"]
        self.wk = W[sa + "k_proj.linear.weight"]
        self.wv = W[sa + "v_proj.linear.weight"]
        self.wo_gate = W[sa + "o_proj.gate_proj.weight"]
        self.wo = W[sa + "o_proj.linear.weight"]
        self.wsink = W[sa + "sink_proj.weight"]
        self.wrel = W[sa + "relative_position_bias.linear.weight"]
        self.rel_scale = W[sa + "relative_position_bias.norm.scale"]
        self.rel_proj = W[sa + "relative_position_bias.proj"]
        self.post_attn_conv_w = W[lp + "post_attention_convolution.conv1d.weight"]

        if self.is_global:
            self.ks_static = W[sa + "k_proj.sconv.static_weight"]
            self.ks_proj = W[sa + "k_proj.sconv.weight_proj.weight"]
            self.vs_static = W[sa + "v_proj.sconv.static_weight"]
            self.vs_proj = W[sa + "v_proj.sconv.weight_proj.weight"]
            self.ks_w = self.vs_w = None
        else:
            self.ks_w = W[sa + "k_proj.sconv.conv1d.weight"]
            self.vs_w = W[sa + "v_proj.sconv.conv1d.weight"]
            self.ks_static = self.ks_proj = self.vs_static = self.vs_proj = None

        # Pack same-input BF16 CUDA projections once per physical layer; keep (q_in, k_in, v_in) separate on msg passes.
        self._w_all_in = self._w_qrsg = self._w_kk = self._w_vv = None
        pc = pack_cache if pack_cache is not None else {}
        if self.wq.is_cuda and dtype == torch.bfloat16:
            if not self.is_global and all(
                torch.is_tensor(t) and t.dtype == torch.bfloat16
                for t in (self.wq, self.wrel, self.wsink, self.wo_gate, self.wk, self.wv)
            ):
                cached = pc.get((li, "swa"))
                if cached is None:
                    pack = (self.wq, self.wrel, self.wsink, self.wo_gate, self.wk, self.wv)
                    cat = torch.cat(pack, dim=0).contiguous()
                    sizes = [t.shape[0] for t in pack]
                    views = cat.split(sizes, dim=0)
                    for key, view in zip(
                        ("q_proj.linear.weight", "relative_position_bias.linear.weight",
                         "sink_proj.weight", "o_proj.gate_proj.weight",
                         "k_proj.linear.weight", "v_proj.linear.weight"),
                        views,
                    ):
                        W[sa + key] = view
                    qrsg_rows = sum(sizes[:4])
                    cached = pc[(li, "swa")] = (cat, sizes, sizes[:4], qrsg_rows, views)
                cat, sizes, sizes_qrsg, qrsg_rows, views = cached
                self.wq, self.wrel, self.wsink, self.wo_gate, self.wk, self.wv = views
                if visit.msg_slot is None:
                    self._w_all_in = (cat, sizes)
                else:
                    self._w_qrsg = (cat[:qrsg_rows], sizes_qrsg)
            elif self.is_global:
                if all(torch.is_tensor(t) and t.dtype == torch.bfloat16
                       for t in (self.wq, self.wrel, self.wsink, self.wo_gate)):
                    c_q_entry = pc.get((li, "qrsg"))
                    if c_q_entry is None:
                        p_q = (self.wq, self.wrel, self.wsink, self.wo_gate)
                        c_q = torch.cat(p_q, dim=0).contiguous()
                        s_q = [t.shape[0] for t in p_q]
                        vq = c_q.split(s_q, dim=0)
                        for key, view in zip(
                            ("q_proj.linear.weight", "relative_position_bias.linear.weight",
                             "sink_proj.weight", "o_proj.gate_proj.weight"),
                            vq,
                        ):
                            W[sa + key] = view
                        c_q_entry = pc[(li, "qrsg")] = (c_q, s_q, vq)
                    c_q, s_q, vq = c_q_entry
                    self.wq, self.wrel, self.wsink, self.wo_gate = vq
                    self._w_qrsg = (c_q, s_q)
                if all(torch.is_tensor(t) and t.dtype == torch.bfloat16 for t in (self.wk, self.ks_proj)):
                    c_k_entry = pc.get((li, "kk"))
                    if c_k_entry is None:
                        c_k = torch.cat((self.wk, self.ks_proj), dim=0).contiguous()
                        s_k = [self.wk.shape[0], self.ks_proj.shape[0]]
                        vk = c_k.split(s_k, dim=0)
                        W[sa + "k_proj.linear.weight"] = vk[0]
                        W[sa + "k_proj.sconv.weight_proj.weight"] = vk[1]
                        c_k_entry = pc[(li, "kk")] = (c_k, s_k, vk)
                    c_k, s_k, vk = c_k_entry
                    self.wk, self.ks_proj = vk
                    self._w_kk = (c_k, s_k)
                if all(torch.is_tensor(t) and t.dtype == torch.bfloat16 for t in (self.wv, self.vs_proj)):
                    c_v_entry = pc.get((li, "vv"))
                    if c_v_entry is None:
                        c_v = torch.cat((self.wv, self.vs_proj), dim=0).contiguous()
                        s_v = [self.wv.shape[0], self.vs_proj.shape[0]]
                        vv = c_v.split(s_v, dim=0)
                        W[sa + "v_proj.linear.weight"] = vv[0]
                        W[sa + "v_proj.sconv.weight_proj.weight"] = vv[1]
                        c_v_entry = pc[(li, "vv")] = (c_v, s_v, vv)
                    c_v, s_v, vv = c_v_entry
                    self.wv, self.vs_proj = vv
                    self._w_vv = (c_v, s_v)
            if dense_mode != "0":
                use_nv4 = dense_mode in ("nvfp4", "nvfp4_proj")
                use_mma = dense_mode != "w8a16"
                k_div = 128 if use_nv4 else 64

                def _qdense(key, tensor):
                    q = pc.get(key)
                    if q is None:
                        q = pc[key] = _NVFP4PCWeight.from_bf16(tensor) if use_nv4 else _FP8PCWeight.from_bf16(tensor, use_mma=use_mma)
                    return q

                if isinstance(self.wo, torch.Tensor) and (self.wo.shape[1] % k_div) == 0:
                    self.wo = _qdense((li, "qd_wo"), self.wo)
                if self._w_all_in is not None and (self._w_all_in[0].shape[1] % k_div) == 0:
                    q_all = _qdense((li, "qd_swa_all"), self._w_all_in[0])
                    self._w_all_in = (q_all, self._w_all_in[1])
                elif self._w_qrsg is not None and (self._w_qrsg[0].shape[1] % k_div) == 0:
                    if not self.is_global and (li, "qd_swa_all") in pc:
                        q_qrsg = pc.get((li, "qd_swa_qrsg"))
                        if q_qrsg is None:
                            q_qrsg = pc[(li, "qd_swa_qrsg")] = pc[(li, "qd_swa_all")].slice_rows(0, self._w_qrsg[0].shape[0])
                        self._w_qrsg = (q_qrsg, self._w_qrsg[1])
                    else:
                        self._w_qrsg = (_qdense((li, "qd_qrsg"), self._w_qrsg[0]), self._w_qrsg[1])
                if self._w_kk is not None and (self._w_kk[0].shape[1] % k_div) == 0:
                    self._w_kk = (_qdense((li, "qd_kk"), self._w_kk[0]), self._w_kk[1])
                elif not self.is_global and self._w_all_in is None and isinstance(self.wk, torch.Tensor) and (self.wk.shape[1] % k_div) == 0:
                    self.wk = _qdense((li, "qd_wk"), self.wk)
                if self._w_vv is not None and (self._w_vv[0].shape[1] % k_div) == 0:
                    self._w_vv = (_qdense((li, "qd_vv"), self._w_vv[0]), self._w_vv[1])
                elif not self.is_global and self._w_all_in is None and isinstance(self.wv, torch.Tensor) and (self.wv.shape[1] % k_div) == 0:
                    self.wv = _qdense((li, "qd_wv"), self.wv)

        self.k_name, self.v_name = f"k.{vi}", f"v.{vi}"
        self.bk_name, self.bv_name = f"bk.{vi}", f"bv.{vi}"
        self.ks_sec, self.vs_sec, self.as_sec = f"ks.{vi}", f"vs.{vi}", f"as.{vi}"
        self.ks_sc, self.vs_sc, self.as_sc = f"ksc.{vi}", f"vsc.{vi}", f"asc.{vi}"
        if self.is_global:
            self.cls_key = "attn"
            self.ctx_class = self._ctx_class

    def _ctx_class(self, rows: int, cap: int) -> int:
        from tools.k_rel_sink_attn import class_of
        return class_of(rows, cap)

    def weights(self) -> dict:
        out = {
            "wq": self.wq, "q_scale": self.q_scale, "wk": self.wk, "wv": self.wv,
            "wo_gate": self.wo_gate, "wo": self.wo, "wsink": self.wsink,
            "wrel": self.wrel, "rel_scale": self.rel_scale, "rel_proj": self.rel_proj,
            "post_attn_conv": self.post_attn_conv_w,
        }
        if self.is_global:
            out.update({"ks_static": self.ks_static, "ks_proj": self.ks_proj,
                        "vs_static": self.vs_static, "vs_proj": self.vs_proj})
        else:
            out.update({"ks_w": self.ks_w, "vs_w": self.vs_w})
        return out

    def state(self, cap: int) -> StateDecl:
        Skv = self.taps_kv - 1
        Sp = self.taps_post - 1
        Ck = self.hk * self.D
        H = self.cfg.hidden_size
        secs = [
            Section(self.ks_sec, (Skv, Ck), torch.float32),
            Section(self.vs_sec, (Skv, Ck), torch.float32),
            Section(self.as_sec, (Sp, H), torch.float32),
        ]
        sc = [
            (self.ks_sc, (ROWS, Ck), torch.float32),
            (self.vs_sc, (ROWS, Ck), torch.float32),
            (self.as_sc, (ROWS, H), torch.float32),
        ]
        if self.window is not None:
            secs.append(Section(self.k_name, (self.hk, self.window, self.D), self.dtype))
            secs.append(Section(self.v_name, (self.hk, self.window, self.D), self.dtype))
            sc.append((self.bk_name, (self.hk, ROWS, self.D), self.dtype))
            sc.append((self.bv_name, (self.hk, ROWS, self.D), self.dtype))
            return StateDecl(sections=tuple(secs), scratch=tuple(sc))
        views = (View(self.k_name, (self.hk, ROWS, self.D), self.dtype),
                 View(self.v_name, (self.hk, ROWS, self.D), self.dtype))
        return StateDecl(sections=tuple(secs), views=views, scratch=tuple(sc))

    def columns(self) -> tuple:
        return ("pos", "slot", "ctl", "anc", "csrc")

    def column(self, name: str):
        if name == "csrc":
            return stage.Column("csrc", stage.INT32, self.taps_kv - 1, _ConvSrc(self.taps_kv))
        if name == "anc":
            return stage.Column("anc", stage.INT32, BLOCK_ROWS, stage.anc_fill, partial=True, rows_only=True)
        return None

    def commit_columns(self) -> list:
        return [("cols", self.taps_kv - 1, _ConvCols(self.taps_kv - 1))]

    def commit_step(self) -> Step:
        def run(cctx):
            st, d, sc = cctx.state, cctx.d, cctx.rb["scratch"]
            ks = st[self.ks_sec]
            if ks.is_cuda:
                from tools.k_sm121_mma import commit_attn_visit_cuda, is_sm12x_cuda
                if is_sm12x_cuda(ks.device):
                    if self.window is not None and (self.D & 7) == 0 and st[self.k_name].dtype == torch.bfloat16:
                        commit_attn_visit_cuda(
                            ks, sc[self.ks_sc], st[self.vs_sec], sc[self.vs_sc],
                            st[self.as_sec], sc[self.as_sc], d["cols"],
                            st[self.k_name], sc[self.bk_name],
                            st[self.v_name], sc[self.bv_name],
                            d["idx"], d["dst"],
                        )
                        return
                    commit_attn_visit_cuda(
                        ks, sc[self.ks_sc], st[self.vs_sec], sc[self.vs_sc],
                        st[self.as_sec], sc[self.as_sc], d["cols"],
                    )
                    if self.window is not None:
                        W = self.window
                        idx = d["idx"]
                        dst = (d["dst"] % W).long()
                        st[self.k_name].index_copy_(1, dst, sc[self.bk_name].index_select(1, idx))
                        st[self.v_name].index_copy_(1, dst, sc[self.bv_name].index_select(1, idx))
                    elif cctx.moved:
                        for nm in (self.k_name, self.v_name):
                            t = st[nm]
                            t.index_copy_(1, d["dst"], t.index_select(1, d["src"]))
                    return
            for sec_name, sc_name in ((self.ks_sec, self.ks_sc), (self.vs_sec, self.vs_sc), (self.as_sec, self.as_sc)):
                sec = st[sec_name]
                sec.copy_(torch.cat([sec, sc[sc_name]], 0).index_select(0, d["cols"]))
            if self.window is not None:
                W = self.window
                idx = d["idx"]
                dst = (d["dst"] % W).long()
                st[self.k_name].index_copy_(1, dst, sc[self.bk_name].index_select(1, idx))
                st[self.v_name].index_copy_(1, dst, sc[self.bv_name].index_select(1, idx))
            elif cctx.moved:
                for nm in (self.k_name, self.v_name):
                    t = st[nm]
                    t.index_copy_(1, d["dst"], t.index_select(1, d["src"]))

        return Step(self.name, f"{self.name}.commit", run, _R, stateful=True, lanes="each",
                    launches=("index_select", "index_copy"), scalars={"visit": self.visit.visit_idx})

    def _norm_q(self, q_lin: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        M = q_lin.shape[0]
        qh = q_lin.view(M, self.hq, self.D)
        if qh.is_cuda:
            from tools.k_attn_res import qk_clip_log_row
            return qk_clip_log_row(
                qh, self.qk_clip, scale_w=self.q_scale,
                pos=pos if self.is_global else None,
                log_alpha=self.cfg.log_scaling_alpha,
                log_n_floor=self.cfg.log_scaling_n_floor,
            )
        if M > 1:
            return torch.cat([self._norm_q(q_lin[i:i + 1], pos[i:i + 1]) for i in range(M)], dim=0)
        dt = qh.dtype
        qf = qh.float() * self.q_scale.float()
        n = torch.linalg.vector_norm(qf, dim=-1, keepdim=True)
        qh = (qf * (self.qk_clip / (n + 1e-6)).clamp(max=1.0)).to(dt)
        if self.is_global:
            qh = _log_scale(qh, pos, self.cfg.log_scaling_alpha, self.cfg.log_scaling_n_floor)
        return qh

    def _norm_rel(self, r_lin: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        M = r_lin.shape[0]
        rh = r_lin.view(M, self.hq, self.cfg.d_rel)
        if rh.is_cuda:
            from tools.k_attn_res import qk_clip_log_row
            return qk_clip_log_row(
                rh, self.rel_clip, scale_w=self.rel_scale,
                pos=pos if self.is_global else None,
                log_alpha=self.cfg.log_scaling_alpha,
                log_n_floor=self.cfg.log_scaling_n_floor,
            )
        if M > 1:
            return torch.cat([self._norm_rel(r_lin[i:i + 1], pos[i:i + 1]) for i in range(M)], dim=0)
        dt = rh.dtype
        rf = rh.float() * self.rel_scale.float()
        n = torch.linalg.vector_norm(rf, dim=-1, keepdim=True)
        rh = (rf * (self.rel_clip / (n + 1e-6)).clamp(max=1.0)).to(dt)
        if self.is_global:
            rh = _log_scale(rh, pos, self.cfg.log_scaling_alpha, self.cfg.log_scaling_n_floor)
        return rh

    def _attend(self, qh: torch.Tensor, k_vis: torch.Tensor, v_vis: torch.Tensor,
                rel_h: torch.Tensor, sink_v: torch.Tensor,
                q_pos: torch.Tensor, kv_pos: torch.Tensor, mask_vis: torch.Tensor | None = None) -> torch.Tensor:
        """`qh`: [M, Hq, D], `k_vis`/`v_vis`: [Hk, N, D], `rel_h`: [M, Hq, d_rel], `sink_v`: [M, Hq]."""
        rep = self.hq // self.hk
        kh = k_vis.repeat_interleave(rep, dim=0)  # [Hq, N, D]
        vh = v_vis.repeat_interleave(rep, dim=0)
        rel_p = self.rel_proj.to(rel_h.dtype)

        def _one_row(r: int) -> torch.Tensor:
            q_r = qh[r:r + 1].transpose(0, 1)  # [Hq, 1, D]
            if mask_vis is not None:
                vis = mask_vis[r]
                kh_r, vh_r, kv_r = kh[:, vis], vh[:, vis], kv_pos[vis]
            else:
                kh_r, vh_r, kv_r = kh, vh, kv_pos
            sc = torch.matmul(q_r, kh_r.transpose(-1, -2)) * (self.D ** -0.5)  # [Hq, 1, N_vis]
            dist = q_pos[r:r + 1, None] - kv_r[None, :]  # [1, N_vis]
            valid_rel = (dist >= 0) & (dist < self.rel_extent)
            g_idx = dist.clamp(0, self.rel_extent - 1).unsqueeze(0).expand(self.hq, -1, -1)
            rel_lg = torch.matmul(rel_h[r:r + 1].transpose(0, 1), rel_p)
            bias = rel_lg.gather(-1, g_idx).masked_fill(~valid_rel.unsqueeze(0), 0.0)
            sc = sc + bias.to(sc.dtype)
            snk = sink_v[r:r + 1].transpose(0, 1).unsqueeze(-1).to(sc.dtype)
            pr = F.softmax(torch.cat([sc, snk], dim=-1).float(), dim=-1)[..., :-1].to(qh.dtype)
            return torch.matmul(pr, vh_r).transpose(0, 1).contiguous().view(1, -1)

        if not qh.is_cuda and qh.shape[0] > 1:
            return torch.cat([_one_row(r) for r in range(qh.shape[0])], dim=0)
        q_t = qh.transpose(0, 1)  # [Hq, M, D]
        scores = torch.matmul(q_t, kh.transpose(-1, -2)) * (self.D ** -0.5)  # [Hq, M, N]
        dist = q_pos[:, None] - kv_pos[None, :]  # [M, N]
        valid_rel = (dist >= 0) & (dist < self.rel_extent)
        g_idx = dist.clamp(0, self.rel_extent - 1).unsqueeze(0).expand(self.hq, -1, -1)
        rel_logits = torch.matmul(rel_h.transpose(0, 1), rel_p)  # [Hq, M, rel_extent]
        rel_bias = rel_logits.gather(-1, g_idx).masked_fill(~valid_rel.unsqueeze(0), 0.0)
        scores = scores + rel_bias.to(scores.dtype)
        if mask_vis is not None:
            scores = scores.masked_fill(~mask_vis.unsqueeze(0), float("-inf"))
        sinks = sink_v.transpose(0, 1).unsqueeze(-1).to(scores.dtype)  # [Hq, M, 1]
        probs = F.softmax(torch.cat([scores, sinks], dim=-1).float(), dim=-1)[..., :-1].to(qh.dtype)
        out = torch.matmul(probs, vh).transpose(0, 1).contiguous()  # [M, Hq, D]
        return out.view(qh.shape[0], -1)

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        lin_fmt = self.formats
        all_p = pick(lin_fmt, self._w_all_in[0]).bind(self._w_all_in[0], regime, device, rows) if self._w_all_in else None
        qrsg_p = pick(lin_fmt, self._w_qrsg[0]).bind(self._w_qrsg[0], regime, device, rows) if self._w_qrsg else None
        kk_p = pick(lin_fmt, self._w_kk[0]).bind(self._w_kk[0], regime, device, rows) if self._w_kk else None
        vv_p = pick(lin_fmt, self._w_vv[0]).bind(self._w_vv[0], regime, device, rows) if self._w_vv else None

        q_p = None if (all_p or qrsg_p) else pick(lin_fmt, self.wq).bind(self.wq, regime, device, rows)
        r_p = None if (all_p or qrsg_p) else pick(lin_fmt, self.wrel).bind(self.wrel, regime, device, rows)
        s_p = None if (all_p or qrsg_p) else pick(lin_fmt, self.wsink).bind(self.wsink, regime, device, rows)
        g_p = None if (all_p or qrsg_p) else pick(lin_fmt, self.wo_gate).bind(self.wo_gate, regime, device, rows)
        k_p = None if (all_p or kk_p) else pick(lin_fmt, self.wk).bind(self.wk, regime, device, rows)
        v_p = None if (all_p or vv_p) else pick(lin_fmt, self.wv).bind(self.wv, regime, device, rows)
        o_p = pick(lin_fmt, self.wo).bind(self.wo, regime, device, rows)
        ks_p = None if (not self.is_global or kk_p) else pick(lin_fmt, self.ks_proj).bind(self.ks_proj, regime, device, rows)
        vs_p = None if (not self.is_global or vv_p) else pick(lin_fmt, self.vs_proj).bind(self.vs_proj, regime, device, rows)
        chunk = (regime == "chunk")

        def run(ctx, x):
            q_in, k_in, v_in = x if isinstance(x, tuple) else (x, x, x)
            if all_p is not None:
                q_all, r_all, sink_all, gate_all, k_all, v_all = all_p(q_in).split(self._w_all_in[1], dim=-1)
                ks_dyn_all = vs_dyn_all = None
            else:
                if qrsg_p is not None:
                    q_all, r_all, sink_all, gate_all = qrsg_p(q_in).split(self._w_qrsg[1], dim=-1)
                else:
                    q_all, r_all, sink_all, gate_all = q_p(q_in), r_p(q_in), s_p(q_in), g_p(q_in)
                if kk_p is not None:
                    k_all, ks_dyn_all = kk_p(k_in).split(self._w_kk[1], dim=-1)
                else:
                    k_all = k_p(k_in)
                    ks_dyn_all = ks_p(k_in) if self.is_global else None
                if vv_p is not None:
                    v_all, vs_dyn_all = vv_p(v_in).split(self._w_vv[1], dim=-1)
                else:
                    v_all = v_p(v_in)
                    vs_dyn_all = vs_p(v_in) if self.is_global else None

            parts = ctx.parts
            n_parts = len(parts)
            # Unified SM121a batched decode/verify path for BOTH B=1 (decode & verify) and B=2..8!
            # Guarantees 100% bitwise M=1 == M=K == Multi-Lane invariance and collapses ~48 launches -> 4!
            use_multi = (
                n_parts >= 1
                and q_all.is_cuda
                and not chunk
                and self.D == 128
                and self.taps_kv == 4
                and q_all.dtype == torch.bfloat16
            )
            if use_multi:
                from tools.k_sm121_mma import is_sm12x_cuda
                use_multi = is_sm12x_cuda(q_all.device) and (
                    n_parts == 1
                    or (
                        all(p.state[self.k_name].stride(0) == p.state[self.v_name].stride(0) for p in parts)
                        and len({p.d["csrc"].stride(0) for p in parts}) == 1
                        and len({p.d["ctl"].stride(0) for p in parts}) == 1
                        and len({p.d["anc"].stride(0) for p in parts}) == 1
                        and len({int(p.d["anc"].shape[1]) for p in parts}) == 1
                        and (
                            self.window is None
                            or (
                                len({p.state[self.k_name].stride(0) for p in parts}) == 1
                                and len({p.rb["scratch"][self.bk_name].stride(0) for p in parts}) == 1
                                and len({p.rb["scratch"][self.bv_name].stride(0) for p in parts}) == 1
                            )
                        )
                    )
                )
            if use_multi:
                from tools.k_rel_sink_attn import class_of, rel_sink_attn_rows_multi
                from tools.k_sm121_mma import (
                    qk_clip_log_pair_cuda,
                    sconv_dynamic_multi_kv_norm_cuda,
                    sconv_static_multi_cuda,
                    sconv_static_multi_kv_norm_cuda,
                )
                if self.window is not None:
                    dkey = tuple(
                        (
                            p.M,
                            p.state[self.k_name].stride(0),
                            p.state[self.ks_sec].data_ptr(), p.rb["scratch"][self.ks_sc].data_ptr(),
                            p.state[self.vs_sec].data_ptr(), p.rb["scratch"][self.vs_sc].data_ptr(),
                            p.state[self.k_name].data_ptr(), p.state[self.v_name].data_ptr(),
                            p.rb["scratch"][self.bk_name].data_ptr(), p.rb["scratch"][self.bv_name].data_ptr(),
                            p.d["csrc"].data_ptr(), p.d["slot"].data_ptr(), p.d["pos"].data_ptr(),
                            p.d["ctl"].data_ptr(), p.d["anc"].data_ptr(),
                            p.state[self.as_sec].data_ptr(), p.rb["scratch"][self.as_sc].data_ptr(),
                        )
                        for p in parts
                    )
                else:
                    dkey = tuple(
                        (
                            p.M,
                            p.state[self.k_name].stride(0),
                            p.state[self.ks_sec].data_ptr(), p.rb["scratch"][self.ks_sc].data_ptr(),
                            p.state[self.vs_sec].data_ptr(), p.rb["scratch"][self.vs_sc].data_ptr(),
                            p.state[self.k_name].data_ptr(), p.state[self.v_name].data_ptr(),
                            p.d["csrc"].data_ptr(), p.d["slot"].data_ptr(), p.d["pos"].data_ptr(),
                            p.d["ctl"].data_ptr(), p.d["anc"].data_ptr(),
                            p.state[self.as_sec].data_ptr(), p.rb["scratch"][self.as_sc].data_ptr(),
                        )
                        for p in parts
                    )
                dev = q_all.device

                def _build_attn_desc():
                    lane_of_row_l, local_row_l, row_base_l, m_offs_l = [], [], [], [0]
                    acc_m = 0
                    for bi, p in enumerate(parts):
                        for lr in range(p.M):
                            lane_of_row_l.append(bi)
                            local_row_l.append(lr)
                            row_base_l.append(acc_m)
                        acc_m += p.M
                        m_offs_l.append(acc_m)
                    lane_m_l = [p.M for p in parts]
                    slab32 = torch.tensor(
                        lane_of_row_l + local_row_l + row_base_l + lane_m_l + m_offs_l,
                        dtype=torch.int32, device=dev,
                    )
                    m_tot = acc_m
                    o1 = m_tot
                    o2 = o1 + m_tot
                    o3 = o2 + m_tot
                    o4 = o3 + n_parts
                    kb_ptrs = (
                        [p.rb["scratch"][self.bk_name].data_ptr() for p in parts]
                        if self.window is not None
                        else [p.state[self.k_name].data_ptr() for p in parts]
                    )
                    vb_ptrs = (
                        [p.rb["scratch"][self.bv_name].data_ptr() for p in parts]
                        if self.window is not None
                        else [p.state[self.v_name].data_ptr() for p in parts]
                    )
                    slab64 = torch.tensor([
                        [p.state[self.ks_sec].data_ptr() for p in parts],
                        [p.rb["scratch"][self.ks_sc].data_ptr() for p in parts],
                        [p.state[self.vs_sec].data_ptr() for p in parts],
                        [p.rb["scratch"][self.vs_sc].data_ptr() for p in parts],
                        [p.state[self.k_name].data_ptr() for p in parts],
                        [p.state[self.v_name].data_ptr() for p in parts],
                        [p.state[self.k_name].stride(0) for p in parts],
                        kb_ptrs,
                        vb_ptrs,
                        [p.d["csrc"].data_ptr() for p in parts],
                        [p.d["slot"].data_ptr() for p in parts],
                        [p.d["pos"].data_ptr() for p in parts],
                        [p.d["ctl"].data_ptr() for p in parts],
                        [p.d["anc"].data_ptr() for p in parts],
                        [p.state[self.as_sec].data_ptr() for p in parts],
                        [p.rb["scratch"][self.as_sc].data_ptr() for p in parts],
                    ], dtype=torch.int64, device=dev)
                    return {
                        "B": n_parts,
                        "max_m": max(lane_m_l),
                        "_slab32": slab32,
                        "_slab64": slab64,
                        "lane_of_row": slab32[0:o1],
                        "local_row": slab32[o1:o2],
                        "row_base": slab32[o2:o3],
                        "lane_m": slab32[o3:o4],
                        "m_offs": slab32[o4:],
                        "ks_sec": slab64[0],
                        "ks_sc": slab64[1],
                        "vs_sec": slab64[2],
                        "vs_sc": slab64[3],
                        "kc": slab64[4],
                        "vc": slab64[5],
                        "k_stride_h": slab64[6],
                        "kb": slab64[7],
                        "vb": slab64[8],
                        "csrc": slab64[9],
                        "slot": slab64[10],
                        "pos": slab64[11],
                        "ctl": slab64[12],
                        "anc": slab64[13],
                        "as_sec": slab64[14],
                        "as_sc": slab64[15],
                    }

                desc = _get_multi_desc(self, "_multi_attn_cache", "_multi_attn_pinned", dkey, dev, _build_attn_desc)

                p0 = parts[0]
                if self.window is not None:
                    wk2 = self.ks_w.reshape(-1, self.taps_kv)
                    wv2 = self.vs_w.reshape(-1, self.taps_kv)
                    bk0 = p0.rb["scratch"][self.bk_name]
                    bv0 = p0.rb["scratch"][self.bv_name]
                    sconv_static_multi_kv_norm_cuda(
                        k_all, v_all, wk2, wv2,
                        desc["ks_sec"], desc["ks_sc"], desc["vs_sec"], desc["vs_sc"],
                        desc["kc"], desc["vc"], desc["kb"], desc["vb"],
                        desc["csrc"], desc["slot"],
                        desc["lane_of_row"], desc["local_row"], desc["row_base"], desc["lane_m"],
                        self.hk, int(self.window), int(bk0.shape[1]),
                        1.0 / math.sqrt(self.taps_kv + 1), self.qk_clip, self.eps, write_flag=bool(ctx.write),
                    )
                    if self.cfg.d_rel == 16:
                        qh_all, rh_all = qk_clip_log_pair_cuda(
                            q_all.view(-1, self.hq, self.D), self.q_scale,
                            r_all.view(-1, self.hq, 16), self.rel_scale,
                            None, self.qk_clip, self.rel_clip,
                        )
                    else:
                        qh_all = self._norm_q(q_all, None)
                        rh_all = self._norm_rel(r_all, None)
                    ns = 1
                    s_kbh, s_kbr = bk0.stride(0), bk0.stride(1)
                    s_vbh, s_vbr = bv0.stride(0), bv0.stride(1)
                else:
                    kc0 = p0.state[self.k_name]
                    vc0 = p0.state[self.v_name]
                    sconv_dynamic_multi_kv_norm_cuda(
                        k_all, ks_dyn_all, v_all, vs_dyn_all, self.ks_static, self.vs_static,
                        desc["ks_sec"], desc["ks_sc"], desc["vs_sec"], desc["vs_sc"],
                        desc["kc"], desc["vc"], desc["csrc"], desc["slot"],
                        desc["lane_of_row"], desc["local_row"], desc["row_base"], desc["lane_m"],
                        self.hk, int(kc0.stride(0)),
                        1.0 / math.sqrt(2 * self.taps_kv + 1), self.qk_clip, self.eps, write_flag=bool(ctx.write),
                        k_stride_h_ptrs=desc["k_stride_h"],
                    )
                    pos_all = p0.d["pos"][:p0.M] if n_parts == 1 else torch.cat([p.d["pos"][:p.M] for p in parts], dim=0)
                    if self.cfg.d_rel == 16:
                        qh_all, rh_all = qk_clip_log_pair_cuda(
                            q_all.view(-1, self.hq, self.D), self.q_scale,
                            r_all.view(-1, self.hq, 16), self.rel_scale,
                            pos_all, self.qk_clip, self.rel_clip,
                            self.cfg.log_scaling_alpha, self.cfg.log_scaling_n_floor,
                        )
                    else:
                        qh_all = self._norm_q(q_all, pos_all)
                        rh_all = self._norm_rel(r_all, pos_all)
                    ns = max(
                        p.cls["attn"] if getattr(p, "cls", None) else class_of(p.state.length + p.M, p.state.cap)
                        for p in parts
                    )
                    s_kbh, s_kbr = kc0.stride(0), kc0.stride(1)
                    s_vbh, s_vbr = vc0.stride(0), vc0.stride(1)

                kc0, vc0 = p0.state[self.k_name], p0.state[self.v_name]
                o_cat = rel_sink_attn_rows_multi(
                    qh_all, rh_all, self.rel_proj, sink_all,
                    desc["kc"], desc["vc"], desc["kb"], desc["vb"],
                    desc["pos"], desc["ctl"], desc["anc"], desc["m_offs"],
                    desc["B"], desc["max_m"], self.hk,
                    kc0.stride(0), kc0.stride(1), vc0.stride(0), vc0.stride(1),
                    s_kbh, s_kbr, s_vbh, s_vbr,
                    p0.d["ctl"].stride(0), p0.d["anc"].stride(0), int(p0.d["anc"].shape[1]),
                    ns, window=(int(self.window) if self.window is not None else 0), rel_extent=self.rel_extent,
                    s_kch_ptrs=(desc["k_stride_h"] if self.window is None else None),
                )
                from tools.k_nvfp4_moe import gate_mul_bf16_cuda
                o_cat = gate_mul_bf16_cuda(o_cat, gate_all)
                proj_out = o_p(o_cat)
                w_pa = self.post_attn_conv_w.reshape(-1, self.taps_post)
                return sconv_static_multi_cuda(
                    proj_out, w_pa, desc["as_sec"], desc["as_sc"], desc["csrc"],
                    desc["lane_of_row"], desc["local_row"], desc["row_base"], desc["lane_m"],
                    1.0 / math.sqrt(self.taps_post + 1), write_flag=bool(ctx.write),
                )

            # Fast zero-copy SM121a chunk prefill path (eliminates strided .contiguous() copies, eager _l2_clip,
            # eager _norm_rms_fp32, transpose/index_copy_/torch.cat, and separate gate_mul!).
            if (
                chunk
                and q_all.is_cuda
                and q_all.dtype == torch.bfloat16
                and self.D == 128
                and self.taps_kv == 4
                and self.taps_post == 4
                and self.cfg.d_rel == 16
            ):
                from tools.k_rel_sink_attn import rel_sink_attn_chunk
                from tools.k_sm121_mma import (
                    is_sm12x_cuda,
                    qk_clip_log_pair_cuda,
                    sconv_dynamic_kv_norm_chunk_cuda,
                    sconv_static_chunk_vec8_cuda,
                    sconv_static_kv_norm_chunk_cuda,
                )
                if is_sm12x_cuda(q_all.device):
                    if n_parts == 1:
                        pos_q = parts[0].d["pos"][:parts[0].M] if self.is_global else None
                    elif not self.is_global:
                        pos_q = None
                    else:
                        pos_q = torch.cat([p.d["pos"][:p.M] for p in parts], dim=0)
                    qh_all, rh_all = qk_clip_log_pair_cuda(
                        q_all.unflatten(-1, (self.hq, self.D)), self.q_scale,
                        r_all.unflatten(-1, (self.hq, 16)), self.rel_scale,
                        pos_q, self.qk_clip, self.rel_clip,
                        self.cfg.log_scaling_alpha, self.cfg.log_scaling_n_floor,
                    )
                    attn_outs = []
                    inv_kv = 1.0 / math.sqrt(2 * self.taps_kv + 1 if self.is_global else self.taps_kv + 1)
                    wk2 = self.ks_w.reshape(-1, self.taps_kv) if self.ks_w is not None else None
                    wv2 = self.vs_w.reshape(-1, self.taps_kv) if self.vs_w is not None else None
                    from tools.k_sm121_mma import nvfp4_amax_buf_cuda
                    use_o_amax = (
                        n_parts == 1
                        and isinstance(self.wo, _NVFP4PCWeight)
                        and q_all.shape[0] >= 256
                        and (_S.get("INKLING2_PREFILL_DENSE") or "fp8").strip().lower() == "nvfp4"
                    )
                    o_amax = nvfp4_amax_buf_cuda(q_all.device) if use_o_amax else None
                    for p in parts:
                        sl = p.sl if n_parts > 1 else slice(0, p.M)
                        st = p.state
                        pos = p.d["pos"][:p.M]
                        L = int(p.start)
                        if self.window is not None:
                            W = self.window
                            past_lo = max(0, L - (W - 1))
                            k_vis, v_vis = sconv_static_kv_norm_chunk_cuda(
                                k_all[sl], v_all[sl], wk2, wv2,
                                st[self.ks_sec], st[self.vs_sec],
                                st[self.k_name], st[self.v_name],
                                L, W, inv_kv, self.qk_clip, self.eps,
                            )
                            o_part = rel_sink_attn_chunk(
                                qh_all[sl], k_vis, v_vis, rh_all[sl], self.rel_proj, sink_all[sl],
                                pos, kv_start=past_lo, window=W, rel_extent=self.rel_extent,
                                q_start=L, gate=gate_all[sl], amax_out=o_amax,
                            )
                        else:
                            sconv_dynamic_kv_norm_chunk_cuda(
                                k_all[sl], ks_dyn_all[sl], v_all[sl], vs_dyn_all[sl],
                                self.ks_static, self.vs_static,
                                st[self.ks_sec], st[self.vs_sec],
                                st[self.k_name], st[self.v_name],
                                L, inv_kv, self.qk_clip, self.eps,
                            )
                            k_vis = st[self.k_name][:, :L + p.M]
                            v_vis = st[self.v_name][:, :L + p.M]
                            o_part = rel_sink_attn_chunk(
                                qh_all[sl], k_vis, v_vis, rh_all[sl], self.rel_proj, sink_all[sl],
                                pos, kv_start=0, window=0, rel_extent=self.rel_extent,
                                q_start=L, gate=gate_all[sl], amax_out=o_amax,
                            )
                        attn_outs.append(o_part)
                    o_cat = attn_outs[0] if n_parts == 1 else torch.cat(attn_outs, dim=0)
                    if o_amax is not None:
                        self.wo._pre_amax = o_amax
                    proj_out = o_p(o_cat)
                    w_pa = self.post_attn_conv_w.reshape(-1, self.taps_post)
                    inv_post = 1.0 / math.sqrt(self.taps_post + 1)
                    if n_parts == 1:
                        if self.defer_post_conv and (proj_out.shape[1] & 7) == 0:
                            return ("_sconv_add", proj_out, parts[0].state[self.as_sec], w_pa, inv_post)
                        return sconv_static_chunk_vec8_cuda(proj_out, parts[0].state[self.as_sec], w_pa, inv_post)
                    return torch.cat([
                        sconv_static_chunk_vec8_cuda(proj_out[p.sl], p.state[self.as_sec], w_pa, inv_post)
                        for p in parts
                    ], dim=0)

            # Hoist per-row Q / Rel normalization outside the multi-lane loop on SWA visits (0 pos dependency!)
            if n_parts > 1 and not self.is_global and q_all.is_cuda:
                qh_all = self._norm_q(q_all, None)
                rh_all = self._norm_rel(r_all, None)
            else:
                qh_all = rh_all = None
            attn_outs = []
            for p in parts:
                sl = p.sl if n_parts > 1 else slice(0, p.M)
                st = p.state
                csrc = p.d["csrc"][:p.M]
                pos = p.d["pos"][:p.M]
                sc = None if chunk else p.rb["scratch"]
                if self.is_global:
                    kc_raw = _sconv_dynamic_step(k_all[sl], ks_dyn_all[sl], st[self.ks_sec], self.ks_static, self.hk,
                                                 csrc, None if sc is None else sc[self.ks_sc], self.taps_kv,
                                                 write=ctx.write, update_in_place=chunk)
                    vc_raw = _sconv_dynamic_step(v_all[sl], vs_dyn_all[sl], st[self.vs_sec], self.vs_static, self.hk,
                                                 csrc, None if sc is None else sc[self.vs_sc], self.taps_kv,
                                                 write=ctx.write, update_in_place=chunk)
                else:
                    kc_raw = _sconv_static_step(k_all[sl], st[self.ks_sec], self.ks_w, csrc,
                                                None if sc is None else sc[self.ks_sc], self.taps_kv,
                                                write=ctx.write, update_in_place=chunk)
                    vc_raw = _sconv_static_step(v_all[sl], st[self.vs_sec], self.vs_w, csrc,
                                                None if sc is None else sc[self.vs_sc], self.taps_kv,
                                                write=ctx.write, update_in_place=chunk)
                qh = qh_all[sl] if qh_all is not None else self._norm_q(q_all[sl], pos)
                kh = _l2_clip(kc_raw.view(p.M, self.hk, self.D), self.qk_clip)
                vh = _norm_rms_fp32(vc_raw.view(p.M, self.hk, self.D), None, self.eps, out_dtype=kh.dtype)
                rh = rh_all[sl] if rh_all is not None else self._norm_rel(r_all[sl], pos)
                k_new = kh.transpose(0, 1)  # [Hk, M, D]
                v_new = vh.transpose(0, 1)

                if q_all.is_cuda and not chunk:
                    from tools.k_rel_sink_attn import class_of, rel_sink_attn_rows
                    if self.window is not None:
                        W = self.window
                        sc[self.bk_name][:, :p.M].copy_(k_new)
                        sc[self.bv_name][:, :p.M].copy_(v_new)
                        swa_bufs = p.rb.setdefault("attn_swa", {})
                        o_part = rel_sink_attn_rows(
                            qh, st[self.k_name], st[self.v_name], rh, self.rel_proj, sink_all[sl],
                            pos, p.d["ctl"][:p.M], p.d["anc"][:p.M], 1,
                            window=W, rel_extent=self.rel_extent,
                            k_blk=sc[self.bk_name], v_blk=sc[self.bv_name], bufs=swa_bufs,
                        )
                        if ctx.write and p.M == 1:
                            ring_slot = (p.d["slot"][:1] % W).long()
                            st[self.k_name].index_copy_(1, ring_slot, k_new[:, :1])
                            st[self.v_name].index_copy_(1, ring_slot, v_new[:, :1])
                    else:
                        slots = p.d["slot"][:p.M].long()
                        st[self.k_name].index_copy_(1, slots, k_new)
                        st[self.v_name].index_copy_(1, slots, v_new)
                        ns = p.cls["attn"] if getattr(p, "cls", None) else class_of(p.state.length + p.M, p.state.cap)
                        bufs = p.rb.setdefault("attn", {}).setdefault(ns, {})
                        o_part = rel_sink_attn_rows(
                            qh, st[self.k_name], st[self.v_name], rh, self.rel_proj, sink_all[sl],
                            pos, p.d["ctl"][:p.M], p.d["anc"][:p.M], ns,
                            window=0, rel_extent=self.rel_extent, bufs=bufs,
                        )
                elif q_all.is_cuda and chunk:
                    from tools.k_rel_sink_attn import rel_sink_attn_chunk
                    L = int(p.start)
                    if self.window is not None:
                        W = self.window
                        past_lo = max(0, L - (W - 1))
                        n_past = L - past_lo
                        if n_past > 0:
                            ring_idx = (torch.arange(past_lo, L, device=k_new.device) % W).long()
                            k_vis = torch.cat([st[self.k_name].index_select(1, ring_idx), k_new], dim=1)
                            v_vis = torch.cat([st[self.v_name].index_select(1, ring_idx), v_new], dim=1)
                        else:
                            k_vis, v_vis = k_new, v_new
                        o_part = rel_sink_attn_chunk(
                            qh, k_vis, v_vis, rh, self.rel_proj, sink_all[sl],
                            pos, kv_start=past_lo, window=W, rel_extent=self.rel_extent,
                        )
                        if p.M >= W:
                            ring_up = (torch.arange(L + p.M - W, L + p.M, device=k_new.device) % W).long()
                            st[self.k_name].index_copy_(1, ring_up, k_new[:, -W:])
                            st[self.v_name].index_copy_(1, ring_up, v_new[:, -W:])
                        else:
                            slots = (torch.arange(L, L + p.M, device=k_new.device) % W).long()
                            st[self.k_name].index_copy_(1, slots, k_new)
                            st[self.v_name].index_copy_(1, slots, v_new)
                    else:
                        slots = p.d["slot"][:p.M].long()
                        st[self.k_name].index_copy_(1, slots, k_new)
                        st[self.v_name].index_copy_(1, slots, v_new)
                        k_vis = st[self.k_name][:, :L + p.M]
                        v_vis = st[self.v_name][:, :L + p.M]
                        o_part = rel_sink_attn_chunk(
                            qh, k_vis, v_vis, rh, self.rel_proj, sink_all[sl],
                            pos, kv_start=0, window=0, rel_extent=self.rel_extent,
                        )
                else:
                    L = int(p.start)
                    if self.window is not None:
                        W = self.window
                        past_lo = max(0, L - (W - 1))
                        n_past = L - past_lo
                        if n_past > 0:
                            ring_idx = (torch.arange(past_lo, L, device=k_new.device) % W).long()
                            k_past = st[self.k_name].index_select(1, ring_idx)
                            v_past = st[self.v_name].index_select(1, ring_idx)
                            k_vis = torch.cat([k_past, k_new], dim=1)
                            v_vis = torch.cat([v_past, v_new], dim=1)
                            kv_pos = torch.cat([torch.arange(past_lo, L, device=pos.device, dtype=pos.dtype), pos])
                        else:
                            k_vis, v_vis, kv_pos = k_new, v_new, pos
                        if chunk or (ctx.write and p.M == 1):
                            if p.M >= W:
                                st[self.k_name].index_copy_(1, (torch.arange(L + p.M - W, L + p.M, device=k_new.device) % W).long(), k_new[:, -W:])
                                st[self.v_name].index_copy_(1, (torch.arange(L + p.M - W, L + p.M, device=k_new.device) % W).long(), v_new[:, -W:])
                            else:
                                slots = (torch.arange(L, L + p.M, device=k_new.device) % W).long()
                                st[self.k_name].index_copy_(1, slots, k_new)
                                st[self.v_name].index_copy_(1, slots, v_new)
                        else:
                            sc[self.bk_name][:, :p.M].copy_(k_new)
                            sc[self.bv_name][:, :p.M].copy_(v_new)
                    else:
                        slots = p.d["slot"][:p.M].long()
                        st[self.k_name].index_copy_(1, slots, k_new)
                        st[self.v_name].index_copy_(1, slots, v_new)
                        k_vis = st[self.k_name][:, :L + p.M]
                        v_vis = st[self.v_name][:, :L + p.M]
                        if chunk or p.M == 1:
                            kv_pos = torch.arange(L + p.M, device=pos.device, dtype=pos.dtype)
                        else:
                            kv_pos = torch.cat([torch.arange(L, device=pos.device, dtype=pos.dtype), pos])

                    if chunk or p.M == 1:
                        dist = pos[:, None] - kv_pos[None, :]
                        mask = (dist >= 0) if self.window is None else ((dist >= 0) & (dist < self.window))
                    else:
                        walk = p.state.block
                        paths = walk[2] if walk is not None else [list(range(i + 1)) for i in range(p.M)]
                        m_past = torch.ones((p.M, L if self.window is None else (L - max(0, L - (self.window - 1)))),
                                            dtype=torch.bool, device=pos.device)
                        if self.window is not None and m_past.shape[1] > 0:
                            past_p = torch.arange(max(0, L - (self.window - 1)), L, device=pos.device, dtype=pos.dtype)
                            d_p = pos[:, None] - past_p[None, :]
                            m_past = (d_p >= 0) & (d_p < self.window)
                        m_blk = torch.zeros((p.M, p.M), dtype=torch.bool, device=pos.device)
                        for r_idx, pa in enumerate(paths):
                            m_blk[r_idx, pa] = True
                        mask = torch.cat([m_past, m_blk], dim=1) if m_past.shape[1] > 0 else m_blk

                    o_part = self._attend(qh, k_vis, v_vis, rh, sink_all[sl], pos, kv_pos, mask_vis=mask)
                attn_outs.append(o_part)

            o_cat = attn_outs[0] if n_parts == 1 else torch.cat(attn_outs, dim=0)
            if o_cat.is_cuda and o_cat.dtype == torch.bfloat16 and gate_all.dtype == torch.bfloat16:
                from tools.k_nvfp4_moe import gate_mul_bf16_cuda
                o_cat = gate_mul_bf16_cuda(o_cat, gate_all)
            elif not o_cat.is_cuda and o_cat.shape[0] > 1:
                g_f = gate_all.float()
                o_cat = torch.cat([
                    (o_cat[i:i + 1].float() * torch.sigmoid(g_f[i:i + 1])).to(self.dtype)
                    for i in range(o_cat.shape[0])
                ], dim=0)
            else:
                o_cat = (o_cat.float() * torch.sigmoid(gate_all.float())).to(self.dtype)
            proj_out = o_p(o_cat)
            post_outs = []
            for p in parts:
                sl = p.sl if len(parts) > 1 else slice(0, p.M)
                sc = None if chunk else p.rb["scratch"]
                post_outs.append(_sconv_static_step(proj_out[sl], p.state[self.as_sec], self.post_attn_conv_w,
                                                    p.d["csrc"][:p.M], None if sc is None else sc[self.as_sc],
                                                    self.taps_post, write=ctx.write, update_in_place=chunk))
            return post_outs[0] if len(post_outs) == 1 else torch.cat(post_outs, dim=0)

        props = Props(True, "R", True)
        return [Step(self.name, f"{self.name}/{regime}", run, props, stateful=True, lanes="each",
                     launches=("qkv", "sconv", "rel_sink_attn", "o_proj", "post_attn_conv"),
                     scalars={"visit": self.visit.visit_idx, "global": self.is_global, "window": self.window})]


class Inkling2MoEOp(Op):
    """Stateful Inkling 2 MoE: fp32 sigmoid router + Softcapped SwiGLU NVFP4/MXFP8/BF16 experts + post_mlp_conv."""
    name = "inkling2.moe"
    stateful = True

    def __init__(self, visit: VisitSpec, cfg: Inkling2Config, W: dict, experts_bank: Any, formats=(),
                 dtype: torch.dtype = torch.bfloat16, defer_post_conv: bool = False):
        self.visit = visit
        self.cfg = cfg
        self.dtype = dtype
        self.formats = tuple(formats)
        self.defer_post_conv = bool(defer_post_conv)
        li = visit.phys_layer
        vi = visit.conv_slot
        mp = f"layers.{li}.mlp."
        self.gate_w = W[mp + "gate.weight"]
        self.gate_bias = W[mp + "gate.e_score_correction_bias"]
        self.bank = experts_bank
        self.post_mlp_conv_w = W[f"layers.{li}.post_mlp_convolution.conv1d.weight"]
        self.taps_post = cfg.conv_kernel_size
        self.ms_sec, self.ms_sc = f"ms.{vi}", f"msc.{vi}"

    def weights(self) -> dict:
        return {"gate": self.gate_w, "bias": self.gate_bias, "bank": self.bank, "post_mlp_conv": self.post_mlp_conv_w}

    def state(self, cap: int) -> StateDecl:
        Sp = self.taps_post - 1
        H = self.cfg.hidden_size
        return StateDecl(sections=(Section(self.ms_sec, (Sp, H), torch.float32),),
                         scratch=((self.ms_sc, (ROWS, H), torch.float32),))

    def columns(self) -> tuple:
        return ("csrc",)

    def column(self, name: str):
        if name == "csrc":
            return stage.Column("csrc", stage.INT32, self.taps_post - 1, _ConvSrc(self.taps_post))
        return None

    def commit_columns(self) -> list:
        return [("cols", self.taps_post - 1, _ConvCols(self.taps_post - 1))]

    def commit_step(self) -> Step:
        def run(cctx):
            sec = cctx.state[self.ms_sec]
            if sec.is_cuda:
                from tools.k_sm121_mma import commit_sconv1_cuda, is_sm12x_cuda
                if is_sm12x_cuda(sec.device):
                    commit_sconv1_cuda(sec, cctx.rb["scratch"][self.ms_sc], cctx.d["cols"])
                    return
            sec.copy_(torch.cat([sec, cctx.rb["scratch"][self.ms_sc]], 0).index_select(0, cctx.d["cols"]))
        return Step(self.name, f"{self.name}.commit", run, _R, stateful=True, lanes="each",
                    launches=("index_select",), scalars={"visit": self.visit.visit_idx})

    def _run_experts(self, x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and isinstance(self.bank, NVFP4MoEBank):
            from tools.k_nvfp4_moe import nvfp4_moe_forward
            return nvfp4_moe_forward(x, top_k_index, top_k_weights, self.bank,
                                     self.cfg.mlp_gate_softcap, self.cfg.mlp_up_softcap)
        if x.is_cuda and isinstance(self.bank, MXFP8MoEBank):
            from tools.k_mxfp8_moe import mxfp8_moe_forward
            return mxfp8_moe_forward(x, top_k_index, top_k_weights, self.bank,
                                     self.cfg.mlp_gate_softcap, self.cfg.mlp_up_softcap)
        E = self.bank.E
        g_cap, u_cap = self.cfg.mlp_gate_softcap, self.cfg.mlp_up_softcap
        out = torch.zeros_like(x, dtype=torch.float32)
        expert_mask = F.one_hot(top_k_index.long(), num_classes=E + 1).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for ex_t in expert_hit:
            ex = int(ex_t[0].item())
            if ex >= E:
                continue
            pos_k, tok_idx = torch.where(expert_mask[ex])
            w13_ex, w2_ex = (self.bank.dequant_expert(ex, dtype=x.dtype)
                             if hasattr(self.bank, "dequant_expert") else (self.bank.w13[ex], self.bank.w2[ex]))
            gu = _cpu_row_linear(x[tok_idx], w13_ex.to(x.dtype))
            if getattr(self.bank, "interleaved", False):
                gate, up = gu.unflatten(-1, (-1, 2)).unbind(-1)
            else:
                gate, up = gu.chunk(2, dim=-1)
            gf, uf = gate.float(), up.float()
            if not x.is_cuda and gf.shape[0] > 1:
                act = torch.cat([
                    ((torch.tanh(gf[r:r + 1] / g_cap) * g_cap) * torch.sigmoid(gf[r:r + 1])
                     * (torch.tanh(uf[r:r + 1] / u_cap) * u_cap)).to(x.dtype)
                    for r in range(gf.shape[0])
                ], dim=0)
            else:
                act = ((torch.tanh(gf / g_cap) * g_cap) * torch.sigmoid(gf)
                       * (torch.tanh(uf / u_cap) * u_cap)).to(x.dtype)
            down = _cpu_row_linear(act, w2_ex.to(x.dtype))
            out.index_add_(0, tok_idx, (down * top_k_weights[tok_idx, pos_k, None]).float())
        return out.to(x.dtype)

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        chunk = (regime == "chunk")

        def run(ctx, x):
            if x.is_cuda and x.shape[0] <= BLOCK_ROWS:
                logits = dev_rows(x, self.gate_w, f32=True)
            elif x.is_cuda and x.dtype == torch.bfloat16:
                gw_bf = self.__dict__.get("_gate_w_bf16")
                if gw_bf is None:
                    gw_bf = self.__dict__["_gate_w_bf16"] = (
                        self.gate_w if self.gate_w.dtype == torch.bfloat16 else self.gate_w.to(torch.bfloat16).contiguous()
                    )
                logits = F.linear(x, gw_bf).float()
            else:
                flat = x.float()
                logits = _cpu_row_linear(flat, self.gate_w.float())
            if (
                x.is_cuda
                and logits.shape[-1] == 128
                and self.cfg.num_experts_per_tok == 8
            ):
                from tools.k_sm121_mma import inkling2_route_post_topk8_cuda, is_sm12x_cuda
                if is_sm12x_cuda(x.device):
                    indices, weights = inkling2_route_post_topk8_cuda(logits, self.gate_bias, self.cfg.routed_scaling_factor)
                    moe_y = self._run_experts(x, indices, weights)
                    indices = None  # mark fused path done
                else:
                    indices = None
                    moe_y = None
            else:
                moe_y = None
            if moe_y is None:
                if not x.is_cuda and logits.shape[0] > 1:
                    scores = torch.cat([torch.sigmoid(logits[r:r + 1]) for r in range(logits.shape[0])], dim=0)
                else:
                    scores = torch.sigmoid(logits)
                indices = torch.topk(scores + self.gate_bias.float(), self.cfg.num_experts_per_tok, dim=-1, sorted=False).indices
                weights = scores.gather(1, indices)
                weights = (weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)) * self.cfg.routed_scaling_factor
                moe_y = self._run_experts(x, indices, weights)

            parts = ctx.parts
            if (
                len(parts) >= 1
                and moe_y.is_cuda
                and not chunk
                and self.taps_post == 4
                and moe_y.dtype == torch.bfloat16
            ):
                from tools.k_sm121_mma import is_sm12x_cuda, sconv_static_multi_cuda
                if is_sm12x_cuda(moe_y.device) and (len(parts) == 1 or len({p.d["csrc"].stride(0) for p in parts}) == 1):
                    dkey = tuple(
                        (
                            p.M,
                            p.state[self.ms_sec].data_ptr(),
                            p.rb["scratch"][self.ms_sc].data_ptr(),
                            p.d["csrc"].data_ptr(),
                        )
                        for p in parts
                    )
                    dev = moe_y.device

                    def _build_moe_desc():
                        lane_of_row_l, local_row_l, row_base_l = [], [], []
                        acc_m = 0
                        for bi, p in enumerate(parts):
                            for lr in range(p.M):
                                lane_of_row_l.append(bi)
                                local_row_l.append(lr)
                                row_base_l.append(acc_m)
                            acc_m += p.M
                        lane_m_l = [p.M for p in parts]
                        slab32 = torch.tensor(
                            lane_of_row_l + local_row_l + row_base_l + lane_m_l,
                            dtype=torch.int32, device=dev,
                        )
                        o1 = acc_m
                        o2 = o1 + acc_m
                        o3 = o2 + acc_m
                        slab64 = torch.tensor([
                            [p.state[self.ms_sec].data_ptr() for p in parts],
                            [p.rb["scratch"][self.ms_sc].data_ptr() for p in parts],
                            [p.d["csrc"].data_ptr() for p in parts],
                        ], dtype=torch.int64, device=dev)
                        return {
                            "_slab32": slab32,
                            "_slab64": slab64,
                            "sec": slab64[0],
                            "sc": slab64[1],
                            "csrc": slab64[2],
                            "lane_of_row": slab32[0:o1],
                            "local_row": slab32[o1:o2],
                            "row_base": slab32[o2:o3],
                            "lane_m": slab32[o3:],
                        }

                    desc = _get_multi_desc(self, "_multi_moe_cache", "_multi_moe_pinned", dkey, dev, _build_moe_desc)
                    w_pm = self.post_mlp_conv_w.reshape(-1, self.taps_post)
                    return sconv_static_multi_cuda(
                        moe_y, w_pm, desc["sec"], desc["sc"], desc["csrc"],
                        desc["lane_of_row"], desc["local_row"], desc["row_base"], desc["lane_m"],
                        1.0 / math.sqrt(self.taps_post + 1), write_flag=bool(ctx.write),
                    )
            if (
                chunk
                and moe_y.is_cuda
                and self.taps_post == 4
                and moe_y.dtype == torch.bfloat16
                and (moe_y.shape[1] & 7) == 0
            ):
                from tools.k_sm121_mma import is_sm12x_cuda, sconv_static_chunk_vec8_cuda
                if is_sm12x_cuda(moe_y.device):
                    w_pm = self.post_mlp_conv_w.reshape(-1, self.taps_post)
                    inv_post = 1.0 / math.sqrt(self.taps_post + 1)
                    if len(parts) == 1:
                        if self.defer_post_conv:
                            return ("_sconv_add", moe_y, parts[0].state[self.ms_sec], w_pm, inv_post)
                        return sconv_static_chunk_vec8_cuda(moe_y, parts[0].state[self.ms_sec], w_pm, inv_post)
                    return torch.cat([
                        sconv_static_chunk_vec8_cuda(moe_y[p.sl], p.state[self.ms_sec], w_pm, inv_post)
                        for p in parts
                    ], dim=0)
            outs = []
            for p in parts:
                sl = p.sl if len(parts) > 1 else slice(0, p.M)
                sc = None if chunk else p.rb["scratch"]
                outs.append(_sconv_static_step(moe_y[sl], p.state[self.ms_sec], self.post_mlp_conv_w,
                                               p.d["csrc"][:p.M], None if sc is None else sc[self.ms_sc],
                                               self.taps_post, write=ctx.write, update_in_place=chunk))
            return outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)

        return [Step(self.name, f"{self.name}/{regime}", run, _R, stateful=True, lanes="each",
                     launches=("router", "moe", "post_mlp_conv"), scalars={"visit": self.visit.visit_idx})]


def _msg_gate_dict(W: dict, li: int, kind: str) -> dict:
    p = f"layers.{li}.{kind}_message_gate."
    return {
        "down": W[p + "down_proj.weight"],
        "forget": W[p + "forget_gate_proj.weight"],
        "gain": W[p + "message_gate_proj.weight"],
    }


def describe(cfg: Inkling2Config, loaded: N.LoadedInkling2, device="cpu", max_len: int = 32768,
             dtype: torch.dtype = torch.bfloat16) -> Model:
    W = loaded.W
    use_cuda = str(device).startswith("cuda")
    raw_dense = (_S.get("INKLING2_DENSE_FP8") or "0").strip().lower()
    dense_mode = "0"
    if use_cuda and dtype == torch.bfloat16 and raw_dense not in ("0", "false", "off", ""):
        from tools.k_sm121_mma import is_sm12x_cuda
        if is_sm12x_cuda(device):
            dense_mode = raw_dense
    plain_fmt = Plain(rows=dev_rows, rows_max=BLOCK_ROWS, chunk="linear") if use_cuda else Plain(
        rows=host_rows, rows_max=BLOCK_ROWS, cast=True
    )
    formats = (
        (Nvfp4(), MXFP8Linear(), NVFP4PCFormat(), FP8PCFormat(), plain_fmt)
        if dense_mode != "0"
        else (Nvfp4(), MXFP8Linear(), plain_fmt)
    )
    cp_q = W.get("message_input.query")
    residual = ResidualAttnBlocks(
        eps=cfg.rms_norm_eps, normalize_values=cfg.attn_res_normalize_values, cross_pass_queries=cp_q, dtype=dtype,
        row_linear=dev_rows if use_cuda else None,
    )
    tap_ids = list(cfg.mtp_config["target_layer_ids"]) if cfg.mtp_config else []
    end_tap_key = cfg.num_layer_visits if (tap_ids and tap_ids[-1] == cfg.num_layer_visits) else None
    # SGLang `Inkling2CausalLLM._run_loop` captures `state.partial` BEFORE running visit `t` (`visit in layers_to_capture`).
    pre_taps = {t: t for t in tap_ids if t < cfg.num_layer_visits}

    visits = cfg.visit_schedule()
    sites: list[Site] = []
    pack_cache: dict = {}
    for v in visits:
        li = v.phys_layer
        p = f"layers.{li}."
        has_msg = (v.msg_slot is not None)
        attn_q = W.get(p + "attention_input.query") if li > 0 else None
        if v.is_global:
            norms = (W[p + "q_input_layernorm.weight"], W[p + "k_input_layernorm.weight"], W[p + "v_input_layernorm.weight"])
        else:
            norms = W[p + "input_layernorm.weight"]

        attn_gates = (_msg_gate_dict(W, li, "q"), _msg_gate_dict(W, li, "k"), _msg_gate_dict(W, li, "v")) if has_msg else None
        pre_ops = ()
        if v.visit_idx == 0 and cfg.vision_config is not None:
            pre_ops = (ImageRows(),)
        if v.visit_idx in pre_taps:
            pre_ops = pre_ops + (Tap(pre_taps[v.visit_idx], device_buf=bool(_S.get("INKLING2_GRAPHS", "1") == "1")),)

        attn_open = {
            "query": attn_q, "norms": norms,
            "msg_gates": attn_gates, "msg_slot": v.msg_slot, "msg_unbind": True,
            "save_prelude": v.save_prelude, "pass_reset": v.pass_reset, "keep_residual": True,
        }
        attn_close = {"seal_block": v.is_block_boundary, "cast_dtype": None}
        sites.append(Site(Inkling2AttnOp(v, cfg, W, formats=formats, dtype=dtype, pack_cache=pack_cache, dense_mode=dense_mode,
                                         defer_post_conv=use_cuda),
                          open=attn_open, close=attn_close, pre=pre_ops))

        mlp_gate = (_msg_gate_dict(W, li, "mlp"),) if has_msg else None
        mlp_open = {
            "query": W[p + "mlp_input.query"], "norms": W[p + "post_attention_layernorm.weight"],
            "msg_gates": mlp_gate, "msg_slot": v.msg_slot, "msg_unbind": False,
            "keep_residual": True,
        }
        mlp_close = {"seal_block": False, "cast_dtype": dtype}
        sites.append(Site(Inkling2MoEOp(v, cfg, W, loaded.experts[li], formats=formats, dtype=dtype,
                                        defer_post_conv=use_cuda),
                          open=mlp_open, close=mlp_close))

    embed_op = Inkling2EmbedOp(W["embed_tokens.weight"], W["embed_tokens.embed_norm.weight"], cfg.rms_norm_eps, dtype)
    lm_w = W["lm_head.weight"]
    if lm_w.shape[0] > cfg.unpadded_vocab_size:
        lm_w = lm_w[:cfg.unpadded_vocab_size].contiguous()
    if dense_mode == "nvfp4" and isinstance(lm_w, torch.Tensor) and lm_w.dtype == torch.bfloat16 and (lm_w.shape[1] % 128) == 0:
        lm_w = _NVFP4PCWeight.from_bf16(lm_w)
    elif dense_mode != "0" and isinstance(lm_w, torch.Tensor) and lm_w.dtype == torch.bfloat16 and (lm_w.shape[1] % 64) == 0:
        lm_w = _FP8PCWeight.from_bf16(lm_w, use_mma=(dense_mode != "w8a16"))
    head_op = Inkling2HeadOp(lm_w, cfg.final_logit_softcapping, formats=formats, end_tap_key=end_tap_key)
    end_kw = {"query": W["final_input.query"], "norm": W["norm.weight"]}
    return Model(
        embed=embed_op, residual=residual, sites=sites, head=head_op, pick=Pick(),
        vocab=cfg.unpadded_vocab_size, hidden=cfg.hidden_size, dtype=dtype,
        begin={}, end=end_kw, block_rows=BLOCK_ROWS, chunk_rows=CHUNK_ROWS, chunk_parts=8,
    )


CAPS = Capabilities(
    caches=True,
    side_slots=True,
    anchor_grid=CHUNK_ROWS,
    shadow=False,
    joint_verify=True,
    joint_plain=True,
    side_lane=False,
    conductor={"notes": False},
)

MODULES = (
    "engine/models/inkling2/arch.py",
    "engine/models/inkling2/config.py",
    "engine/models/inkling2/describe.py",
    "engine/models/inkling2/dflash2_head.py",
    "engine/models/inkling2/dspark_head.py",
    "engine/models/inkling2/knobs.py",
    "engine/models/inkling2/names.py",
    "engine/models/inkling2/spec.py",
    "engine/models/inkling2/tokenizer.py",
    "engine/models/inkling2/vision.py",
    "engine/methods/dspark_draft_only.py",
    "engine/methods/formats/base.py",
    "engine/methods/formats/bf16.py",
    "engine/methods/formats/mxfp8.py",
    "engine/methods/formats/nvfp4.py",
    "engine/methods/ops/base.py",
    "engine/methods/ops/embed.py",
    "engine/methods/ops/image_rows.py",
    "engine/methods/ops/pick.py",
    "engine/methods/ops/residual_attn_blocks.py",
    "engine/methods/ops/tap.py",
    "engine/methods/passes/plan.py",
    "engine/methods/passes/runtime.py",
    "engine/methods/passes/stage.py",
    "engine/methods/passes/state.py",
    "engine/methods/serving/build.py",
    "engine/methods/serving/serving.py",
    "tools/k_attn_res.py",
    "tools/k_mxfp8_moe.py",
    "tools/k_nvfp4_moe.py",
    "tools/k_rel_sink_attn.py",
    "tools/k_sconv_dyn.py",
    "tools/k_sm121_mma.py",
)


def manifest() -> Manifest:
    return Manifest(arch="inkling2", modules=MODULES)


def _vision_hooks(path: str, cfg: Inkling2Config, device: str):
    if cfg.vision_config is None:
        return (None, lambda p: None)
    from engine.models.inkling2.vision import serve_hooks
    return serve_hooks(path, cfg, device)


def _head_hook(srv):
    loaded = getattr(srv, "loaded", None)
    cfg = getattr(srv, "cfg", None)
    if loaded is None or cfg is None:
        from engine.methods.mtp_drafter import NoHead
        return None, NoHead()
    dflash_ckpt = (_S.get("INKLING2_DFLASH2_CKPT") or "").strip()
    if dflash_ckpt and os.path.isdir(dflash_ckpt):
        from engine.models.inkling2.dflash2_head import build_dflash2_head
        return build_dflash2_head(srv, cfg, loaded, dflash_ckpt)
    if not cfg.mtp_config or not loaded.mtp_W:
        from engine.methods.mtp_drafter import NoHead
        return None, NoHead()
    from engine.models.inkling2.dspark_head import build_dspark_head
    return build_dspark_head(srv, cfg, loaded)


def _profile_of(path: str) -> str:
    low = os.path.basename(os.path.abspath(path)).lower()
    if "mini" in low and "derisked" in low:
        return "inkling2-mini-derisked-nvfp4"
    if "mini" in low:
        return "inkling2-mini-nvfp4"
    if "small" in low and "mxfp8" in low:
        return "inkling2-small-mxfp8"
    return f"inkling2-{low}"


FAMILY = build.Family(
    label="Inkling-2",
    model_id="inkling-2",
    caps=CAPS,
    manifest=manifest,
    load=N.load,
    describe=describe,
    tokenizer=load_tokenizer,
    profile_of=_profile_of,
    prefill_tok_s=6200.0,
    graphs=lambda: _S.get("INKLING2_GRAPHS", "1") == "1",
    head=_head_hook,
    vision=_vision_hooks,
    weights_info={"format": "nvfp4+mxfp8+bf16", "kv_cache": "bf16 (40 SWA 1k-ring + 8 global)"},
)


def _inkling2_precapture(srv, drafter) -> None:
    """Warm NVFP4 bank scales, prefill kernels, and class-0 short-prompt/verify graphs once at boot."""
    rt = srv.fn
    if rt.device.type != "cuda" or srv.gc is None:
        return
    try:
        from tools.k_sm121_mma import _ensure_fi_swizzled_bank_scales, is_sm12x_cuda
        if is_sm12x_cuda(rt.device):
            seen: set[int] = set()
            for site in rt.model.sites:
                for op in getattr(site.op, "ops", (site.op,)):
                    bank = getattr(op, "bank", None)
                    if bank is not None and hasattr(bank, "w13_scale_2") and id(bank) not in seen:
                        seen.add(id(bank))
                        _ensure_fi_swizzled_bank_scales(bank)
    except Exception:  # noqa: BLE001
        pass
    # Warm prefill chunk kernels (FlashInfer group_gemm + SM121a FA2 + fused MsgGate) once on 256 tokens
    srv.restart()
    srv._ensure(256)
    rt.prompt(srv.st, [1] * 256, head="last")
    srv.restart()
    # Pre-capture class-0 decode (M=1), single-lane DFlash2 verify (M=8), and short-prompt buckets (16..64)
    srv._ensure(BLOCK_ROWS + 8)
    rt.decode(1, srv.st, key=srv._key(1), graphs=srv.gc)
    for b in (4, 5, 6, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64):
        if b <= BLOCK_ROWS:
            rt.verify([1] * b, list(range(-1, b - 1)), srv.st, key=srv._key(b), graphs=srv.gc)
    srv.restart()


def _make_fast_commit_fn(rt):
    """Build a 1-launch SM121a commit function replacing 96 per-visit commit steps per slot."""
    attn_ops = [s.op for s in rt.model.sites if isinstance(s.op, Inkling2AttnOp)]
    moe_ops = [s.op for s in rt.model.sites if isinstance(s.op, Inkling2MoEOp)]
    if not attn_ops or len(attn_ops) != len(moe_ops):
        return None
    a0 = attn_ops[0]
    S = a0.taps_kv - 1
    if S > 4 or a0.taps_post - 1 != S or any(a.taps_kv - 1 != S or a.taps_post - 1 != S for a in attn_ops):
        return None
    if any(m.taps_post - 1 != S for m in moe_ops):
        return None
    swa_ops = [a for a in attn_ops if a.window is not None]
    glb_ops = [a for a in attn_ops if a.window is None]
    if not swa_ops:
        return None
    W = int(swa_ops[0].window)
    Hk, D = int(a0.hk), int(a0.D)
    if (D & 7) != 0 or any(int(a.window) != W or int(a.hk) != Hk or int(a.D) != D for a in swa_ops):
        return None
    if any(int(a.hk) != Hk or int(a.D) != D for a in glb_ops):
        return None

    desc_cache: dict = {}
    stage_cache: dict = {}

    def fast_commit(st, path: list) -> bool:
        if st.block is None or rt.parked(st):
            return False
        tokens, parents, _paths, rbkey = st.block
        p_list = [int(r) for r in path]
        if p_list and (p_list[0] != 0 or any(parents[b] != a for a, b in zip(p_list, p_list[1:]))):
            raise ValueError(f"{p_list} is not a root path of the last block")
        n = len(p_list)
        if n == 0:
            return True
        moved = any(p_list[j] != j for j in range(n))
        if moved and n > 8:
            return False
        ks0 = st[a0.ks_sec]
        if not ks0.is_cuda:
            return False
        from tools.k_sm121_mma import commit_inkling2_all_cuda, is_sm12x_cuda
        if not is_sm12x_cuda(ks0.device):
            return False
        rb = rt._rb.get(rbkey)
        if rb is None or "scratch" not in rb:
            return False
        sc = rb["scratch"]
        if st[swa_ops[0].k_name].dtype != torch.bfloat16:
            return False

        dev = ks0.device
        ckey = (id(st), rbkey)
        desc = desc_cache.get(ckey)
        sig = (
            ks0.data_ptr(),
            sc[swa_ops[0].bk_name].data_ptr(),
            st[glb_ops[0].k_name].data_ptr() if glb_ops else 0,
            st[glb_ops[0].k_name].stride(0) if glb_ops else 0,
        )
        if desc is None or desc["sig"] != sig:
            i64 = lambda vals: torch.tensor(vals, dtype=torch.int64, device=dev)
            desc = {
                "sig": sig,
                "Ck": int(ks0.shape[1]),
                "H": int(st[a0.as_sec].shape[1]),
                "bk_rows": int(sc[swa_ops[0].bk_name].shape[1]),
                "ks": i64([st[a.ks_sec].data_ptr() for a in attn_ops]),
                "ksc": i64([sc[a.ks_sc].data_ptr() for a in attn_ops]),
                "vs": i64([st[a.vs_sec].data_ptr() for a in attn_ops]),
                "vsc": i64([sc[a.vs_sc].data_ptr() for a in attn_ops]),
                "as_": i64([st[a.as_sec].data_ptr() for a in attn_ops]),
                "asc": i64([sc[a.as_sc].data_ptr() for a in attn_ops]),
                "ms": i64([st[m.ms_sec].data_ptr() for m in moe_ops]),
                "msc": i64([sc[m.ms_sc].data_ptr() for m in moe_ops]),
                "kr": i64([st[a.k_name].data_ptr() for a in swa_ops]),
                "bk": i64([sc[a.bk_name].data_ptr() for a in swa_ops]),
                "vr": i64([st[a.v_name].data_ptr() for a in swa_ops]),
                "bv": i64([sc[a.bv_name].data_ptr() for a in swa_ops]),
                "gk": i64([st[a.k_name].data_ptr() for a in glb_ops]),
                "gv": i64([st[a.v_name].data_ptr() for a in glb_ops]),
                "gsh": i64([st[a.k_name].stride(0) for a in glb_ops]),
            }
            if len(desc_cache) >= 256:
                desc_cache.pop(next(iter(desc_cache)))
            desc_cache[ckey] = desc

        sb = stage_cache.get(n)
        if sb is None:
            tot = S + 3 * n
            hbuf = torch.zeros(tot, dtype=torch.int64, pin_memory=True)
            dbuf = torch.zeros(tot, dtype=torch.int64, device=dev)
            ev = torch.cuda.Event()
            ev.record()
            sb = stage_cache[n] = (hbuf, dbuf, ev)
        hbuf, dbuf, ev = sb
        ev.synchronize()
        L = int(st.length)
        cols_l = (list(range(S)) + [S + r for r in p_list])[-S:]
        hv = hbuf.numpy()
        hv[:S] = cols_l
        hv[S:S + n] = p_list
        hv[S + n:S + 2 * n] = [L + r for r in p_list]
        hv[S + 2 * n:S + 3 * n] = range(L, L + n)
        dbuf.copy_(hbuf, non_blocking=True)
        ev.record()
        commit_inkling2_all_cuda(
            desc["ks"], desc["ksc"], desc["vs"], desc["vsc"],
            desc["as_"], desc["asc"], desc["ms"], desc["msc"],
            desc["kr"], desc["bk"], desc["vr"], desc["bv"],
            desc["gk"], desc["gv"], desc["gsh"],
            dbuf[:S], dbuf[S:S + n], dbuf[S + n:S + 2 * n], dbuf[S + 2 * n:S + 3 * n],
            S, desc["Ck"], desc["H"], Hk, W, desc["bk_rows"], D, n, moved,
        )
        st.length += n
        return True

    return fast_commit


def serve(a, ctx):
    out = build.serve(a, ctx, FAMILY)
    eng = out.get("engine")
    rt = getattr(eng, "fn", None)
    if rt is not None and rt.device.type == "cuda" and FAMILY.graphs():
        rt._joint_graphs = True
        rt._joint_prefill = True
        rt._short_prompt_graphs = True
        rt._joint_policy = {
            "max_rows": BLOCK_ROWS,
            "shares": {2: 16, 3: 16, 4: 16, 5: 16, 6: 16, 7: 13, 8: 12},
        }
        rt._precapture_fn = _inkling2_precapture
        rt._fast_commit_fn = _make_fast_commit_fn(rt)
    if eng is not None and "dflash2" in getattr(eng, "heads", {}):
        out["serving"]["sampled_tree"] = "mixed"
    return out
