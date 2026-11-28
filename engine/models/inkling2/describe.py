"""Inkling 2 (`inkling2_loop` and `inkling2`) model description on TandemEngine ops/passes/serving."""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from engine.methods.formats.base import pick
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

BLOCK_ROWS = 32
CHUNK_ROWS = 4096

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


class Inkling2AttnOp(Op):
    """Stateful Inkling 2 causal/sliding attention with SConv, L2Clip, LogScale, RelPosBias, Sinks & Gate."""
    name = "inkling2.attn"
    stateful = True

    def __init__(self, visit: VisitSpec, cfg: Inkling2Config, W: dict, formats=(), dtype: torch.dtype = torch.bfloat16,
                 pack_cache: dict | None = None):
        self.visit = visit
        self.cfg = cfg
        self.dtype = dtype
        self.formats = tuple(formats)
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
        return None

    def commit_columns(self) -> list:
        return [("cols", self.taps_kv - 1, _ConvCols(self.taps_kv - 1))]

    def commit_step(self) -> Step:
        S_kv = self.taps_kv - 1

        def run(cctx):
            st, d, sc = cctx.state, cctx.d, cctx.rb["scratch"]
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
            attn_outs = []
            for p in parts:
                sl = p.sl if len(parts) > 1 else slice(0, p.M)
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
                qh = self._norm_q(q_all[sl], pos)
                kh = _l2_clip(kc_raw.view(p.M, self.hk, self.D), self.qk_clip)
                vh = _norm_rms_fp32(vc_raw.view(p.M, self.hk, self.D), None, self.eps, out_dtype=kh.dtype)
                rh = self._norm_rel(r_all[sl], pos)
                k_new = kh.transpose(0, 1)  # [Hk, M, D]
                v_new = vh.transpose(0, 1)

                if q_all.is_cuda and not chunk:
                    from tools.k_rel_sink_attn import class_of, rel_sink_attn_rows
                    if self.window is not None:
                        W = self.window
                        sc[self.bk_name][:, :p.M].copy_(k_new)
                        sc[self.bv_name][:, :p.M].copy_(v_new)
                        o_part = rel_sink_attn_rows(
                            qh, st[self.k_name], st[self.v_name], rh, self.rel_proj, sink_all[sl],
                            pos, p.d["ctl"][:p.M], p.d["anc"][:p.M], 1,
                            window=W, rel_extent=self.rel_extent,
                            k_blk=sc[self.bk_name], v_blk=sc[self.bv_name],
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
                g_sl = gate_all[sl]
                if o_part.is_cuda and o_part.dtype == torch.bfloat16 and g_sl.dtype == torch.bfloat16:
                    from tools.k_nvfp4_moe import gate_mul_bf16_cuda
                    o_part = gate_mul_bf16_cuda(o_part, g_sl)
                elif not o_part.is_cuda and o_part.shape[0] > 1:
                    g_f = g_sl.float()
                    o_part = torch.cat([
                        (o_part[i:i + 1].float() * torch.sigmoid(g_f[i:i + 1])).to(self.dtype)
                        for i in range(o_part.shape[0])
                    ], dim=0)
                else:
                    o_part = (o_part.float() * torch.sigmoid(g_sl.float())).to(self.dtype)
                attn_outs.append(o_part)

            o_cat = attn_outs[0] if len(attn_outs) == 1 else torch.cat(attn_outs, dim=0)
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
                 dtype: torch.dtype = torch.bfloat16):
        self.visit = visit
        self.cfg = cfg
        self.dtype = dtype
        self.formats = tuple(formats)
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
            else:
                flat = x.float()
                logits = _cpu_row_linear(flat, self.gate_w.float())
            if not x.is_cuda and logits.shape[0] > 1:
                scores = torch.cat([torch.sigmoid(logits[r:r + 1]) for r in range(logits.shape[0])], dim=0)
            else:
                scores = torch.sigmoid(logits)
            indices = torch.topk(scores + self.gate_bias.float(), self.cfg.num_experts_per_tok, dim=-1, sorted=False).indices
            weights = scores.gather(1, indices)
            weights = (weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)) * self.cfg.routed_scaling_factor
            moe_y = self._run_experts(x, indices, weights)

            parts = ctx.parts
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
    plain_fmt = Plain(rows=dev_rows, rows_max=BLOCK_ROWS, chunk="linear") if use_cuda else Plain(
        rows=host_rows, rows_max=BLOCK_ROWS, cast=True
    )
    formats = (Nvfp4(), MXFP8Linear(), plain_fmt)
    cp_q = W.get("message_input.query")
    residual = ResidualAttnBlocks(
        eps=cfg.rms_norm_eps, normalize_values=cfg.attn_res_normalize_values, cross_pass_queries=cp_q, dtype=dtype,
        row_linear=dev_rows if use_cuda else None,
    )
    tap_ids = list(cfg.mtp_config["target_layer_ids"]) if cfg.mtp_config else []
    end_tap_key = cfg.num_layer_visits if (tap_ids and tap_ids[-1] == cfg.num_layer_visits) else None
    pre_taps = {t + 1: t for t in tap_ids if t < cfg.num_layer_visits}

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
        sites.append(Site(Inkling2AttnOp(v, cfg, W, formats=formats, dtype=dtype, pack_cache=pack_cache),
                          open=attn_open, close=attn_close, pre=pre_ops))

        mlp_gate = (_msg_gate_dict(W, li, "mlp"),) if has_msg else None
        mlp_open = {
            "query": W[p + "mlp_input.query"], "norms": W[p + "post_attention_layernorm.weight"],
            "msg_gates": mlp_gate, "msg_slot": v.msg_slot, "msg_unbind": False,
            "keep_residual": True,
        }
        mlp_close = {"seal_block": False, "cast_dtype": dtype}
        sites.append(Site(Inkling2MoEOp(v, cfg, W, loaded.experts[li], formats=formats, dtype=dtype),
                          open=mlp_open, close=mlp_close))

    embed_op = Inkling2EmbedOp(W["embed_tokens.weight"], W["embed_tokens.embed_norm.weight"], cfg.rms_norm_eps, dtype)
    lm_w = W["lm_head.weight"]
    if lm_w.shape[0] > cfg.unpadded_vocab_size:
        lm_w = lm_w[:cfg.unpadded_vocab_size].contiguous()
    head_op = Inkling2HeadOp(lm_w, cfg.final_logit_softcapping, formats=formats, end_tap_key=end_tap_key)
    end_kw = {"query": W["final_input.query"], "norm": W["norm.weight"]}
    return Model(
        embed=embed_op, residual=residual, sites=sites, head=head_op, pick=Pick(),
        vocab=cfg.unpadded_vocab_size, hidden=cfg.hidden_size, dtype=dtype,
        begin={}, end=end_kw, block_rows=BLOCK_ROWS, chunk_rows=CHUNK_ROWS, chunk_parts=4,
    )


CAPS = Capabilities(
    caches=True,
    side_slots=True,
    anchor_grid=CHUNK_ROWS,
    joint_verify=True,
    joint_plain=True,
    side_lane=False,
)

MODULES = (
    "engine/models/inkling2/arch.py",
    "engine/models/inkling2/config.py",
    "engine/models/inkling2/describe.py",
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
    if loaded is None or cfg is None or not cfg.mtp_config or not loaded.mtp_W:
        from engine.methods.mtp_drafter import NoHead
        return None, NoHead()
    from engine.models.inkling2.dspark_head import build_dspark_head
    return build_dspark_head(srv, cfg, loaded)


def _profile_of(path: str) -> str:
    low = os.path.basename(os.path.abspath(path)).lower()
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
    graphs=lambda: _S.get("INKLING2_GRAPHS", "1") == "1",
    head=_head_hook,
    vision=_vision_hooks,
    weights_info={"format": "nvfp4+mxfp8+bf16", "kv_cache": "bf16 (40 SWA 1k-ring + 8 global)"},
)


def serve(a, ctx):
    return build.serve(a, ctx, FAMILY)
