"""`residual.attn_blocks`: Block Attention Residuals + optional cross-pass loop reset & message gating.

Implements the generic residual seam protocol (engine/methods/passes/plan.py):
  begin_step -> stream dict {"blocks", "partial", "saved_prelude", "pre_loop_blocks", "messages"}
  open_step  -> block attention residuals over [blocks, partial], optional cross-pass reset + message gate + input norm(s)
  close_step -> accumulates sublayer output (or seals incoming residual into blocks at block boundary)
  pre_step   -> runs pre-site op (image_rows / tap) on the stream's current partial residual
  end_step   -> final block attention residual + final RMSNorm -> [M, H]

All tensor ops are row-invariant (block_invariant=True, cut="R", chunk_equals_row=True), so Plan._run passes
the stream dictionary opaquely without edits to engine/methods/passes/*.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from engine.methods.ops.base import Props, Residual, Step, check_regime
from engine.methods.ops.registry import register

_R = Props(True, "R", True)


def _unweighted_rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if x.is_cuda:
        from tools.k_attn_res import rms_norm_row
        return rms_norm_row(x, None, eps, out_dtype=torch.float32)
    if x.shape[0] > 1 and x.dim() >= 2:
        return torch.cat([_unweighted_rms(x[i:i + 1], eps=eps) for i in range(x.shape[0])], dim=0)
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float,
              out_dtype: torch.dtype | None = None) -> torch.Tensor:
    dt = out_dtype or torch.float32
    if x.is_cuda:
        from tools.k_attn_res import rms_norm_row
        return rms_norm_row(x, weight, eps, out_dtype=dt)
    if x.shape[0] > 1 and x.dim() >= 2:
        return torch.cat([_rms_norm(x[i:i + 1], weight, eps, out_dtype=dt) for i in range(x.shape[0])], dim=0)
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight.float()
    return y if dt == torch.float32 else y.to(dt)


def _linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    if x.is_cuda or x.shape[0] <= 1:
        return F.linear(x, w)
    return torch.cat([F.linear(x[i:i + 1], w) for i in range(x.shape[0])], dim=0)


def block_attn_res(blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor,
                   normalize_values: bool = True, eps: float = 1e-6,
                   norms: tuple[torch.Tensor, ...] | None = None,
                   out_dtype: torch.dtype | None = None) -> tuple[torch.Tensor, ...]:
    """Depth-wise attention over [blocks..., partial] in fp32 (with optional fused trailing RMSNorm + cast)."""
    if not partial.is_cuda and partial.shape[0] > 1:
        rows = [
            torch.stack(
                block_attn_res([b[i:i + 1] for b in blocks], partial[i:i + 1], query,
                               normalize_values=normalize_values, eps=eps, norms=norms, out_dtype=out_dtype),
                dim=0,
            )
            for i in range(partial.shape[0])
        ]
        # rows[i] has shape [Q, 1, H] -> cat along row dim=1 -> [Q, M, H] -> unbind(0)
        return torch.cat(rows, dim=1).unbind(0)
    states = list(blocks) + [partial]
    q = query.float().view(-1, partial.shape[-1])
    Q = int(q.shape[0])
    H = int(partial.shape[-1])
    if partial.is_cuda and len(states) <= 12 and Q in (1, 3) and H <= 4096 and (out_dtype in (None, torch.float32, torch.bfloat16)):
        from tools.k_nvfp4_moe import attn_res_blocks_cuda
        ns = []
        if norms is not None:
            ns = list(norms) if isinstance(norms, tuple) else [norms]
        return attn_res_blocks_cuda(
            states, q, normalize_values=normalize_values, eps=eps, norms=ns,
            out_bf16=(out_dtype == torch.bfloat16),
        )
    stacked = torch.stack(states, dim=-2)
    if partial.is_cuda:
        from tools.k_attn_res import attn_res_row
        xs = attn_res_row(stacked, q, normalize_values=normalize_values, eps=eps).unbind(-2)
    else:
        vals = _unweighted_rms(stacked.float(), eps=eps) if normalize_values else stacked.float()
        logits = torch.matmul(vals, q.t()) * (stacked.shape[-1] ** -0.5)
        weights = F.softmax(logits.transpose(-1, -2), dim=-1)
        out = torch.matmul(weights, vals)
        xs = out.unbind(-2)
    if norms is not None:
        ns = norms if isinstance(norms, tuple) else (norms,)
        if len(ns) == 1:
            ns = ns * len(xs)
        return tuple(_rms_norm(xi, ni, eps, out_dtype=out_dtype or torch.float32) for xi, ni in zip(xs, ns))
    if out_dtype is not None and out_dtype != torch.float32:
        return tuple(xi.to(out_dtype) for xi in xs)
    return xs


def _message_gate(h: torch.Tensor, msg: torch.Tensor, gate: dict, eps: float, row_linear=None,
                  norm_w: torch.Tensor | None = None, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Rank-r cross-pass message mixing: (1 - tanh(forget)) * h + tanh(gain) * msg (optionally + RMSNorm)."""
    if not h.is_cuda and h.shape[0] > 1:
        return torch.cat([
            _message_gate(h[i:i + 1], msg[i:i + 1], gate, eps, norm_w=norm_w, out_dtype=out_dtype)
            for i in range(h.shape[0])
        ], dim=0)
    down_w = gate["down"]
    if h.is_cuda:
        fg_w = gate.get("_fg")
        if fg_w is None:
            fg_w = gate["_fg"] = torch.cat([gate["forget"], gate["gain"]], dim=0).contiguous()
        out_bf16 = (out_dtype == torch.bfloat16) if out_dtype is not None else False
        M, H = h.shape[0], h.shape[1]
        if (
            M <= 96
            and (H % 64) == 0
            and 512 <= H <= 4096
            and down_w.shape[0] == 64
            and h.dtype == torch.bfloat16
            and msg.dtype == torch.bfloat16
            and down_w.dtype == torch.bfloat16
            and fg_w.dtype == torch.bfloat16
        ):
            from tools.k_sm121_mma import (
                bf16_linear_splitk_multi_cuda,
                fused_lat_msg_mix_rms_rows_cuda,
                inv_rms_pair_cuda,
                is_sm12x_cuda,
            )
            if is_sm12x_cuda(h.device):
                dw_h = gate.get("_down_h")
                if dw_h is None:
                    dw_h = gate["_down_h"] = down_w[:, :H].contiguous()
                    dw_m = gate["_down_m"] = down_w[:, H:].contiguous()
                else:
                    dw_m = gate["_down_m"]
                inv_h, inv_m = inv_rms_pair_cuda(h, msg, eps=eps)
                lhm = bf16_linear_splitk_multi_cuda(h, dw_h, msg, dw_m)
                return fused_lat_msg_mix_rms_rows_cuda(
                    h, msg, lhm[0], lhm[1], inv_h, inv_m, fg_w,
                    norm_w=norm_w, eps=eps, out_bf16=out_bf16,
                )
        if (
            M > 96
            and (H & 7) == 0
            and H <= 4096
            and h.dtype == torch.bfloat16
            and msg.dtype == torch.bfloat16
            and down_w.dtype == torch.bfloat16
            and fg_w.dtype == torch.bfloat16
        ):
            from tools.k_sm121_mma import (
                fused_lat_msg_mix_rms_cuda,
                inv_rms_pair_cuda,
                is_sm12x_cuda,
                msg_mix_rms_fast_cuda,
            )
            if is_sm12x_cuda(h.device):
                dw_h = gate.get("_down_h")
                if dw_h is None:
                    dw_h = gate["_down_h"] = down_w[:, :H].contiguous()
                    dw_m = gate["_down_m"] = down_w[:, H:].contiguous()
                else:
                    dw_m = gate["_down_m"]
                inv_h, inv_m = inv_rms_pair_cuda(h, msg, eps=eps)
                lat = F.linear(h, dw_h) * inv_h + F.linear(msg, dw_m) * inv_m
                if lat.shape[1] == 64 and H <= 2560:
                    return fused_lat_msg_mix_rms_cuda(h, msg, lat, fg_w, norm_w=norm_w, eps=eps, out_bf16=out_bf16)
                fg = F.linear(lat, fg_w)
                return msg_mix_rms_fast_cuda(h, msg, fg, norm_w=norm_w, eps=eps, out_bf16=out_bf16)
        from tools.k_attn_res import rms_cat2
        from tools.k_nvfp4_moe import msg_mix_rms_cuda
        cat = rms_cat2(h, msg, eps=eps, out_dtype=down_w.dtype)
        use_row = M <= 96 and row_linear is not None
        if use_row:
            lat = row_linear(cat, down_w, f32=False)
            fg = row_linear(lat, fg_w, f32=False)
        else:
            lat = F.linear(cat, down_w)
            fg = F.linear(lat, fg_w)
        return msg_mix_rms_cuda(h, msg, fg, norm_w=norm_w, eps=eps, out_bf16=out_bf16)
    hf, mf = h.float(), msg.float()
    cat = torch.cat([_unweighted_rms(hf, eps=eps), _unweighted_rms(mf, eps=eps)], dim=-1)
    lat = _linear(cat.to(down_w.dtype), down_w).float()
    forget = torch.tanh(_linear(lat, gate["forget"].float()))
    gain = torch.tanh(_linear(lat, gate["gain"].float()))
    res = (1.0 - forget) * hf + gain * mf
    if norm_w is not None:
        res = _rms_norm(res, norm_w, eps, out_dtype=out_dtype)
    elif out_dtype is not None:
        res = res.to(out_dtype)
    return res


@register
class ResidualAttnBlocks(Residual):
    name = "residual.attn_blocks"

    def __init__(self, eps: float = 1e-6, normalize_values: bool = True, cross_pass_queries: torch.Tensor | None = None,
                 dtype: torch.dtype = torch.bfloat16, row_linear=None):
        self.eps = float(eps)
        self.normalize_values = bool(normalize_values)
        self.cross_pass_queries = cross_pass_queries
        self.dtype = dtype
        self.row_linear = row_linear

    def weights(self) -> dict:
        out = {}
        if self.cross_pass_queries is not None:
            out["cross_pass_queries"] = self.cross_pass_queries
        return out

    def bind(self, regime: str, device=None, rows: int | None = None) -> list:
        raise TypeError("ResidualAttnBlocks binds through begin_step / open_step / close_step / end_step")

    def begin_step(self, regime: str, device=None, **kw) -> Step:
        check_regime(regime)

        def run(ctx, emb):
            return {
                "blocks": [],
                "partial": emb,
                "saved_prelude": None,
                "pre_loop_blocks": 0,
                "messages": None,
            }
        return Step(self.name, f"{self.name}.begin/{regime}", run, _R, scalars={"eps": self.eps})

    def pre_step(self, regime: str, device=None, step=None, **kw) -> Step:
        check_regime(regime)

        def run(ctx, s):
            h = step(ctx, s["partial"])
            if h is s["partial"]:
                return s
            return {**s, "partial": h}
        return Step(self.name, f"{self.name}.pre/{regime}", run, step.props.weakest(_R),
                    launches=step.launches, subs=(step,))

    def open_step(self, regime: str, device=None, *, query: torch.Tensor | None = None,
                  norms: tuple[torch.Tensor, ...] | torch.Tensor | None = None,
                  msg_gates: tuple[dict, ...] | dict | None = None, msg_slot: int | None = None,
                  msg_unbind: bool = False, save_prelude: bool = False, pass_reset: bool = False,
                  keep_residual: bool = True) -> Step:
        check_regime(regime)
        eps = self.eps
        norm_vals = self.normalize_values
        cp_q = self.cross_pass_queries
        out_dt = self.dtype
        row_linear = self.row_linear

        def run(ctx, s):
            blocks = s["blocks"]
            partial = s["partial"]
            saved_prelude = s["saved_prelude"]
            pre_loop_blocks = s["pre_loop_blocks"]
            messages = s["messages"]

            if save_prelude:
                saved_prelude = (list(blocks), partial)
                pre_loop_blocks = len(blocks)
            if pass_reset:
                if saved_prelude is None or cp_q is None:
                    raise RuntimeError("pass_reset requires a saved_prelude and cross_pass_queries")
                prev_blocks = blocks[pre_loop_blocks + 1:]
                prev_states = torch.stack(list(prev_blocks) + [partial], dim=-2).float()
                prev_vals = _unweighted_rms(prev_states, eps=eps) if norm_vals else prev_states
                L_loop, _, H = cp_q.shape
                q_flat = cp_q.float().reshape(-1, H)
                if not prev_vals.is_cuda and prev_vals.shape[0] > 1:
                    msg_rows = []
                    for i in range(prev_vals.shape[0]):
                        lg_i = torch.matmul(prev_vals[i:i + 1], q_flat.t()) * (H ** -0.5)
                        w_i = F.softmax(lg_i.transpose(-1, -2), dim=-1)
                        msg_rows.append(torch.matmul(w_i, prev_vals[i:i + 1]).view(1, L_loop, 4, H))
                    messages = torch.cat(msg_rows, dim=0).to(out_dt).permute(1, 2, 0, 3).contiguous()
                elif prev_vals.is_cuda and prev_vals.shape[0] <= 96:
                    from tools.k_attn_res import attn_res_row
                    messages = attn_res_row(prev_vals, q_flat, normalize_values=False, eps=eps).view(
                        partial.shape[0], L_loop, 4, H
                    ).to(out_dt).permute(1, 2, 0, 3).contiguous()
                else:
                    logits = torch.matmul(prev_vals, q_flat.t()) * (H ** -0.5)
                    weights = F.softmax(logits.transpose(-1, -2), dim=-1)
                    if (
                        prev_vals.is_cuda
                        and out_dt == torch.bfloat16
                        and (H & 7) == 0
                        and prev_vals.shape[1] <= 8
                        and weights.shape[1] <= 64
                    ):
                        from tools.k_sm121_mma import is_sm12x_cuda, pass_reset_messages_chunk_cuda
                        if is_sm12x_cuda(prev_vals.device):
                            messages = pass_reset_messages_chunk_cuda(prev_vals, weights, L_loop)
                        else:
                            messages = torch.matmul(weights, prev_vals).view(partial.shape[0], L_loop, 4, H).to(out_dt).permute(1, 2, 0, 3).contiguous()
                    else:
                        # Store slot-major [L_loop, 4, M, H] contiguous so every msg slice is zero-copy contiguous!
                        messages = torch.matmul(weights, prev_vals).view(partial.shape[0], L_loop, 4, H).to(out_dt).permute(1, 2, 0, 3).contiguous()
                blocks, partial = list(saved_prelude[0]), saved_prelude[1]

            s_next = {
                "blocks": blocks,
                "partial": partial,
                "saved_prelude": saved_prelude,
                "pre_loop_blocks": pre_loop_blocks,
                "messages": messages,
            }
            carry = partial if keep_residual else None
            has_msg = (messages is not None and msg_gates is not None and msg_slot is not None)
            ns = ((norms if isinstance(norms, tuple) else (norms,)) if norms is not None else None)

            if not has_msg:
                if query is None:
                    if norms is not None:
                        x_out = tuple(_rms_norm(partial, ni, eps, out_dtype=out_dt) for ni in ns)
                        x_out = x_out[0] if len(x_out) == 1 else x_out
                    else:
                        x_out = partial if partial.dtype == out_dt else partial.to(out_dt)
                else:
                    xs = block_attn_res(blocks, partial, query, normalize_values=norm_vals, eps=eps,
                                        norms=norms, out_dtype=out_dt)
                    x_out = xs[0] if len(xs) == 1 else xs
                return x_out, carry, s_next

            if query is None:
                xs = (partial if partial.dtype == out_dt else partial.to(out_dt),)
            else:
                xs = block_attn_res(
                    blocks, partial, query, normalize_values=norm_vals, eps=eps,
                    out_dtype=out_dt,
                )

            slot_msgs = messages[msg_slot].unbind(0)
            gates = msg_gates if isinstance(msg_gates, tuple) else (msg_gates,)
            if msg_unbind:
                q_msg, k_msg, v_msg, _ = slot_msgs
                h_base = xs[0] if len(xs) == 1 else None
                n_tup = ((ns * 3) if (ns is not None and len(ns) == 1) else (ns or (None, None, None)))
                # Fast packed QKV path when h_base is shared across q/k/v (all 24 SWA loop visits!)
                if (
                    h_base is not None
                    and h_base.is_cuda
                    and h_base.shape[0] <= 96
                    and h_base.dtype == torch.bfloat16
                    and q_msg.dtype == torch.bfloat16
                    and (h_base.shape[1] % 64) == 0
                    and 512 <= h_base.shape[1] <= 4096
                    and gates[0]["down"].shape[0] == 64
                    and gates[0]["down"].dtype == torch.bfloat16
                ):
                    from tools.k_sm121_mma import (
                        bf16_linear_mma_rows_cuda,
                        bf16_linear_splitk_multi_cuda,
                        fused_lat_msg_mix_rms_rows_qkv_cuda,
                        inv_rms_quad_cuda,
                        is_sm12x_cuda,
                    )
                    if is_sm12x_cuda(h_base.device):
                        H_dim = h_base.shape[1]
                        out_bf16 = (out_dt == torch.bfloat16)
                        dw_h_qkv = gates[0].get("_dw_h_qkv")
                        if dw_h_qkv is None:
                            for g in gates:
                                if "_fg" not in g:
                                    g["_fg"] = torch.cat([g["forget"], g["gain"]], dim=0).contiguous()
                                if "_down_h" not in g:
                                    g["_down_h"] = g["down"][:, :H_dim].contiguous()
                                    g["_down_m"] = g["down"][:, H_dim:].contiguous()
                            dw_h_qkv = gates[0]["_dw_h_qkv"] = torch.cat([g["_down_h"] for g in gates], dim=0).contiguous()
                        ih, iq, ik, iv = inv_rms_quad_cuda(h_base, q_msg, k_msg, v_msg, eps=eps)
                        lh_qkv = bf16_linear_mma_rows_cuda(h_base, dw_h_qkv, f32=False)
                        lm_qkv = bf16_linear_splitk_multi_cuda(
                            q_msg, gates[0]["_down_m"], k_msg, gates[1]["_down_m"], v_msg, gates[2]["_down_m"]
                        )
                        x_out = fused_lat_msg_mix_rms_rows_qkv_cuda(
                            h_base, q_msg, k_msg, v_msg, lh_qkv, lm_qkv, ih, iq, ik, iv,
                            gates[0]["_fg"], gates[1]["_fg"], gates[2]["_fg"],
                            norm_w=n_tup, eps=eps, out_bf16=out_bf16,
                        )
                        return x_out, carry, s_next
                if (
                    h_base is not None
                    and h_base.is_cuda
                    and h_base.shape[0] > 96
                    and h_base.dtype == torch.bfloat16
                    and q_msg.dtype == torch.bfloat16
                    and (h_base.shape[1] & 7) == 0
                    and h_base.shape[1] <= 2560
                    and gates[0]["down"].shape[0] == 64
                    and gates[0]["down"].dtype == torch.bfloat16
                ):
                    from tools.k_sm121_mma import (
                        fused_lat_msg_mix_rms_cuda,
                        inv_rms_quad_cuda,
                        is_sm12x_cuda,
                    )
                    if is_sm12x_cuda(h_base.device):
                        H_dim = h_base.shape[1]
                        out_bf16 = (out_dt == torch.bfloat16)
                        dw_h_qkv = gates[0].get("_dw_h_qkv")
                        if dw_h_qkv is None:
                            for g in gates:
                                if "_fg" not in g:
                                    g["_fg"] = torch.cat([g["forget"], g["gain"]], dim=0).contiguous()
                                if "_down_h" not in g:
                                    g["_down_h"] = g["down"][:, :H_dim].contiguous()
                                    g["_down_m"] = g["down"][:, H_dim:].contiguous()
                            dw_h_qkv = gates[0]["_dw_h_qkv"] = torch.cat([g["_down_h"] for g in gates], dim=0).contiguous()
                        ih, iq, ik, iv = inv_rms_quad_cuda(h_base, q_msg, k_msg, v_msg, eps=eps)
                        lh_q, lh_k, lh_v = F.linear(h_base, dw_h_qkv).chunk(3, dim=-1)
                        lat_q = lh_q * ih + F.linear(q_msg, gates[0]["_down_m"]) * iq
                        lat_k = lh_k * ih + F.linear(k_msg, gates[1]["_down_m"]) * ik
                        lat_v = lh_v * ih + F.linear(v_msg, gates[2]["_down_m"]) * iv
                        x_out = (
                            fused_lat_msg_mix_rms_cuda(h_base, q_msg, lat_q, gates[0]["_fg"], norm_w=n_tup[0], eps=eps, out_bf16=out_bf16),
                            fused_lat_msg_mix_rms_cuda(h_base, k_msg, lat_k, gates[1]["_fg"], norm_w=n_tup[1], eps=eps, out_bf16=out_bf16),
                            fused_lat_msg_mix_rms_cuda(h_base, v_msg, lat_v, gates[2]["_fg"], norm_w=n_tup[2], eps=eps, out_bf16=out_bf16),
                        )
                        return x_out, carry, s_next
                hx = (h_base, h_base, h_base) if h_base is not None else xs
                x_out = (
                    _message_gate(hx[0], q_msg, gates[0], eps, row_linear=row_linear, norm_w=n_tup[0], out_dtype=out_dt),
                    _message_gate(hx[1], k_msg, gates[1], eps, row_linear=row_linear, norm_w=n_tup[1], out_dtype=out_dt),
                    _message_gate(hx[2], v_msg, gates[2], eps, row_linear=row_linear, norm_w=n_tup[2], out_dtype=out_dt),
                )
            else:
                mlp_msg = slot_msgs[3]
                n0 = ns[0] if ns is not None else None
                x_out = _message_gate(xs[0], mlp_msg, gates[0], eps, row_linear=row_linear, norm_w=n0, out_dtype=out_dt)
            return x_out, carry, s_next

        n_q = 0 if query is None else (1 if query.dim() == 1 else int(query.shape[0]))
        return Step(self.name, f"{self.name}.open/{regime}", run, _R,
                    launches=("block_attn_res",),
                    scalars={"queries": n_q, "save_prelude": save_prelude, "pass_reset": pass_reset,
                             "msg_slot": msg_slot, "msg_unbind": msg_unbind})

    def close_step(self, regime: str, device=None, *, seal_block: bool = False,
                   cast_dtype: torch.dtype | None = None, absorb=None, next_norm=None) -> Step:
        check_regime(regime)
        if absorb is not None:
            raise ValueError("ResidualAttnBlocks does not absorb linear projections")

        def run(ctx, s, y, carry):
            blocks = list(s["blocks"])
            if isinstance(y, tuple) and len(y) == 5 and y[0] == "_sconv_add":
                _, raw_y, sec, w_conv, inv_scale = y
                from tools.k_sm121_mma import sconv_static_chunk_vec8_add_cuda
                if seal_block:
                    blocks.append(carry)
                    partial = sconv_static_chunk_vec8_add_cuda(
                        raw_y, sec, w_conv, inv_scale, None, out_bf16=(cast_dtype == torch.bfloat16)
                    )
                else:
                    partial = sconv_static_chunk_vec8_add_cuda(
                        raw_y, sec, w_conv, inv_scale, carry, out_bf16=(cast_dtype == torch.bfloat16)
                    )
                return {**s, "blocks": blocks, "partial": partial}
            if seal_block:
                blocks.append(carry)
                if y.is_cuda and cast_dtype in (None, torch.bfloat16, torch.float32):
                    from tools.k_nvfp4_moe import residual_add_cuda
                    partial = residual_add_cuda(None, y, out_bf16=(cast_dtype == torch.bfloat16))
                else:
                    partial = y.float()
                    if cast_dtype is not None:
                        partial = partial.to(cast_dtype)
            elif y.is_cuda and cast_dtype in (None, torch.bfloat16, torch.float32):
                from tools.k_nvfp4_moe import residual_add_cuda
                partial = residual_add_cuda(carry, y, out_bf16=(cast_dtype == torch.bfloat16))
            else:
                yf = y.float()
                partial = yf if carry is None else carry.float() + yf
                if cast_dtype is not None:
                    partial = partial.to(cast_dtype)
            return {**s, "blocks": blocks, "partial": partial}

        return Step(self.name, f"{self.name}.close/{regime}", run, _R, launches=("residual_close",),
                    scalars={"seal_block": seal_block, "cast": str(cast_dtype)})

    def end_step(self, regime: str, device=None, *, query: torch.Tensor | None = None,
                 norm: torch.Tensor | None = None) -> Step:
        check_regime(regime)
        eps = self.eps
        norm_vals = self.normalize_values
        out_dt = self.dtype

        def run(ctx, s):
            if query is not None:
                return block_attn_res(s["blocks"], s["partial"], query, normalize_values=norm_vals, eps=eps,
                                      norms=norm, out_dtype=out_dt)[0]
            h = s["partial"]
            if norm is not None:
                return _rms_norm(h, norm, eps, out_dtype=out_dt)
            return h if h.dtype == out_dt else h.to(out_dt)

        return Step(self.name, f"{self.name}.end/{regime}", run, _R, launches=("final_attn_res",),
                    scalars={"has_query": query is not None, "has_norm": norm is not None})


__all__ = ["ResidualAttnBlocks", "block_attn_res"]
