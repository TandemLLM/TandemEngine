"""Built-in 1-layer QSA+MoE+HC Multi-Token Prediction (MTP) drafter for Qwen4-MoE.

Matches `sglang/srt/models/qwen4_exp_mtp.py` (`Qwen4ExpForCausalLMMTP`):
  - Input fusion over `(input_ids, hc_hidden_states [M, hc_count * hidden_size])`:
        e = fc_embedding(pre_fc_norm_embedding(embed_tokens[input_ids]))
        h = pre_fc_norm_hidden(hc_hidden_states)                 # (1+w) RMSNorm over full 8192
        fused = (e.unsqueeze(-2) + fc_hidden(h.view(..., hc, H))).reshape(..., hc * H)
  - 1 full QSA + MoE + Hyper-Connection decoder layer (`mtp.layers.0.*`)
  - `mtp.hyper_connection_mixer.*` -> target's `lm_head`
  - Implements the `MTPTreeDrafter` head protocol (`depth`, `reset`, `prime`, `capture_all`,
    `launch`, `read`, `views`, `resume`) cleanly on both CPU and CUDA.
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from engine.methods.formats.mxfp8 import MXFP8MoEBank, dequant_mxfp8_block32
from engine.methods.formats.nvfp4 import NVFP4MoEBank, dequant_nvfp4_block16
from engine.models.qwen4_moe.config import Qwen4MoeConfig
from engine.models.qwen4_moe.describe import (
    _apply_partial_rope,
    _build_rope_tables,
    _hc_w_f32,
    _pool_blocks_torch,
    _rms_plus_one,
)


class _HCSink:
    """Ring buffer recording pre-final-mixer 4-stream HC rows `[cap, hc * H]` for MTP drafting."""

    def __init__(self, cap: int, hc_hidden: int, device, dtype: torch.dtype):
        self.cap = int(cap)
        self.rows = torch.zeros((self.cap, int(hc_hidden)), dtype=dtype, device=device)
        self.hi = 0
        self.gen = 0

    def record(self, part, rows_h: torch.Tensor, chunk: bool = False) -> None:
        n = int(rows_h.shape[0])
        if n == 0:
            return
        slot_col = part.d.get("slot")
        if not chunk and slot_col is not None and slot_col.numel() >= n:
            idx = slot_col[:n].long() % self.cap
            self.rows.index_copy_(0, idx, rows_h)
            if not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
                self.hi = int(part.start) + n
            return
        a = int(part.start)
        if n > self.cap:
            rows_h = rows_h[n - self.cap:]
            a += n - self.cap
            n = self.cap
        r0 = a % self.cap
        if r0 + n <= self.cap:
            self.rows[r0:r0 + n].copy_(rows_h)
        else:
            first = self.cap - r0
            self.rows[r0:].copy_(rows_h[:first])
            self.rows[:n - first].copy_(rows_h[first:])
        self.hi = a + n

    def get_row(self, pos: int) -> torch.Tensor:
        return self.rows[int(pos) % self.cap:int(pos) % self.cap + 1]

    def get_range(self, a: int, b: int) -> torch.Tensor:
        n = int(b) - int(a)
        if n <= 0:
            return self.rows[:0]
        r0 = int(a) % self.cap
        if r0 + n <= self.cap:
            return self.rows[r0:r0 + n]
        return torch.cat((self.rows[r0:], self.rows[:n - (self.cap - r0)]), dim=0)

    def reset(self) -> None:
        self.hi = 0
        self.gen += 1


def _lin_eval(x: torch.Tensor, w) -> torch.Tensor:
    if torch.is_tensor(w):
        return F.linear(x, w if w.dtype == x.dtype else w.to(x.dtype))
    return F.linear(x, w.dequant(x.dtype))


class Qwen4MTPHead:
    """1-layer QSA+MoE+HC MTP drafter over `loaded.mtp` and `loaded.mtp_experts[0]`."""

    def __init__(self, srv, cfg: Qwen4MoeConfig, loaded, depth: int = 1, max_len: int | None = None):
        if not loaded.mtp or 0 not in loaded.mtp_experts:
            raise ValueError("checkpoint carries no packed MTP weights (`mtp.*`)")
        self.srv = srv
        self.cfg = cfg
        self.M = loaded.mtp
        self.bank = loaded.mtp_experts[0]
        self.embed = loaded.W["embed_tokens.weight"]
        self.lm_head = loaded.W["lm_head.weight"]
        self.device = self.embed.device
        self.dtype = self.embed.dtype
        self.depth = max(1, int(depth))
        self.max_width = self.depth + 1
        self.cap = int(max_len or getattr(srv, "max_len", 4096))
        self.captures = 0

        self.cos, self.sin, _ = _build_rope_tables(
            max(self.cap + 64, 4096), cfg.rotary_dim, cfg.rope_theta, self.device, self.dtype
        )
        # MTP layer KV & indexer key cache
        self.k_cache = torch.zeros((cfg.num_key_value_heads, self.cap, cfg.head_dim), dtype=self.dtype, device=self.device)
        self.v_cache = torch.zeros_like(self.k_cache)
        self.ik_cache = torch.zeros((self.cap, cfg.indexer_head_dim), dtype=self.dtype, device=self.device)
        self.st = type("Qwen4MTPState", (), {"length": 0})()
        self._fed = 0
        self._toks: list[list[int]] = []
        self._probs: list[list[float]] = []

        if srv is not None and getattr(srv, "st", None) is not None:
            srv.st.hc_sink = _HCSink(min(max(self.cap, 4096), 8448), cfg.hc_hidden_size, self.device, self.dtype)
            gc = getattr(srv, "gc", None)
            if gc is not None and hasattr(gc, "drop"):
                gc.drop()

    def reset(self) -> None:
        self.st.length = 0
        self._fed = 0
        if self.srv is not None and getattr(self.srv, "st", None) is not None:
            sink = getattr(self.srv.st, "hc_sink", None)
            if sink is not None:
                sink.reset()

    def views(self) -> list:
        return [("mtp.k", self.k_cache, 1), ("mtp.v", self.v_cache, 1), ("mtp.ik", self.ik_cache, 0)]

    def resume(self, n: int) -> None:
        self.st.length = int(n)
        self._fed = min(self._fed, int(n))

    def capture_all(self) -> None:
        pass

    def _hc_open(self, h: torch.Tensor, prefix: str):
        c, M = self.cfg, self.M
        n = _rms_plus_one(h, M[prefix + "hc_norm.weight"], c.rms_norm_eps, group_size=c.hidden_size)
        di = F.linear(n.float(), _hc_w_f32(M[prefix + "down_inject.weight"]))
        R = c.hc_lowrank
        a = F.silu(di[:, :R] / c.hc_count)
        u = F.linear(a, _hc_w_f32(M[prefix + "input_mix_weight_up.weight"]))
        x = (torch.sigmoid(u) * n.float()).view(h.shape[0], c.hc_count, c.hidden_size).mean(dim=1).to(self.dtype)
        return x, di

    def _hc_close(self, h: torch.Tensor, out: torch.Tensor, di: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        R = c.hc_lowrank
        inj = 2.0 * torch.sigmoid(di[:, R:R + c.hc_count] / c.hc_count)
        prod = (out.float().unsqueeze(1) * inj.unsqueeze(-1)).reshape(h.shape)
        return (h.float() + prod).to(self.dtype)

    def _fuse(self, tok_ids: torch.Tensor, hc_hidden: torch.Tensor) -> torch.Tensor:
        """Exact `Qwen4ExpForCausalLMMTP._fuse_residual_linear_shared`."""
        c, M = self.cfg, self.M
        e = self.embed.index_select(0, tok_ids.long())
        e = _lin_eval(_rms_plus_one(e, M["pre_fc_norm_embedding.weight"], c.rms_norm_eps), M["fc_embedding.weight"])
        h_n = _rms_plus_one(hc_hidden, M["pre_fc_norm_hidden.weight"], c.rms_norm_eps)
        enc = _lin_eval(h_n.view(-1, c.hc_count, c.hidden_size), M["fc_hidden.weight"])
        return (e.unsqueeze(-2) + enc).reshape(hc_hidden.shape).to(self.dtype)

    def _qsa_step(self, x: torch.Tensor, start_pos: int, write: bool) -> torch.Tensor:
        c, M = self.cfg, self.M
        sa = "layers.0.self_attn."
        T = int(x.shape[0])
        Hq, Hk, D, rep = c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.num_attention_heads // c.num_key_value_heads
        nhi, ihd, ratio, top_b = c.indexer_n_heads, c.indexer_head_dim, c.indexer_compress_ratio, c.indexer_budget // c.indexer_compress_ratio
        pos = torch.arange(start_pos, start_pos + T, device=self.device, dtype=torch.long)
        cos_r, sin_r = self.cos[pos], self.sin[pos]

        qkv = _lin_eval(x, M[sa + "qkv.weight"])
        iqk = _lin_eval(x, M[sa + "indexer.index_qk_proj.weight"])
        qg = qkv[:, :Hq * 2 * D].view(T, Hq, 2, D)
        q_raw, gate = qg[:, :, 0, :], qg[:, :, 1, :].reshape(T, Hq * D)
        k_raw = qkv[:, Hq * 2 * D:Hq * 2 * D + Hk * D].view(T, Hk, D)
        v_raw = qkv[:, Hq * 2 * D + Hk * D:].view(T, Hk, D)

        q = _apply_partial_rope(_rms_plus_one(q_raw, M[sa + "q_norm.weight"], c.rms_norm_eps), cos_r.unsqueeze(1), sin_r.unsqueeze(1))
        k = _apply_partial_rope(_rms_plus_one(k_raw, M[sa + "k_norm.weight"], c.rms_norm_eps), cos_r.unsqueeze(1), sin_r.unsqueeze(1))
        iq = _apply_partial_rope(
            _rms_plus_one(iqk[:, :nhi * ihd].view(T, nhi, ihd), M[sa + "indexer.q_layernorm.weight"], c.rms_norm_eps),
            cos_r.unsqueeze(1), sin_r.unsqueeze(1),
        )
        ik_raw = iqk[:, nhi * ihd:nhi * ihd + ihd]

        if write:
            self.k_cache[:, start_pos:start_pos + T, :].copy_(k.transpose(0, 1))
            self.v_cache[:, start_pos:start_pos + T, :].copy_(v_raw.transpose(0, 1))
            self.ik_cache[start_pos:start_pos + T, :].copy_(ik_raw)
            k_all = self.k_cache[:, :start_pos + T]
            v_all = self.v_cache[:, :start_pos + T]
            ik_all = self.ik_cache[:start_pos + T]
        else:
            k_all = torch.cat((self.k_cache[:, :start_pos], k.transpose(0, 1)), dim=1)
            v_all = torch.cat((self.v_cache[:, :start_pos], v_raw.transpose(0, 1)), dim=1)
            ik_all = torch.cat((self.ik_cache[:start_pos], ik_raw), dim=0)

        scale = D ** -0.5
        outs = []
        for m in range(T):
            vis = start_pos + m + 1
            nblk = vis // ratio
            if nblk <= top_b:
                sel = torch.arange(vis, device=self.device, dtype=torch.long)
            else:
                raw = ik_all[:nblk * ratio].view(nblk, ratio, ihd)
                starts_b = torch.arange(nblk, device=self.device, dtype=torch.long) * ratio
                pooled = _pool_blocks_torch(raw, M[sa + "indexer.k_layernorm.weight"], self.cos, self.sin, ratio, c.rms_norm_eps, starts_b)
                sc = torch.relu(iq[m].float() @ pooled.float().T).sum(dim=0) / math.sqrt(ihd)
                top = torch.sort(sc, descending=True, stable=True).indices[:top_b]
                blk = torch.sort(top).values
                sel = torch.cat((
                    (blk.unsqueeze(-1) * ratio + torch.arange(ratio, device=self.device, dtype=torch.long)).flatten(),
                    torch.arange(nblk * ratio, vis, device=self.device, dtype=torch.long),
                ), dim=0)
            km = k_all.index_select(1, sel).float().repeat_interleave(rep, dim=0)
            vm = v_all.index_select(1, sel).float().repeat_interleave(rep, dim=0)
            probs = torch.softmax(torch.einsum("hd,hnd->hn", q[m].float(), km) * scale, dim=-1)
            outs.append(torch.einsum("hn,hnd->hd", probs, vm).to(self.dtype))
        o = torch.stack(outs, dim=0).reshape(T, Hq * D)
        return _lin_eval((o * torch.sigmoid(gate)).to(self.dtype), M[sa + "o_proj.weight"])

    def _moe_step(self, x: torch.Tensor) -> torch.Tensor:
        c, M, bank = self.cfg, self.M, self.bank
        mp = "layers.0.mlp."
        logits = _lin_eval(x, M[mp + "gate.weight"])
        probs = F.softmax(logits.float(), dim=-1)
        wts, ids = torch.topk(probs, c.num_experts_per_tok, dim=-1)
        if c.norm_topk_prob:
            wts = wts / wts.sum(dim=-1, keepdim=True)
        wts = wts.to(logits.dtype).float()
        ids_i = ids.to(torch.int32)

        if x.is_cuda and isinstance(bank, NVFP4MoEBank):
            from tools.k_sm121_mma import is_sm12x_cuda, nvfp4_moe_sm121_decode
            if is_sm12x_cuda(x.device):
                routed = nvfp4_moe_sm121_decode(x.contiguous(), bank, ids_i, wts)
            else:
                routed = self._moe_cpu(x, ids_i, wts)
        elif x.is_cuda and isinstance(bank, MXFP8MoEBank):
            from tools.k_nvfp4_moe import _decode_ws
            from tools.k_sm121_mma import is_sm12x_cuda, mxfp8_moe_sm121_decode
            if is_sm12x_cuda(x.device):
                i_ex = int(bank.w13.shape[1]) // 2
                ws = _decode_ws(x.device, bank.E, x.shape[0] * int(ids_i.shape[1]), i_ex, x.shape[1])
                routed = mxfp8_moe_sm121_decode(
                    x.contiguous(), ids_i, wts, bank, ws[0], ws[1], ws[2], ws[3], ws[4],
                    gate_cap=0.0, up_cap=0.0,
                )
            else:
                routed = self._moe_cpu(x, ids_i, wts)
        else:
            routed = self._moe_cpu(x, ids_i, wts)

        gu = _lin_eval(x, M[mp + "shared_expert.gate_up.weight"])
        gs, us = gu.chunk(2, dim=-1)
        se = _lin_eval(F.silu(gs) * us, M[mp + "shared_expert.down_proj.weight"])
        sg = torch.sigmoid(_lin_eval(x, M[mp + "shared_expert_gate.weight"]))
        return (routed + sg * se).to(self.dtype)

    def _moe_cpu(self, x: torch.Tensor, ids: torch.Tensor, wts: torch.Tensor) -> torch.Tensor:
        bank = self.bank
        dt = x.dtype
        out = torch.zeros_like(x, dtype=torch.float32)
        for m in range(x.shape[0]):
            xm = x[m:m + 1]
            acc = torch.zeros((1, x.shape[1]), dtype=torch.float32, device=x.device)
            for j in range(ids.shape[1]):
                e = int(ids[m, j])
                w_sc = float(wts[m, j])
                if isinstance(bank, NVFP4MoEBank):
                    w13 = dequant_nvfp4_block16(bank.w13[e], bank.w13_scale[e], bank.w13_scale_2[e], out_dtype=dt)
                    w2 = dequant_nvfp4_block16(bank.w2[e], bank.w2_scale[e], bank.w2_scale_2[e], out_dtype=dt)
                    gu = F.linear(xm, w13)
                    g, u = (gu[:, 0::2], gu[:, 1::2]) if bank.interleaved else gu.chunk(2, dim=-1)
                elif isinstance(bank, MXFP8MoEBank):
                    w13 = dequant_mxfp8_block32(bank.w13[e], bank.w13_scale[e], out_dtype=dt)
                    w2 = dequant_mxfp8_block32(bank.w2[e], bank.w2_scale[e], out_dtype=dt)
                    g, u = F.linear(xm, w13).chunk(2, dim=-1)
                else:
                    g, u = F.linear(xm, bank.w13[e].to(dt)).chunk(2, dim=-1)
                    w2 = bank.w2[e].to(dt)
                ye = F.linear(F.silu(g) * u, w2)
                acc = acc + ye.float() * w_sc
            out[m:m + 1] = acc
        return out.to(dt)

    @torch.no_grad()
    def forward_step(self, tok_ids: torch.Tensor, hc_hidden: torch.Tensor, start_pos: int, write: bool = True):
        """Run 1 MTP pass: returns `(logits [T, vocab], next_hc_hidden [T, hc*H])`."""
        h = self._fuse(tok_ids, hc_hidden)
        xa, dia = self._hc_open(h, "layers.0.attn_hyper_connection.")
        ao = self._qsa_step(xa, start_pos, write=write)
        h = self._hc_close(h, ao, dia)
        xm, dim_ = self._hc_open(h, "layers.0.mlp_hyper_connection.")
        mo = self._moe_step(xm)
        h = self._hc_close(h, mo, dim_)
        # Final MTP hyper-connection mixer -> target lm_head
        xf, _ = self._hc_open(h, "hyper_connection_mixer.")
        logits = _lin_eval(xf, self.lm_head)
        return logits, h

    @torch.no_grad()
    def prime(self, rows, nexts: list[int]) -> None:
        n = len(nexts)
        if n == 0:
            return
        hc = self._resolve_hc(rows, self.st.length, n)
        if hc is not None:
            tok_t = torch.tensor(nexts, dtype=torch.long, device=self.device)
            self.forward_step(tok_t, hc, self.st.length, write=True)
        self.st.length += n
        self._fed = self.st.length

    def _resolve_hc(self, rows, start_pos: int, n: int) -> torch.Tensor | None:
        if torch.is_tensor(rows) and rows.shape[-1] == self.cfg.hc_hidden_size:
            return rows.reshape(-1, self.cfg.hc_hidden_size).to(device=self.device, dtype=self.dtype)
        sink = getattr(getattr(self.srv, "st", None), "hc_sink", None)
        if sink is not None and sink.hi >= start_pos + n:
            return sink.get_range(start_pos, start_pos + n)
        if torch.is_tensor(rows) and rows.shape[-1] == self.cfg.hidden_size:
            return rows.reshape(-1, self.cfg.hidden_size).repeat(1, self.cfg.hc_count).to(device=self.device, dtype=self.dtype)
        return None

    @torch.no_grad()
    def launch(self, rows, nexts: list[int]) -> None:
        n = len(nexts)
        hc = self._resolve_hc(rows, self.st.length, n)
        toks_out: list[list[int]] = []
        probs_out: list[list[float]] = []
        if hc is not None and n > 0:
            tok_t = torch.tensor(nexts, dtype=torch.long, device=self.device)
            logits, next_hc = self.forward_step(tok_t, hc, self.st.length, write=True)
            self.st.length += n
            self._fed = self.st.length
            cur_logits = logits[-1:]
            cur_hc = next_hc[-1:]
            pos = self.st.length
            for d in range(self.depth):
                probs = F.softmax(cur_logits.float(), dim=-1)
                top2_p, top2_i = torch.topk(probs[0], 2)
                t0, t1 = int(top2_i[0]), int(top2_i[1])
                p0, p1 = float(top2_p[0]), float(top2_p[1])
                toks_out.append([t0, t1])
                probs_out.append([p0, p1])
                if d + 1 < self.depth:
                    cur_logits, cur_hc = self.forward_step(
                        torch.tensor([t0], dtype=torch.long, device=self.device), cur_hc, pos, write=False
                    )
                    pos += 1
        else:
            self.st.length += n
        self._toks = toks_out
        self._probs = probs_out

    def read(self) -> tuple[list, list]:
        return self._toks, self._probs


def build_mtp_head(srv, cfg: Qwen4MoeConfig, loaded, depth: int = 1) -> tuple[str, Qwen4MTPHead]:
    return "mtp", Qwen4MTPHead(srv, cfg, loaded, depth=depth)
