"""MiniCPM-o 5.5 hybrid GDN + gated GQA + 256E EXL3 MoE trunk engine on CUDA.

Subclasses `FlashNextEngine` directly (1 residual stream, zero-centered `1+w` trunk RMSNorm,
plain `w` GDN gated RMSNorm, dense GQA via `minicpm_o.kernels`, EXL3 `kb=25`/`kb=35` MoE +
`kb=6` dense, canonical BF16 `lm_head.weight` or optional EXL3 head, Canvas 3D M-RoPE +
interleaved multimodal vision/audio spans, and post-final-norm hidden capture for TTS/duplex).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from engine.models.flashnext.engine import (  # noqa: F401
    CAPTURE_ROWS, DENSE_MAX, GDN_MULTI, JOINT_MOE_GROUP,
    CommitGraph, DecodeGraph, FlashNextEngine, VerifyGraph,
)
from engine.models.minicpm_o import kernels as AK
from engine.models.minicpm_o.load import SplitGroup


class MiniCPMOEngine(FlashNextEngine):
    moe_group_rows = 32
    pack_knobs = False
    route_knobs = False
    kv_fp8_knob = "MINICPMO_KV_FP8"

    def __init__(self, cfg, W: dict, banks: dict, device: str = "cuda", max_len: int = 8192):
        super().__init__(cfg, W, {}, banks, device=device, max_len=max_len)
        self._zd: dict[int, torch.Tensor] = {}
        lh = W.get("lm_head.weight")
        self._lm_head_is_dense = isinstance(lh, torch.Tensor)
        self._lm_head_is_fp16 = self._lm_head_is_dense and lh.dtype == torch.float16
        self._lm_head_t = lh.t() if self._lm_head_is_dense else None

    def build_pool(self, st, layers=None) -> None:
        if self.cfg.has_indexer:
            super().build_pool(st, layers)

    def reset(self, st) -> None:
        super().reset(st)
        st.delta = 0
        st.mm = None

    def _rows_buffers(self, M: int, key=None) -> dict:
        rb = super()._rows_buffers(M, key)
        if self._lm_head_is_dense and not self._lm_head_is_fp16 and "logits_bf16" not in rb:
            rb["logits_bf16"] = torch.empty(
                M, self.cfg.vocab_size, dtype=self.dtype, device=self.device
            )
        if "last_hidden" not in rb:
            rb["last_hidden"] = torch.empty(
                M, self.cfg.hidden_size, dtype=self.dtype, device=self.device
            )
        return rb

    def norm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.cfg.rms_norm_eps)
        return (y * (1.0 + w.float())).to(x.dtype)

    def layer(self, h: torch.Tensor, li: int, st, positions) -> torch.Tensor:
        p = self.pre(li)
        n = self.norm(h, self.w(p + "input_layernorm.weight"))
        out = self.gdn(n, li, st) if self.cfg.is_linear(li) else self.attention(n, li, st, positions)
        h = h + out
        n = self.norm(h, self.w(p + "post_attention_layernorm.weight"))
        return h + self.moe(n, li)

    def lin(self, x, w):
        if isinstance(w, SplitGroup):
            return torch.cat([super(MiniCPMOEngine, self).lin(x, b) for b in w.blocks], dim=-1)
        if isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16 and w.dim() == 2:
            return F.linear(x.to(w.dtype), w)
        return super().lin(x, w)

    def _image_rows(self, e: torch.Tensor, st, L0: int) -> torch.Tensor:
        """Splice both vision and audio span embeddings (honoring `Span.offset`) into `e`."""
        mm, T = st.mm, e.shape[0]
        for s in mm.spans:
            a, b = max(s.start, L0), min(s.start + s.n, L0 + T)
            if a < b:
                off = getattr(s, "offset", 0)
                emb = mm.embeds(s.image)
                e[a - L0:b - L0] = emb[off + (a - s.start):off + (b - s.start)].to(e.dtype)
        return e

    def _lm_head_into(self, n: torch.Tensor, out_fp32: torch.Tensor,
                      buf_bf16: torch.Tensor | None = None) -> torch.Tensor:
        from tools import fn_kernels as K
        if self._lm_head_is_fp16:
            K.gemv(n.to(self.dtype).contiguous(), self.W["lm_head.weight"], out=out_fp32)
            return out_fp32
        if self._lm_head_is_dense:
            n2 = n.to(self.dtype).contiguous()
            if buf_bf16 is not None and buf_bf16.shape == out_fp32.shape:
                torch.mm(n2, self._lm_head_t, out=buf_bf16)
                out_fp32.copy_(buf_bf16)
            else:
                out_fp32.copy_(torch.mm(n2, self._lm_head_t).float())
            return out_fp32
        if DENSE_MAX:
            K.dense(n, self.W["lm_head.weight"], out=out_fp32)
        else:
            from tools.exl3_linear import exl3_matmul
            exl3_matmul(n, self.W["lm_head.weight"], out=out_fp32)
        return out_fp32

    def final(self, n: torch.Tensor) -> torch.Tensor:
        if self._lm_head_is_fp16 and n.shape[0] <= 32:
            from tools import fn_kernels as K
            return K.gemv(n.to(self.dtype).contiguous(), self.W["lm_head.weight"])
        if self._lm_head_is_dense:
            w = self.W["lm_head.weight"]
            return F.linear(n.to(w.dtype), w).float()
        return self.lin(n, self.W["lm_head.weight"]).float()

    def lm_head_slice(self, n: torch.Tensor, start: int, end: int) -> torch.Tensor:
        """Compute fp32 logits only for vocab slice `[start, end)` from post-final-norm hidden."""
        if self._lm_head_is_dense:
            w = self.W["lm_head.weight"][start:end]
            return F.linear(n.to(w.dtype), w).float()
        return self.final(n)[..., start:end]

    def _zero(self, M: int) -> torch.Tensor:
        z = self._zd.get(M)
        if z is None:
            z = self._zd[M] = torch.zeros(M, 1, dtype=torch.float32, device=self.device)
        return z

    def qsa_class(self, last: int) -> int:
        return AK.class_of(last + 1, self.max_len)

    def _site_norm(self, li: int):
        if li >= self.cfg.num_hidden_layers:
            return self.W["norm.weight"]
        return self.W[self.pre(li) + "input_layernorm.weight"]

    def trunk(self, h, tokens, st, positions, step: bool = False, pre: bool = False):
        from tools import fn_kernels as K
        c = self.cfg
        H, eps = c.hidden_size, c.rms_norm_eps
        M = h.shape[0]
        zd = self._zero(M)
        n = K.hc_norm(h, self._site_norm(0), H, eps)
        for li in range(c.num_hidden_layers):
            p = self.pre(li)
            if c.is_linear(li):
                out = self._gdn1(n, li, st) if step else (self._gdn_pre(n, li, st) if pre else self.gdn(n, li, st))
            else:
                out = self._attn1(n, li, st) if step else (self._attn_pre(n, li, st) if pre else
                                                            self.attention(n, li, st, positions))
            h, n = K.inject_norm(h, out, zd, 0, self.W[p + "post_attention_layernorm.weight"], 1, eps)
            nxt = self._site_norm(li + 1)
            if pre:
                h, n = K.inject_norm(h, self._moe_pre(n, li), zd, 0, nxt, 1, eps)
            elif M <= self.MOE_ROWS:
                yd, ids, wts = self.moe_parts(n, li)
                if step and not self._write:
                    self.rec[("ids", li)] = ids
                h, n = K.combine_inject_norm(h, yd, ids, wts, zd, 0, nxt, 1, eps)
            else:
                h, n = K.inject_norm(h, self.moe(n, li), zd, 0, nxt, 1, eps)
        self.stack = n
        return n

    def stage(self, token: int, st) -> None:
        rb = self._rows_buffers(1)
        rb["copied"].synchronize()
        h, L = rb["h"], st.length
        h["tok"].numpy()[0] = token
        h["pos"].numpy()[0] = L + st.delta
        h["slot"].numpy()[0] = L
        h["anc"].numpy()[0, 0] = L
        self._stage_qsa(h, L, 0, np.array([L]), h["anc"].numpy(), 1, st.delta)
        rb["dbuf"].copy_(rb["hbuf"], non_blocking=True)
        rb["copied"].record()

    def rows_step(self, st, M: int, write: bool = False, cls: int = 0) -> torch.Tensor:
        rb = self._rows_buffers(M)
        self._cur, self._write, self._cls = rb, write, cls
        self.rec = {}
        h = self.W["embed_tokens.weight"].index_select(0, rb["d"]["tok"])
        n = self.trunk(h, None, st, None, step=True)
        rb["last_hidden"].copy_(n)
        self._lm_head_into(n, rb["logits"], rb.get("logits_bf16"))
        torch.argmax(rb["logits"], dim=-1, out=rb["next"])
        rb["next_h"].copy_(rb["next"], non_blocking=True)
        if self.fold:
            self._pend_of(st)[1].zero_()
        self.rec["stack"] = rb["last_hidden"]
        return rb["logits"]

    def verify_multi(self, items: list) -> list:
        from tools import fn_kernels as K
        c = self.cfg
        H, eps = c.hidden_size, c.rms_norm_eps
        cx = []
        for j, (tokens, parents, st) in enumerate(items):
            M = len(tokens)
            depth = [0] * M
            for i, p in enumerate(parents):
                depth[i] = 0 if p < 0 else depth[p] + 1
            self.stage_rows(tokens, parents, st, key=("joint", j, M))
            cx.append({
                "st": st, "M": M, "cls": self.qsa_class(st.length + max(depth)),
                "block": self._block, "rb": self._rows_buffers(M, ("joint", j, M)),
                "rec": {}, "slots": self._ctl_slots,
            })
        cuts = [0]
        for x in cx:
            cuts.append(cuts[-1] + x["M"])
        rows = [slice(cuts[j], cuts[j + 1]) for j in range(len(cx))]
        total = cuts[-1]

        def use(x):
            self._cur, self._write, self._cls, self.rec = x["rb"], False, x["cls"], x["rec"]

        zd = self._zero(total)
        h = torch.cat([self.W["embed_tokens.weight"].index_select(0, x["rb"]["d"]["tok"]) for x in cx])
        n = K.hc_norm(h, self._site_norm(0), H, eps)
        for li in range(c.num_hidden_layers):
            p = self.pre(li)
            if c.is_linear(li):
                a = p + "linear_attn."
                qkvz, ab = self.lin(n, self.W[a + "qkvz"]), K.gemv_bf16(n, self.W[a + "ab"])
                g = self._gdn_multi(cx, rows, qkvz, ab, li, use) if GDN_MULTI else None
                if g is None:
                    parts = []
                    for j, x in enumerate(cx):
                        use(x)
                        parts.append(self._gdn1_core(qkvz[rows[j]], ab[rows[j]], li, x["st"]))
                    g = torch.cat(parts)
                out = self.lin(g, self.W[a + "out_proj.weight"])
            else:
                a = p + "self_attn."
                qkv = self.lin(n, self.W[a + "qkv"])
                parts = []
                for j, x in enumerate(cx):
                    use(x)
                    parts.append(self._attn1_core(qkv[rows[j]], None, li, x["st"]))
                out = self.lin(torch.cat(parts), self.W[a + "o_proj.weight"])
            h, n = K.inject_norm(h, out, zd, 0, self.W[p + "post_attention_layernorm.weight"], 1, eps)
            nxt = self._site_norm(li + 1)
            if total <= self.MOE_ROWS:
                grp, K.MOE_GROUP = K.MOE_GROUP, K.MOE_GROUP or JOINT_MOE_GROUP
                try:
                    yd, ids, wts = self.moe_parts(n, li)
                finally:
                    K.MOE_GROUP = grp
                for j, x in enumerate(cx):
                    x["rec"][("ids", li)] = ids[rows[j]]
                h, n = K.combine_inject_norm(h, yd, ids, wts, zd, 0, nxt, 1, eps)
            else:
                h, n = K.inject_norm(h, self.moe(n, li), zd, 0, nxt, 1, eps)
        self._gdn_multi_end()
        logits = self.final(n)
        out = []
        for j, x in enumerate(cx):
            rb = x["rb"]
            rb["last_hidden"][:x["M"]].copy_(n[rows[j]])
            rb["logits"][:x["M"]].copy_(logits[rows[j]])
            torch.argmax(rb["logits"][:x["M"]], dim=-1, out=rb["next"][:x["M"]])
            x["rec"]["stack"] = rb["last_hidden"][:x["M"]]
            self._joint[id(x["st"])] = (x["block"], x["rec"], x["cls"])
            out.append((rb["logits"][:x["M"]], rb["next"][:x["M"]], rb["last_hidden"][:x["M"]]))
        self._applied([x["st"] for x in cx])
        return out

    def _attn1_core(self, qkv, iqk, li, st):
        from tools import fn_kernels as K
        c, d = self.cfg, self._cur["d"]
        p = self.pre(li) + "self_attn."
        kc, vc, _, kidx = self._kv_targets(st, li, qkv.shape[0])
        q = K.attn_prep(
            qkv, None, d["pos"], self.W[p + "q_norm.weight"], self.W[p + "k_norm.weight"],
            self.rope_cos, self.rope_sin, kc, vc, None, c.num_attention_heads,
            c.num_key_value_heads, 0, c.rms_norm_eps, slot=d["slot"] if kidx is None else kidx,
        )
        if kidx is not None:
            self._kv_code(st, li, kc, vc, None, kidx, d["slot"])
        o = AK.attn_rows(
            q, st.k[li], st.v[li], d["actl"], d["anc"], self._cls, bufs=self._cur["attn"],
            ks=st.ks.get(li), vs=st.vs.get(li),
        )
        return K.gate_mul(o, qkv, c.head_dim)

    def _attn_pre(self, x, li, st):
        from tools import fn_kernels as K
        c, P = self.cfg, self._pre
        p = self.pre(li) + "self_attn."
        L = st.length
        D, Hq, Hk = c.head_dim, c.num_attention_heads, c.num_key_value_heads
        qkv = self.lin(x, self.W[p + "qkv"])
        if li in st.ks:
            from tools.kv_fp8 import kv_dequant
            T = x.shape[0]
            kt = torch.empty(Hk, T, D, dtype=self.dtype, device=x.device)
            vt = torch.empty_like(kt)
            idx = torch.arange(T, dtype=torch.int64, device=x.device)
            q = K.attn_prep(
                qkv, None, P["rpos"], self.W[p + "q_norm.weight"], self.W[p + "k_norm.weight"],
                P["cos"], P["sin"], kt, vt, None, Hq, Hk, 0, c.rms_norm_eps, slot=idx,
            )
            self._kv_code(st, li, kt, vt, None, idx, P["pos"])
            del kt, vt
            o = AK.prompt_attention(
                q, kv_dequant(st.k[li][:, :L + T], st.ks[li][:, :L + T]),
                kv_dequant(st.v[li][:, :L + T], st.vs[li][:, :L + T]), L,
            )
        else:
            q = K.attn_prep(
                qkv, None, P["rpos"], self.W[p + "q_norm.weight"], self.W[p + "k_norm.weight"],
                P["cos"], P["sin"], st.k[li], st.v[li], None, Hq, Hk, 0, c.rms_norm_eps, slot=P["pos"],
            )
            o = AK.prompt_attention(q, st.k[li], st.v[li], L)
        y = K.gate_mul(o, qkv, D)
        return self.lin(y, self.W[p + "o_proj.weight"])

    @torch.no_grad()
    def append_with_hidden(self, ids: torch.Tensor, st, *,
                           mm=None, need_logits: bool = True,
                           keep_all_hidden: bool = False) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Append token rows (with optional transient `mm` spans) onto `st` and return
        `(last_logits_or_None, post_final_norm_hidden [T, H] or [1, H])`."""
        prev_mm = st.mm
        if mm is not None:
            st.mm = mm
        try:
            self.settle(st)
            if ids.ndim == 1:
                ids_t = ids.to(self.device, dtype=torch.long)
            else:
                ids_t = ids.reshape(-1).to(self.device, dtype=torch.long)
            logits = self.prefill(ids_t, st, keep_stack=keep_all_hidden)
            hidden = self.stack if keep_all_hidden else self.stack[-1:]
            return (logits if need_logits else None), hidden.detach().clone()
        finally:
            st.mm = prev_mm
