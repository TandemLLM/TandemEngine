"""`attn.gqa`: full causal attention with grouped KV heads (ENG-498, R27; design 3.3, D52).

    AttnGQA(layer, qkv, out, heads, kv_heads, head_dim, q_norm, k_norm, cos, sin, eps, group, kv_fp8=False,
            staging=None, pos_col="pos", slot_col="slot", bufs_key=None, dtype=bf16, gate=None)

`gate`: the Qwen line's output gate, a `linear` of the site's input to [heads * head_dim]; the attention's output is
multiplied by its sigmoid before the output projection (element-wise; off a device a row at a time, as a CPU's
vector math may round a value by where it sits in the vector).

The kernels are the family's group, handed in (D52; the groups of LFM2.5, Flint and Ornith are one pattern whose bits
R37 compares before any merge):

    group.prep(qkv, pos, slot, qw, kw, cos, sin, kc, vc, hq, hk, eps) -> q   query heads normed and rotated; key heads
                                         the same and value heads as they are, into the caches at `slot`
    group.rows(q, kc, vc, ctl, anc, cls, bufs=, out=[, ks=, vs=])           a block's rows: each row's visible keys
                                         (`ctl`) and its ancestors in the block (`anc`), split partials combined in
                                         order: one program a row and KV head (block-invariant, R)
    group.class_of(rows, cap)            the call's attention class (programs a row spreads over; never a row's bits)
    group.chunk(qh, k, v) -> o | None    the library's fused attention with the KV heads as they are, None where the
                                         device refuses it; a chunk then takes SDPA on the heads repeated, with the
                                         lower-right causal mask (G: its bits depend on the chunk's rows)
    group.quant, group.dequant_cat       an e4m3 cache's coding (default tools/kv_fp8 `kv_quant2`, `kv_dequant_cat`)

Its steps: q|k|v once over every lane's rows (a `linear`); the core a lane at a time on its own rows and caches; the
output projection once. With `kv_fp8` the rows' K and V go through `staging` (fixed rows a graph holds: `kst`, `vst`
[kv heads, 33, head_dim], `kix` their row index) and are coded into the cache at their slots; a chunk attends to its
own rows as computed and to the cached ones decoded, then codes its rows.

State: views "k.<layer>", "v.<layer>" [kv heads, rows, head_dim] (bf16, or uint8 codes), with `kv_fp8` their scales
"ks.<layer>", "vs.<layer>" [kv heads, rows] fp32, in that order.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from engine.methods.ops.base import ROWS, Op, Props, Section, StateDecl, Step, View, check_regime, composite
from engine.methods.ops.registry import register


@register
class AttnGQA(Op):
    name = "attn.gqa"
    stateful = True

    def __init__(self, layer: int, qkv, out, heads: int, kv_heads: int, head_dim: int, q_norm, k_norm, cos, sin,
                 eps: float, group, kv_fp8: bool = False, staging=None, pos_col: str = "pos", slot_col: str = "slot",
                 bufs_key=None, dtype=torch.bfloat16, gate=None, window: int | None = None):
        if heads % kv_heads:
            raise ValueError(f"{heads} query heads over {kv_heads} KV heads")
        if kv_fp8 and staging is None:
            raise ValueError("an e4m3 cache needs its staging rows")
        if window is not None and int(window) <= 0:
            raise ValueError(f"window must be positive, got {window}")
        self.layer, self.qkv, self.out = int(layer), qkv, out
        self.hq, self.hk, self.D, self.eps = int(heads), int(kv_heads), int(head_dim), eps
        self.qw, self.kw, self.cos, self.sin, self.G = q_norm, k_norm, cos, sin, group
        self.fp8, self.staging, self.pos_col, self.slot_col = bool(kv_fp8), staging, pos_col, slot_col
        self.bufs_key, self.dtype, self.gate = bufs_key, dtype, gate
        self.window = None if window is None else int(window)
        li = self.layer
        self.k, self.v, self.ks, self.vs = f"k.{li}", f"v.{li}", f"ks.{li}", f"vs.{li}"
        self.wpos, self.bk, self.bv = f"wpos.{li}", f"bk.{li}", f"bv.{li}"
        self.cls_key = "attn"

    def weights(self) -> dict:
        out = {"q_norm": self.qw, "k_norm": self.kw}
        out.update({f"qkv.{k}": v for k, v in self.qkv.weights().items()})
        out.update({f"out.{k}": v for k, v in self.out.weights().items()})
        if self.gate is not None:
            out.update({f"gate.{k}": v for k, v in self.gate.weights().items()})
        return out

    def _gate_step(self, regime, device, rows):
        """o [R, heads * head_dim] times sigmoid(gate(n)), or None without a gate."""
        if self.gate is None:
            return None
        g_s = self.gate.bind(regime, device, rows)[0]

        def run(ctx, n, o):
            g = g_s(ctx, n)
            if o.is_cuda:
                return o * torch.sigmoid(g)
            return torch.cat([o[i:i + 1] * torch.sigmoid(g[i:i + 1]) for i in range(o.shape[0])])
        return Step(self.name, f"{self.name}.gate/{regime}", run, g_s.props, launches=g_s.launches + ("sigmoid_mul",),
                    subs=(g_s,))

    def state(self, cap: int) -> StateDecl:
        dt = torch.uint8 if self.fp8 else self.dtype
        if self.window is not None:
            W = self.window
            secs = (Section(self.k, (self.hk, W, self.D), dt),
                    Section(self.v, (self.hk, W, self.D), dt),
                    Section(self.wpos, (W,), torch.int64))
            scratch = ((self.bk, (self.hk, ROWS, self.D), dt),
                       (self.bv, (self.hk, ROWS, self.D), dt))
            return StateDecl(sections=secs, scratch=scratch)
        views = (View(self.k, (self.hk, ROWS, self.D), dt), View(self.v, (self.hk, ROWS, self.D), dt))
        if self.fp8:
            views += (View(self.ks, (self.hk, ROWS), torch.float32), View(self.vs, (self.hk, ROWS), torch.float32))
        return StateDecl(views=views)

    def columns(self) -> tuple:
        return (self.pos_col, self.slot_col, "ctl", "anc")

    def column(self, name: str):
        """The ancestors' width is the group's kernel's (`group.anc`, the rows a block's path holds)."""
        if name != "anc" or not hasattr(self.G, "anc"):
            return None
        from engine.methods.passes import stage
        return stage.Column("anc", stage.INT32, int(self.G.anc), stage.anc_fill, partial=True, rows_only=True)

    def ctx_class(self, rows: int, cap: int) -> int:
        return self.G.class_of(rows, cap)

    def commit_step(self) -> Step:
        """A moved path's cache rows to their positions (K, V and, with an e4m3 cache, their scales); a path that is
        the block's first rows is in place already. For windowed rings, copy accepted path from scratch into ring."""
        if self.window is not None:
            W = self.window

            def run_win(cctx):
                st, d = cctx.state, cctx.d
                idx = d["idx"]
                dst = d["dst"] % W
                sc = cctx.rb["scratch"]
                st[self.k].index_copy_(1, dst, sc[self.bk].index_select(1, idx))
                st[self.v].index_copy_(1, dst, sc[self.bv].index_select(1, idx))
                st[self.wpos].index_copy_(0, dst, d["dst"])
            return Step(self.name, f"{self.name}.commit", run_win, Props(True, "R", True), stateful=True,
                        lanes="each", launches=("index_copy",),
                        scalars={"layer": self.layer, "kv_fp8": self.fp8, "window": W})
        names = (self.k, self.v) + ((self.ks, self.vs) if self.fp8 else ())

        def run(cctx):
            if not cctx.moved:
                return
            st, d = cctx.state, cctx.d
            for name in names:
                t = st[name]
                t.index_copy_(1, d["dst"], t.index_select(1, d["src"]))
        return Step(self.name, f"{self.name}.commit", run, Props(True, "R", True), stateful=True, lanes="each",
                    launches=("index_copy",), scalars={"layer": self.layer, "kv_fp8": self.fp8})

    def _quant(self):
        q = getattr(self.G, "quant", None)
        if q is None:
            from tools import kv_fp8
            q = kv_fp8.kv_quant2
        return q

    def _dequant_cat(self):
        q = getattr(self.G, "dequant_cat", None)
        if q is None:
            from tools import kv_fp8
            q = kv_fp8.kv_dequant_cat
        return q

    # ------------------------------------------------------------------ rows: a decode step, a block, a joint pass
    def _core(self, ctx, qkv, o):
        G, Hq, Hk, eps = self.G, self.hq, self.hk, self.eps
        for p in ctx.parts:
            d, st, r = p.d, p.state, p.sl
            ns = p.cls.get(self.cls_key) if getattr(p, "cls", None) else None
            if ns is None:
                ns = G.class_of(st.length + p.M, st.cap)
            bufs = p.rb.setdefault("attn", {}).setdefault(ns if self.bufs_key is None else self.bufs_key, {})
            kc, vc = st[self.k], st[self.v]
            if self.fp8:
                S = self.staging
                ks, vs = st[self.ks], st[self.vs]
                q = G.prep(qkv[r], d[self.pos_col], S.kix[:p.M], self.qw, self.kw, self.cos, self.sin, S.kst, S.vst,
                           Hq, Hk, eps)
                self._quant()(S.kst, S.vst, S.kix[:p.M], kc, ks, vc, vs, d[self.slot_col])
                G.rows(q, kc, vc, d["ctl"], d["anc"], ns, bufs=bufs, out=o[r], ks=ks, vs=vs)
                continue
            q = G.prep(qkv[r], d[self.pos_col], d[self.slot_col], self.qw, self.kw, self.cos, self.sin, kc, vc,
                       Hq, Hk, eps)
            G.rows(q, kc, vc, d["ctl"], d["anc"], ns, bufs=bufs, out=o[r])

    def _rows(self, regime, device, rows):
        qkv_s = self.qkv.bind(regime, device, rows)[0]
        out_s = self.out.bind(regime, device, rows)[0]
        core = Step(self.name, f"{self.name}.core/{regime}", self._core, Props(True, "R", False), stateful=True,
                    lanes="each", launches=("prep", "rows") + (("quant",) if self.fp8 else ()),
                    scalars={"heads": self.hq, "kv_heads": self.hk, "head_dim": self.D, "eps": self.eps,
                             "kv_fp8": self.fp8, "pos": self.pos_col, "slot": self.slot_col, "bufs": self.bufs_key})

        gate_s = self._gate_step(regime, device, rows)

        def run(ctx, n):
            qkv = qkv_s(ctx, n)
            R = n.shape[0]
            o = torch.empty(R, self.hq, self.D, dtype=self.dtype, device=n.device)
            core(ctx, qkv, o)
            o = o.view(R, -1)
            return out_s(ctx, o if gate_s is None else gate_s(ctx, n, o))
        return composite(self.name, f"{self.name}/{regime}", run, (qkv_s, core, gate_s, out_s), stateful=True,
                         scalars={"layer": self.layer})

    # ------------------------------------------------------------------ a prompt chunk (one lane)
    def _chunk(self, device, rows):
        from torch.nn.attention.bias import causal_lower_right
        qkv_s = self.qkv.bind("chunk", device, rows)[0]
        out_s = self.out.bind("chunk", device, rows)[0]
        G, Hq, Hk, D, eps, rep = self.G, self.hq, self.hk, self.D, self.eps, self.hq // self.hk

        def lane(p, qkv):
            st, pos = p.state, p.d[self.pos_col]
            # the chunk's first row: the state's length, or after the earlier chunks of a window on the same state
            start = getattr(p, "start", None)
            T, L = qkv.shape[0], st.length if start is None else start
            kc, vc = st[self.k], st[self.v]
            if self.fp8:
                ks, vs = st[self.ks], st[self.vs]
                kt = torch.empty(Hk, T, D, dtype=self.dtype, device=qkv.device)
                vt = torch.empty_like(kt)
                own = torch.arange(T, device=qkv.device)
                q = G.prep(qkv, pos, own, self.qw, self.kw, self.cos, self.sin, kt, vt, Hq, Hk, eps)
                k = self._dequant_cat()(kc, ks, L, kt).unsqueeze(0)
                v = self._dequant_cat()(vc, vs, L, vt).unsqueeze(0)
            else:
                q = G.prep(qkv, pos, pos, self.qw, self.kw, self.cos, self.sin, kc, vc, Hq, Hk, eps)
                k = kc[:, :L + T].unsqueeze(0)
                v = vc[:, :L + T].unsqueeze(0)
            qh = q.transpose(0, 1).unsqueeze(0)
            chunk = getattr(G, "chunk", None)
            o = chunk(qh, k, v) if chunk is not None else None
            if o is None:
                o = F.scaled_dot_product_attention(qh, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1),
                                                   attn_mask=causal_lower_right(T, L + T))
            o = o[0].transpose(0, 1).reshape(T, -1)
            if self.fp8:
                self._quant()(kt, vt, own, kc, ks, vc, vs, pos)
            return o

        def core_fn(ctx, qkv):
            if len(ctx.parts) == 1:
                return lane(ctx.parts[0], qkv)
            return torch.cat([lane(p, qkv[p.sl]) for p in ctx.parts])
        core = Step(self.name, f"{self.name}.core/chunk", core_fn, Props(True, "G", False), stateful=True,
                    lanes="each", launches=("prep", "chunk_attention", "sdpa") + (("quant",) if self.fp8 else ()),
                    scalars={"heads": Hq, "kv_heads": Hk, "head_dim": D, "eps": eps, "kv_fp8": self.fp8})

        gate_s = self._gate_step("chunk", device, rows)

        def run(ctx, n):
            o = core(ctx, qkv_s(ctx, n))
            return out_s(ctx, o if gate_s is None else gate_s(ctx, n, o))
        return composite(self.name, f"{self.name}/chunk", run, (qkv_s, core, gate_s, out_s), stateful=True,
                         scalars={"layer": self.layer})

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        return [self._chunk(device, rows) if regime == "chunk" else self._rows(regime, device, rows)]
