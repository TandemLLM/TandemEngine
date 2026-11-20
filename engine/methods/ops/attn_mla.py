"""`attn.mla`: gated attention over one shared latent with a sink (ENG-500, R42; design 3.3, D52).

A row's query goes through a low-rank pair (q_a, normed, then q_b) and is turned; the row's latent (kv_a: the
rank-R latent, normed, and a rotary part, turned) is written to the lane's scratch; the row then attends over the
latents it reads: a window of the last W rows on a window layer, or the read list an indexer selects (`index.blocks`)
on a sparse layer. Its key half and value half absorb kv_b (the family's `attend`), the sink is one more logit, the
output is gated by sigmoid(linear_gate(x)), projected (o_proj) and normed. The kernels are the family's group,
handed in (D52), called in the family's order:

    group.norm(x, w, eps, out=None)              the row norm (in place where `out` is x's own slice)
    group.rot(x, cos, sin, d0)                   the rotary on interleaved pairs from channel d0, in place
    group.gather(by_slot, scratch, q, Lt, anc)   the latents at positions: committed from the state, the block's own
                                                 from its scratch rows
    group.attend(q, K, valid, layer) -> [M, heads, v]   the attention over a row's latents, the sink, the value half

    AttnMLA(layer, kind, gate, q_a, q_a_norm, q_b, kv_a, kv_a_norm, o_proj, post_norm, heads, qk, nope, rope, v,
            rank, eps, group, index=None, dtype=bf16)

The staged columns are the family's (`rope` by layer kind: cos and sin of each row; `Lt`, `anc`; a window layer's
`wsrc` (a row's window: ring rows or the block's) and `wval`). The projections are `linear`s on the family's rule.
State: a sparse layer's view "lat.<layer>" [rows, R + rope], a window layer's section "win.<layer>" [W, R + rope];
scratch "blat.<layer>" [rows, R + rope]. The row kernels are one program a row and head (R); the prompt pass's
attention is the family's chunk kernel, handed in with its landing.
"""

from __future__ import annotations

import torch

from engine.methods.ops.base import ROWS, Op, Props, Section, StateDecl, Step, View, check_regime, composite
from engine.methods.ops.registry import register

KINDS = ("window", "sparse")


@register
class AttnMLA(Op):
    name = "attn.mla"
    stateful = True

    def __init__(self, layer: int, kind: str, gate, q_a, q_a_norm, q_b, kv_a, kv_a_norm, o_proj, post_norm,
                 heads: int, qk: int, nope: int, rope: int, v: int, rank: int, eps: float, group, index=None,
                 window: int = 0, rope_key=None, dtype=torch.bfloat16):
        if kind not in KINDS:
            raise ValueError(f"kind {kind!r}: one of {KINDS}")
        if (kind == "sparse") != (index is not None):
            raise ValueError("a sparse layer reads what its indexer selects; a window layer has none")
        self.layer, self.kind, self.G, self.index = int(layer), kind, group, index
        self.gate, self.q_a, self.q_b, self.kv_a, self.o_proj = gate, q_a, q_b, kv_a, o_proj
        self.q_a_norm, self.kv_a_norm, self.post_norm = q_a_norm, kv_a_norm, post_norm
        self.heads, self.qk, self.nope, self.rope, self.v, self.R = int(heads), int(qk), int(nope), int(rope), int(v), int(rank)
        self.eps, self.window, self.rope_key, self.dtype = eps, int(window), rope_key if rope_key is not None else kind, dtype
        li = self.layer
        self.lat, self.win, self.blat = f"lat.{li}", f"win.{li}", f"blat.{li}"

    def weights(self) -> dict:
        out = {"q_a_norm": self.q_a_norm, "kv_a_norm": self.kv_a_norm, "post_norm": self.post_norm}
        for tag, op in (("gate", self.gate), ("q_a", self.q_a), ("q_b", self.q_b), ("kv_a", self.kv_a),
                        ("o_proj", self.o_proj), ("index", self.index)):
            if op is not None:
                out.update({f"{tag}.{k}": v for k, v in op.weights().items()})
        return out

    def state(self, cap: int) -> StateDecl:
        w = self.R + self.rope
        own = (StateDecl(views=(View(self.lat, (ROWS, w), self.dtype),)) if self.kind == "sparse" else
               StateDecl(sections=(Section(self.win, (self.window, w), self.dtype),)))
        own = own + StateDecl(scratch=((self.blat, (ROWS, w), self.dtype),))
        return own + self.index.state(cap) if self.index is not None else own

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)

        def one(op):
            return op.bind(regime, device, rows)[0]
        gate_s, qa_s, qb_s, kva_s, o_s = one(self.gate), one(self.q_a), one(self.q_b), one(self.kv_a), one(self.o_proj)
        keys_s = self.index.keys(regime, device) if self.index is not None else None
        sel_s = self.index.select(regime, device, rows) if self.index is not None else None
        G, R, eps, li = self.G, self.R, self.eps, self.layer

        def lane(ctx, p, x):
            st, c, sl = p.state, p.d, p.sl
            M = x.shape[0]
            gate = gate_s(ctx, x)
            qres = G.norm(qa_s(ctx, x), self.q_a_norm, eps)
            q = qb_s(ctx, qres).contiguous().view(M, self.heads, self.qk)
            ckv = kva_s(ctx, x).contiguous()
            cos, sin = c["rope"][self.rope_key]
            G.rot(q, cos, sin, self.nope)
            G.norm(ckv[:, :R], self.kv_a_norm, eps, out=ckv[:, :R])
            G.rot(ckv.view(M, 1, R + self.rope), cos, sin, R)
            st[self.blat][sl] = ckv
            if self.kind == "sparse":
                keys_s(ctx, x, p)
                pq, valid = sel_s(ctx, x, qres, cos, sin, p)
                Kr = G.gather(st[self.lat], st[self.blat], pq, c["Lt"], c["anc"])
            else:
                Kr, valid = torch.cat((st[self.win], st[self.blat]))[c["wsrc"]], c["wval"]
            y = G.attend(q, Kr, valid, li).reshape(M, -1) * torch.sigmoid(gate)
            return G.norm(o_s(ctx, y), self.post_norm, eps)

        def core_fn(ctx, x):
            if len(ctx.parts) == 1:
                return lane(ctx, ctx.parts[0], x)
            return torch.cat([lane(ctx, p, x[p.sl]) for p in ctx.parts])
        core = Step(self.name, f"{self.name}.core/{regime}", core_fn, Props(True, "R", False), stateful=True,
                    lanes="each", launches=("norm", "rot", "gather", "attend"),
                    scalars={"kind": self.kind, "heads": self.heads, "qk": self.qk, "nope": self.nope, "rope": self.rope,
                             "v": self.v, "rank": R, "eps": eps},
                    subs=tuple(s for s in (gate_s, qa_s, qb_s, kva_s, keys_s, sel_s, o_s) if s is not None))
        return [composite(self.name, f"{self.name}/{regime}", core, (core,), stateful=True,
                          scalars={"layer": li})]
