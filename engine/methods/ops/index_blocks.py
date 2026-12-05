"""`index.blocks`: attention with selected keys: an indexer that pools keys into blocks, scores them for each row and
picks the row's best (ENG-500, R42; design 3.3). An attention op calls its two steps where its row pass reads the
selection: `keys` (the block's own pooled keys, written to the lane's scratch) and `select` (each row's read list).

    IndexBlocks(layer, rule, group, ...)

rule "groups" (pooled keys of fixed groups of tokens, a row's best `group_topk - 1` closed groups and its own):
    token_key, token_norm, head_weight   the token key projection and its norm, the heads' weights projection
    query                                the indexer's query projection (a `linear`)
    group.gemv(x, w, bf16=True)          the family's one-program-an-element product
    group.norm(x, w, eps)                its row norm
    group.rot(x, cos, sin, d0)           its rotary, in place
    group.gather(by_slot, scratch, q, Lt, anc)   rows by position: committed from the state, the block's from scratch
    group.group_keys(token_keys, layer)  a group's pooled key from its token keys (before the rotary)
    group.select(layer, state, iq, hw, cos, sin, staged)   each row's read list, ascending
    group.picks(layer, part, pq, valid)  (optional) keep the last row's read list for a draft head
    group.ar(n)                          arange(n) on the device, made once

rule "pooled" (tools/fn_seq_kernels: `qsa_pool`, `qsa_scores`, `qsa_select`, unchanged): the row's own blocks pooled
from its own path, scored with the shared pool, the best selected into the staged `sel`; on a device only (its host
form comes with its family's landing).

The staged columns are the family's (the row's position `p`, the state's length `Lt`, ancestors `anc`, its group
`qg`, the committed groups it may read `gmax`, the group-key sources `gq`, `grope`; or the pooled rule's `oslot`,
`opos`, `pidx`, `qctl`, `tail`, `sel`, `iq`). A row's selection is its own (R).
"""

from __future__ import annotations

import torch

from engine.methods.ops.base import ROWS, Op, Props, StateDecl, Step, View, check_regime
from engine.methods.ops.registry import register

RULES = ("groups", "pooled")


@register
class IndexBlocks(Op):
    name = "index.blocks"
    stateful = True

    def __init__(self, layer: int, rule: str, group, eps: float = 1e-6, token_key=None, token_norm=None,
                 head_weight=None, query=None, key_dim: int = 0, rope: int = 0, topk: int = 0, group_topk: int = 0,
                 key_norm=None, cos=None, sin=None, blocks_class=None, dtype=torch.bfloat16):
        if rule not in RULES:
            raise ValueError(f"rule {rule!r}: one of {RULES}")
        self.layer, self.rule, self.G, self.eps = int(layer), rule, group, eps
        self.tk, self.tn, self.hw, self.query = token_key, token_norm, head_weight, query
        self.D, self.rd, self.NS, self.gtop = int(key_dim), int(rope), int(topk), int(group_topk)
        self.kln, self.cos, self.sin, self.blocks_class, self.dtype = key_norm, cos, sin, blocks_class, dtype
        li = self.layer
        self.ik, self.bik, self.bgk = f"ik.{li}", f"bik.{li}", f"bgk.{li}"

    def weights(self) -> dict:
        out = {k: v for k, v in (("token_key", self.tk), ("token_norm", self.tn), ("head_weight", self.hw),
                                 ("key_norm", self.kln)) if v is not None}
        if self.query is not None:
            out.update({f"query.{k}": v for k, v in self.query.weights().items()})
        return out

    def state(self, cap: int) -> StateDecl:
        if self.rule != "groups":
            return StateDecl()
        return StateDecl(views=(View(self.ik, (ROWS, self.D), self.dtype),),
                         scratch=((self.bik, (ROWS, self.D), self.dtype), (self.bgk, (ROWS, self.D), self.dtype)))

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        return [self.keys(regime, device), self.select(regime, device, rows)]

    # ------------------------------------------------------------------ the groups rule
    def keys(self, regime: str, device=None) -> Step:
        check_regime(regime)
        if self.rule == "pooled":
            return self._pool(regime, device)
        G, D, rd, eps, li = self.G, self.D, self.rd, self.eps, self.layer

        def run(ctx, x, part):
            st, c, sl = part.state, part.d, part.sl
            st[self.bik][sl] = G.norm(G.gemv(x, self.tk, bf16=True), self.tn, eps)
            gk = G.group_keys(G.gather(st[self.ik], st[self.bik], c["gq"], c["Lt"], c["anc"]), li).contiguous()
            c0, s0 = c["grope"]
            G.rot(gk.view(x.shape[0], 1, D), c0, s0, D - rd)
            st[self.bgk][sl] = gk
        return Step(self.name, f"{self.name}.keys/{regime}", run, Props(True, "R", False), stateful=True, lanes="each",
                    launches=("gemv", "norm", "gather", "group_keys", "rot"), scalars={"rule": self.rule, "key_dim": D})

    def select(self, regime: str, device=None, rows: int | None = None) -> Step:
        check_regime(regime)
        if self.rule == "pooled":
            return self._scores(regime, device)
        G, li = self.G, self.layer
        q_s = self.query.bind(regime, device, rows)[0] if self.query is not None else None

        def run(ctx, x, qres, cos, sin, part):
            st, c = part.state, part.d
            pq = G.ar(self.NS).expand(x.shape[0], -1)
            if c.get("select", True):
                iq = q_s(ctx, qres)
                hw = G.gemv(x, self.hw, bf16=True)
                pq = torch.where(c["qg"][:, None] < self.gtop, pq, G.select(li, st, iq, hw, cos, sin, c))
            valid = pq <= c["p"][:, None]
            picks = getattr(G, "picks", None)
            if picks is not None:
                picks(li, part, pq, valid)
            return pq, valid
        return Step(self.name, f"{self.name}.select/{regime}", run, Props(True, "R", False), stateful=True,
                    lanes="each", launches=("query", "gemv", "select"),
                    scalars={"rule": self.rule, "topk": self.NS, "group_topk": self.gtop},
                    subs=(q_s,) if q_s is not None else ())

    # ------------------------------------------------------------------ the pooled rule (shared kernels)
    def _device(self, device):
        if device is None or torch.device(device).type != "cuda":
            raise ValueError("the pooled indexer runs on a device: its host form comes with its family's landing")

    def _pool(self, regime, device):
        self._device(device)
        from tools import fn_seq_kernels as SK

        def run(ctx, x, part):
            st, d = part.state, part.d
            own = SK.qsa_pool(st[self.ik], d["oslot"].view(-1, 4), d["opos"].view(-1), self.kln, self.cos, self.sin,
                              self.eps)
            if ctx.write:
                st[f"pool.{self.layer}"].index_copy_(0, d["pidx"], own[:1])
            part.rb.setdefault(("own", self.layer), {})["own"] = own
        return Step(self.name, f"{self.name}.keys/{regime}", run, Props(True, "R", False), stateful=True, lanes="each",
                    launches=("qsa_pool",), scalars={"rule": self.rule})

    def _scores(self, regime, device):
        self._device(device)
        from tools import fn_seq_kernels as SK

        def run(ctx, x, part):
            st, d = part.state, part.d
            cls = part.cls.get("index", 0) if getattr(part, "cls", None) else 0
            if not cls:
                return d["sel"]
            own = part.rb[("own", self.layer)]["own"]
            M = x.shape[0]
            # the scores are the call's own scratch: made a call (a graph's own, in its pool), never kept on the row
            # buffers a class at a time
            sc = torch.empty(M, cls, dtype=torch.float32, device=x.device)
            SK.qsa_scores(d["iq"], st[f"pool.{self.layer}"], own.view(M, SK.OWN, -1), d["qctl"], cls, out=sc)
            SK.qsa_select(sc, d["tail"], d["sel"])
            return d["sel"]
        return Step(self.name, f"{self.name}.select/{regime}", run, Props(True, "R", False), stateful=True,
                    lanes="each", launches=("qsa_scores", "qsa_select"), scalars={"rule": self.rule})
