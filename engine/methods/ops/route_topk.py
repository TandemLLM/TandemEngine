"""`route.topk`: each row's experts and their weights (ENG-498, R23; design 3.3).

One algorithm with parameters (scores by softmax or sigmoid, a bias for the choice only, the chosen weights
renormalised, a scale), served by the family's kernel, handed in (D52) until the five routers are one kernel group
(R37 decides where their bits are equal):

    RouteTopK(select, logits=..., chunk_logits=..., k=, rule=, bias=, renorm=, scale=, eps=, groups=None,
              logits_dtype=bf16)

    logits         the router's scores of the rows for the row and block regimes: a `linear` with fp32 out (an
                   fp16 copy on fn_kernels.gemv, or the row kernel), or None where `select` reads the rows itself (a
                   kernel that fuses the scores and the choice)
    chunk_logits   the scores of a prompt chunk (default `logits`): a family may score a chunk on the library GEMM
    select         (scores or rows) -> (ids int32 [M, k], wts fp32 [M, k])

`reference(logits)` is the rule in torch: scores rounded to bf16 first, the scores' function taken in
`score_dtype` (bf16 or fp32: the families round there differently), the choice by score + bias in fp32 (stable,
highest first), the weights the chosen scores, renormalised with `eps` added to their sum, times the scale, in fp32
at the end. Row-invariant: the scores are a row's own product and the choice is a row's own.

The options, each today's rule at its default (and in the plan digest only when set):

    groups=(G, keep, per)   the experts in G groups of E / G in id order; a group scores the sum of its `per` best
                            choice scores (score + bias, best first, added in that order), the `keep` best groups stay
                            (stable, highest first), the others' experts are out of the choice (-inf, not 0: a bias can
                            push a choice score below 0); then the top k of what stays
    logits_dtype            what the scores are rounded to first: fp32 keeps an fp32 router's scores as they are
"""

from __future__ import annotations

import torch

from engine.methods.ops.base import Op, Props, Step, check_regime, composite
from engine.methods.ops.registry import register

RULES = ("softmax", "sigmoid")


@register
class RouteTopK(Op):
    name = "route.topk"

    def __init__(self, select, logits=None, chunk_logits=None, k: int = 0, rule: str = "sigmoid", bias=None,
                 renorm: bool = True, scale: float = 1.0, eps: float = 1e-6, score_dtype=torch.float32,
                 label: str = "", groups: tuple | None = None, logits_dtype=torch.bfloat16):
        if rule not in RULES:
            raise ValueError(f"rule {rule!r}: one of {RULES}")
        if groups is not None:
            groups = tuple(int(x) for x in groups)
            if len(groups) != 3 or not (0 < groups[1] <= groups[0] and groups[2] > 0):
                raise ValueError(f"groups {groups}: (groups, groups kept, scores a group sums), 0 < kept <= groups")
        self.select, self.logits, self.chunk_logits = select, logits, chunk_logits
        self.k, self.rule, self.bias, self.renorm, self.scale, self.eps = int(k), rule, bias, bool(renorm), float(scale), eps
        self.score_dtype, self.label = score_dtype, label
        self.groups, self.logits_dtype = groups, logits_dtype

    def _options(self) -> dict:
        """The options set (not at today's default), as the plan digest records them."""
        out = {}
        if self.groups is not None:
            out["groups"] = list(self.groups)
        if self.logits_dtype != torch.bfloat16:
            out["logits_dtype"] = str(self.logits_dtype)
        return out

    def weights(self) -> dict:
        out = {}
        for tag, lin in (("logits", self.logits), ("chunk_logits", self.chunk_logits)):
            if lin is not None:
                out.update({f"{tag}.{k}": v for k, v in lin.weights().items()})
        if self.bias is not None:
            out["bias"] = self.bias
        return out

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        lin = self.chunk_logits if (regime == "chunk" and self.chunk_logits is not None) else self.logits
        score = lin.bind(regime, device, rows)[0] if lin is not None else None
        sel = Step(self.name, f"{self.name}.select/{regime}", lambda ctx, x: self.select(x), Props(True, "R", True),
                   launches=(getattr(self.select, "__qualname__", "select"),),
                   scalars={"k": self.k, "rule": self.rule, "bias": self.bias is not None, "renorm": self.renorm,
                            "scale": self.scale, "eps": self.eps, "score_dtype": str(self.score_dtype),
                            **self._options()})

        def run(ctx, n):
            return sel(ctx, score(ctx, n) if score is not None else n)
        return [composite(self.name, f"{self.name}/{regime}", run, (score, sel), scalars={"label": self.label})]

    def _in_groups(self, sc):
        """The choice scores with the experts of the groups that do not stay at -inf."""
        G, keep, per = self.groups
        M, E = sc.shape
        if E % G or per > E // G or self.k > keep * (E // G):
            raise ValueError(f"{E} experts in {self.groups}: G divides E, a group holds `per`, the kept ones hold k")
        top = torch.sort(sc.view(M, G, E // G), dim=-1, descending=True, stable=True).values
        gs = top[..., 0]
        for j in range(1, per):
            gs = gs + top[..., j]
        kept = torch.zeros(M, G, dtype=torch.bool, device=sc.device)
        kept.scatter_(1, torch.sort(gs, dim=-1, descending=True, stable=True).indices[:, :keep], True)
        return sc.masked_fill(~kept.repeat_interleave(E // G, 1), float("-inf"))

    def reference(self, ctx, logits):
        s = logits.to(self.logits_dtype).to(self.score_dtype)
        s = s.sigmoid() if self.rule == "sigmoid" else torch.softmax(s, -1)
        sc = s.float() + self.bias.float() if self.bias is not None else s.float()
        if self.groups is not None:
            sc = self._in_groups(sc)
        order = torch.sort(sc, dim=-1, descending=True, stable=True).indices[:, :self.k]
        w = torch.gather(s, 1, order)
        if self.renorm:
            w = w / (w.sum(-1, keepdim=True) + self.eps)
        return order.to(torch.int32), (w * self.scale).float()
