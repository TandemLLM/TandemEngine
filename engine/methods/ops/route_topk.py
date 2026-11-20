"""`route.topk`: each row's experts and their weights (ENG-498, R23; design 3.3).

One algorithm with parameters (scores by softmax or sigmoid, a bias for the choice only, the chosen weights
renormalised, a scale), served by the family's kernel, handed in (D52) until the five routers are one kernel group
(R37 decides where their bits are equal):

    RouteTopK(select, logits=..., chunk_logits=..., k=, rule=, bias=, renorm=, scale=, eps=)

    logits         the router's scores of the rows for the row and block regimes: a `linear` with fp32 out (an
                   fp16 copy on fn_kernels.gemv, or the row kernel), or None where `select` reads the rows itself (a
                   kernel that fuses the scores and the choice)
    chunk_logits   the scores of a prompt chunk (default `logits`): a family may score a chunk on the library GEMM
    select         (scores or rows) -> (ids int32 [M, k], wts fp32 [M, k])

`reference(logits)` is the rule in torch: scores rounded to bf16 first, the scores' function taken in
`score_dtype` (bf16 or fp32: the families round there differently), the choice by score + bias in fp32 (stable,
highest first), the weights the chosen scores, renormalised with `eps` added to their sum, times the scale, in fp32
at the end. Row-invariant: the scores are a row's own product and the choice is a row's own.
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
                 label: str = ""):
        if rule not in RULES:
            raise ValueError(f"rule {rule!r}: one of {RULES}")
        self.select, self.logits, self.chunk_logits = select, logits, chunk_logits
        self.k, self.rule, self.bias, self.renorm, self.scale, self.eps = int(k), rule, bias, bool(renorm), float(scale), eps
        self.score_dtype, self.label = score_dtype, label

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
                            "scale": self.scale, "eps": self.eps, "score_dtype": str(self.score_dtype)})

        def run(ctx, n):
            return sel(ctx, score(ctx, n) if score is not None else n)
        return [composite(self.name, f"{self.name}/{regime}", run, (score, sel), scalars={"label": self.label})]

    def reference(self, ctx, logits):
        s = logits.to(torch.bfloat16).to(self.score_dtype)
        s = s.sigmoid() if self.rule == "sigmoid" else torch.softmax(s, -1)
        sc = s.float() + self.bias.float() if self.bias is not None else s.float()
        order = torch.sort(sc, dim=-1, descending=True, stable=True).indices[:, :self.k]
        w = torch.gather(s, 1, order)
        if self.renorm:
            w = w / (w.sum(-1, keepdim=True) + self.eps)
        return order.to(torch.int32), (w * self.scale).float()
