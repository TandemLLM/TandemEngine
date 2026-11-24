"""`norm.rms`: the RMS norm of rows times a weight (ENG-498, R24; design 3.3).

    NormRMS(weight, eps, kernel=None, plus_one=False, group=None)

`kernel(x, w, eps) -> n` is the family's row kernel (one program a row: R and X), handed in; without one the torch
reference: the norm in fp32 over each `group` of the row (default the whole row), cast back to the rows' dtype, then
times the weight in that dtype ((1 + w) with `plus_one`). The kernels differ in where they round; each family's
description hands in its own until the norms are one kernel group.
"""

from __future__ import annotations

import torch

from engine.methods.ops.base import Op, Props, Step, check_regime
from engine.methods.ops.registry import register


def rms_reference(x: torch.Tensor, w: torch.Tensor | None, eps: float, plus_one: bool = False,
                  group: int | None = None) -> torch.Tensor:
    shape = x.shape
    v = x.float().reshape(*shape[:-1], -1, group or shape[-1])
    h = (v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps)).reshape(shape).to(x.dtype)
    if w is None:
        return h
    return (1 + w.to(x.dtype)) * h if plus_one else w.to(x.dtype) * h


@register
class NormRMS(Op):
    name = "norm.rms"

    def __init__(self, weight, eps: float, kernel=None, plus_one: bool = False, group: int | None = None,
                 label: str = ""):
        self.weight, self.eps, self.kernel, self.plus_one, self.group, self.label = weight, eps, kernel, plus_one, group, label

    def weights(self) -> dict:
        return {} if self.weight is None else {"weight": self.weight}

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        if self.kernel is not None:
            def run(ctx, x):
                return self.kernel(x, self.weight, self.eps)
        else:
            def run(ctx, x):
                return rms_reference(x, self.weight, self.eps, self.plus_one, self.group)
        return [Step(self.name, f"{self.name}/{regime}", run, Props(True, "R", True),
                     launches=(getattr(self.kernel, "__qualname__", "rms_reference"),),
                     scalars={"label": self.label, "eps": self.eps, "plus_one": self.plus_one, "group": self.group})]

    def reference(self, ctx, x):
        return rms_reference(x, self.weight, self.eps, self.plus_one, self.group)
