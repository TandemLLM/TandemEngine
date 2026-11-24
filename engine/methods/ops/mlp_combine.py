"""`mlp.combine`: a row's expert outputs weighted and added (ENG-498, R23; design 3.3).

The one rule every family keeps: the row's slots in ascending expert id, w * y in fp32, one rounding at the end.
On a device in bf16, tools/fn_kernels.moe_combine; otherwise this file's loop, whose sums are the ones the families'
host loops make (LFM2.5's and Flint's `combine_reference`, Hy4-flash's `combine`): each product its own fp32
multiply, added in that order. The output in `dtype` (bf16; a family computing in fp32 asks for fp32)."""

from __future__ import annotations

import torch

from engine.methods.ops.base import Op, Props, Step, check_regime
from engine.methods.ops.registry import register


def combine_reference(yd: torch.Tensor, ids: torch.Tensor, wts: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    """yd [M S, H] fp32, ids [M, S], wts fp32 [M, S] -> [M, H] in `dtype`."""
    M, S = ids.shape
    order = ids.argsort(dim=1, stable=True)
    y = yd.view(M, S, -1)
    acc = torch.zeros(M, y.shape[-1], dtype=torch.float32, device=yd.device)
    rows = torch.arange(M, device=yd.device)
    for j in range(S):
        s = order[:, j]
        acc = acc + y[rows, s] * wts[rows, s, None]
    return acc.to(dtype)


@register
class Combine(Op):
    name = "mlp.combine"

    def __init__(self, dtype=torch.bfloat16):
        self.dtype = dtype

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)

        def run(ctx, yd, ids, wts):
            if yd.is_cuda and self.dtype == torch.bfloat16:
                from tools import fn_kernels as FK
                return FK.moe_combine(yd, ids.to(torch.int32).contiguous(), wts.contiguous())
            return combine_reference(yd, ids, wts, self.dtype)
        return [Step(self.name, f"{self.name}/{regime}", run, Props(True, "R", True), launches=("fn_kernels.moe_combine",),
                     scalars={"dtype": str(self.dtype)})]

    def reference(self, ctx, yd, ids, wts):
        return combine_reference(yd, ids, wts, self.dtype)
