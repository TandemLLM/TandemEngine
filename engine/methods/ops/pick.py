"""`pick`: the greedy token of each row (ENG-496, R22; design 3.3): argmax of the logits into the row buffers' `next`,
and its copy to the pinned host buffer without a wait (the caller synchronizes before it reads it). Ties take the
first index, as torch's argmax does."""

from __future__ import annotations

import torch

from engine.methods.ops.base import Op, Props, Step, check_regime
from engine.methods.ops.registry import register


@register
class Pick(Op):
    name = "pick"

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)

        def run(ctx, logits, nxt, host=None):
            torch.argmax(logits, dim=-1, out=nxt)
            if host is not None:
                host.copy_(nxt, non_blocking=True)
            return nxt
        return [Step(self.name, f"{self.name}/{regime}", run, Props(True, "R", True), launches=("argmax",))]

    def outputs(self, regime: str, device=None, rows: int | None = None) -> Step:
        """Each lane's greedy tokens from its logits into its `next`, and their copy to its pinned `next_h`."""
        p = self.bind(regime, device, rows)[0]

        def run(ctx):
            for q in ctx.parts:
                p(ctx, q.rb["logits"], q.rb["next"], q.rb["next_h"])
        return Step(self.name, f"{self.name}.outputs/{regime}", run, Props(True, "R", True), launches=("argmax",),
                    subs=(p,))

    def reference(self, ctx, logits):
        return logits.argmax(dim=-1)
