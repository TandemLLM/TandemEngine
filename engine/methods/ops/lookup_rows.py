"""`lookup.rows`: rows of a table read by hash, applied to the stream before a site (ENG-500, R42; design D2, 3.3).

A pre-site op: it changes the stream before its site reads it. The rows are read on the host where the row's
n-grams are known (staging, or the prompt pass's one reader thread: flashnext/ple `DirectRows`, a family's table),
so the step takes them from what the lane staged; the decode rule and the apply rule are the family's (a table's
row format and how its rows enter the stream), handed in:

    LookupRows(layer, read, apply, contiguous=False)

    read(ctx, part) -> rows             the lane's rows of this layer, as staging left them
    apply(ctx, part, h, rows) -> y      what the rows add to the stream (the gates, the norms, a conv over the path)
    the step: (ctx, h) -> h + y (contiguous where the family keeps it so)

A stateful apply (a conv over the row's path) keeps its state in the lane's state under its own names. The rows are
bytes from disk and the apply is a row's own arithmetic (R).
"""

from __future__ import annotations

from engine.methods.ops.base import Op, Props, Step, check_regime
from engine.methods.ops.registry import register


@register
class LookupRows(Op):
    name = "lookup.rows"
    stateful = True

    def __init__(self, layer: int, read, apply, contiguous: bool = False, label: str = ""):
        self.layer, self.read, self.apply, self.contiguous, self.label = int(layer), read, apply, bool(contiguous), label

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)

        def run(ctx, h):
            if len(ctx.parts) == 1:
                p = ctx.parts[0]
                out = h + self.apply(ctx, p, h, self.read(ctx, p))
            else:
                out = h.clone()
                for p in ctx.parts:
                    hp = h[p.sl]
                    out[p.sl] = hp + self.apply(ctx, p, hp, self.read(ctx, p))
            return out.contiguous() if self.contiguous else out
        return [Step(self.name, f"{self.name}/{regime}", run, Props(True, "R", True), stateful=True, lanes="each",
                     launches=("read", "apply"), scalars={"layer": self.layer, "label": self.label,
                                                          "contiguous": self.contiguous})]
