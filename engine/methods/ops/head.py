"""`head`: the final normed rows' logits, fp32 [M, vocab] (ENG-496, R22; design 3.3), on the head weight's format
(the head's product with fp32 out: an EXL3 head block is fp32 out by itself, a plain or packed weight's product is
asked for fp32). Into a given buffer where the caller has one (a captured graph's static logits)."""

from __future__ import annotations

from engine.methods.formats.base import pick
from engine.methods.ops.base import Op, Step, check_regime
from engine.methods.ops.registry import register


@register
class Head(Op):
    name = "head"

    def __init__(self, w, formats=()):
        self.w, self.formats = w, tuple(formats)

    def weights(self) -> dict:
        return {"head": self.w}

    def product(self, regime: str, device=None, rows: int | None = None):
        return pick(self.formats, self.w).bind(self.w, regime, device, rows)

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        p = self.product(regime, device, rows)

        def run(ctx, n, out=None):
            return p(n, out, True)
        return [Step(self.name, f"{self.name}/{regime}", run, p.props, launches=p.launches,
                     scalars={"product": p.scalars})]
