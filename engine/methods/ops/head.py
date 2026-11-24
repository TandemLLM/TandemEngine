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

    def outputs(self, regime: str, device=None, rows: int | None = None) -> Step:
        """The head over the call's final rows into each lane's buffers: one lane's final rows to its `hidden` and its
        logits straight into its `logits`; several lanes' logits in one product, then each lane's rows of both copied
        to its buffers."""
        p = self.bind(regime, device, rows)[0]

        def run(ctx, n):
            parts = ctx.parts
            if len(parts) == 1:
                rb = parts[0].rb
                rb["hidden"].copy_(n)
                p(ctx, n, rb["logits"])
                return
            logits = p(ctx, n)
            for q in parts:
                q.rb["hidden"].copy_(n[q.sl])
                q.rb["logits"].copy_(logits[q.sl])
        return Step(self.name, f"{self.name}.outputs/{regime}", run, p.props, launches=p.launches,
                    scalars=dict(p.scalars), subs=(p,))

    def chunk_outputs(self, device=None, rows: int | None = None) -> Step:
        """A prompt chunk's outputs, each part's by its `rb["head"]`: its final rows (`rb["hidden"]`, a view of the
        pass's rows) and its logits (`rb["logits"]`): of its last row ("last"), of every row ("all"), none ("none").
        The head runs a part at a time at that part's rows, as a family's prefill calls it."""
        p = self.bind("chunk", device, rows)[0]

        def run(ctx, n):
            for q in ctx.parts:
                nq = n if len(ctx.parts) == 1 else n[q.sl]
                mode = q.rb.get("head", "last")
                q.rb["hidden"] = nq
                q.rb["logits"] = None if mode == "none" else p(ctx, nq[-1:] if mode == "last" else nq)
        return Step(self.name, f"{self.name}.chunk/chunk", run, p.props, launches=p.launches,
                    scalars=dict(p.scalars), lanes="each", subs=(p,))
