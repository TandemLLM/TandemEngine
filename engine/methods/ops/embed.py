"""`embed`: the rows' token embeddings (ENG-496, R22; design 3.3): `index_select` of the table at the rows' tokens.
Given no tokens, the step reads them from the call's lanes (each lane's staged `tok`, in lane order; one lane's
as they are, several concatenated), the tokens the row pass's lanes hold. Row-invariant at any row count (X)."""

from __future__ import annotations

import torch

from engine.methods.ops.base import Op, Props, Step, check_regime
from engine.methods.ops.registry import register


def lane_tokens(ctx) -> torch.Tensor:
    """The tokens of the call's lanes, in lane order (`ctx.parts`, each with its staged device columns `d`)."""
    parts = ctx.parts
    return parts[0].d["tok"] if len(parts) == 1 else torch.cat([p.d["tok"] for p in parts])


@register
class Embed(Op):
    name = "embed"

    def __init__(self, weight: torch.Tensor):
        self.weight = weight

    def weights(self) -> dict:
        return {"embed": self.weight}

    def columns(self) -> tuple:
        return ("tok",)

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)

        def run(ctx, tok=None):
            return self.weight.index_select(0, lane_tokens(ctx) if tok is None else tok)
        return [Step(self.name, f"{self.name}/{regime}", run, Props(True, "R", True), launches=("index_select",),
                     scalars={"rows": int(self.weight.shape[0]), "width": int(self.weight.shape[1]),
                              "dtype": str(self.weight.dtype)})]

    def reference(self, ctx, tok):
        return self.weight[tok]
