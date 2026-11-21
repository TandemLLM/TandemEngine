"""`embed.join`: a draft head's input (ENG-510, R71a; design D36): the next token's embedding and the main model's
final row at the position before it, each normed, side by side, through one projection. A multi-token-prediction
head's first step; the head itself is a description of its own, run by the same runtime.

    EmbedJoin(embed, embed_norm, hidden_norm, proj)

    embed        the token table (shared with the main model or the head's own)
    embed_norm, hidden_norm    `norm.rms` ops (or any op of the row: x -> x)
    proj         a `linear` of [2 H] -> [H]

The main model's rows come with the call (`part.rb["inputs"]["hidden"]`: one row a token of the lane, in its order),
the tokens from the lane's staged `tok`. Everything a row at a time where its ops are (R, X).
"""

from __future__ import annotations

import torch

from engine.methods.ops.base import Op, Props, Step, check_regime, composite
from engine.methods.ops.embed import lane_tokens
from engine.methods.ops.registry import register


def lane_inputs(ctx, name: str) -> torch.Tensor:
    """The rows the call handed in under `name`, in lane order (each lane's `rb["inputs"][name]`)."""
    parts = ctx.parts
    if len(parts) == 1:
        return parts[0].rb["inputs"][name]
    return torch.cat([p.rb["inputs"][name] for p in parts])


@register
class EmbedJoin(Op):
    name = "embed.join"

    def __init__(self, embed: torch.Tensor, embed_norm, hidden_norm, proj, label: str = ""):
        self.embed, self.en, self.hn, self.proj, self.label = embed, embed_norm, hidden_norm, proj, label

    def weights(self) -> dict:
        out = {"embed": self.embed}
        for tag, op in (("embed_norm", self.en), ("hidden_norm", self.hn), ("proj", self.proj)):
            out.update({f"{tag}.{k}": v for k, v in op.weights().items()})
        return out

    def columns(self) -> tuple:
        return ("tok",)

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        en, hn, proj = (op.bind(regime, device, rows)[0] for op in (self.en, self.hn, self.proj))
        table = self.embed

        def run(ctx):
            e = table.index_select(0, lane_tokens(ctx))
            h = lane_inputs(ctx, "hidden")
            if h.shape[0] != e.shape[0]:
                raise ValueError(f"{e.shape[0]} tokens and {h.shape[0]} rows handed in")
            return proj(ctx, torch.cat([en(ctx, e), hn(ctx, h)], -1))
        return [composite(self.name, f"{self.name}/{regime}", run, (en, hn, proj),
                          props=Props(True, "R", True).weakest(proj.props), scalars={"label": self.label})]
