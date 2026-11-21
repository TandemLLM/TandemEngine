"""`mlp.dense`: a gated MLP (ENG-498, with R23; design 3.3): down(act(gate(x), up(x))).

    DenseMLP(down, width, gate_up=...)       one product of both halves [.., 2 I], gate first (a fused weight, or
                                             its parts side by side)
    DenseMLP(down, width, gate=..., up=...)  the two products apart, in that order

`act(gu, I)` is the family's activation kernel on [.., 2 I] (a fused silu-times-up launch), handed in; without one
the torch form `F.silu(gate) * up` in the rows' dtype. `post`: an op on the output (a family's norm after the down
projection, Hy4-flash's `post_fc2_norm`). `silu_down`: an EXL3 down projection takes
tools/exl3_linear.exl3_down_silu (the activation inside the down product) on a device whose inline extensions do not
cover exl3_linear, as LFM2.5's loop does; elsewhere the act and the down `linear`.
"""

from __future__ import annotations

import torch.nn.functional as F

from engine.methods.ops.base import Op, Props, Step, check_regime, composite
from engine.methods.ops.registry import register


@register
class DenseMLP(Op):
    name = "mlp.dense"

    def __init__(self, down, width: int, gate_up=None, gate=None, up=None, act=None, silu_down: bool = False,
                 label: str = "", post=None):
        if (gate_up is None) == (gate is None or up is None):
            raise ValueError("a dense MLP takes gate_up, or gate and up")
        self.down, self.width, self.gate_up, self.gate, self.up = down, int(width), gate_up, gate, up
        self.act, self.silu_down, self.label, self.post = act, bool(silu_down), label, post

    def weights(self) -> dict:
        out = {}
        for tag, op in (("gate_up", self.gate_up), ("gate", self.gate), ("up", self.up), ("down", self.down),
                        ("post", self.post)):
            if op is not None:
                out.update({f"{tag}.{k}": v for k, v in op.weights().items()})
        return out

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        I = self.width

        def one(op):
            return op.bind(regime, device, rows)[0] if op is not None else None
        gu_s, g_s, u_s, down = one(self.gate_up), one(self.gate), one(self.up), one(self.down)
        post = one(self.post)
        w2 = self.down.w
        act = self.act
        fused_down = None
        if self.silu_down:
            from tools import exl3_linear as X
            if type(w2) is X.EXL3Block:
                fused_down = X.exl3_down_silu
        act_s = Step(self.name, f"{self.name}.act/{regime}",
                     (lambda ctx, gu: act(gu, I)) if act is not None else
                     (lambda ctx, gu: F.silu(gu[:, :I]) * gu[:, I:]), Props(True, "R", True),
                     launches=(getattr(act, "__qualname__", "silu_mul"),))

        def mlp(ctx, x):
            if gu_s is None:
                return down(ctx, F.silu(g_s(ctx, x)) * u_s(ctx, x))
            gu = gu_s(ctx, x)
            if fused_down is not None:
                from tools import gpu as _gpu
                if not _gpu.profile(gu.device).inline("exl3_linear"):
                    return fused_down(gu, w2)
            return down(ctx, act_s(ctx, gu))

        def run(ctx, x):
            y = mlp(ctx, x)
            return y if post is None else post(ctx, y)
        return [composite(self.name, f"{self.name}/{regime}", run, (gu_s, g_s, u_s, act_s, down, post),
                          scalars={"label": self.label, "width": I, "silu_down": fused_down is not None,
                                   "split": gu_s is None})]
