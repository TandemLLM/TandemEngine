"""Packed weights that carry their own product (ENG-496, R21; design D11): the NVFP4 projections (tools/nvfp4_relu2
`NVFP4Wide`, `NVFP4Linear`) and the other packed formats with the same interface (tools/iq2_linear `IQ2Linear`):
`w.matmul(x, out=None, f32=False)`, a row-invariant kernel at any row count, called unchanged (the arguments only
where the call gives them, as each family's `lin` calls it)."""

from __future__ import annotations

import torch

from engine.methods.formats.base import Format, Product
from engine.methods.ops.base import Props


class Nvfp4(Format):
    name = "nvfp4"

    def handles(self, w) -> bool:
        return not torch.is_tensor(w) and hasattr(w, "matmul") and not hasattr(w, "bf16_cached")

    def bind(self, w, regime: str, device=None, rows: int | None = None) -> Product:
        def run(x2, out=None, f32=False):
            kw = {}
            if out is not None:
                kw["out"] = out
            if f32:
                kw["f32"] = True
            return w.matmul(x2, **kw)
        shape = tuple(getattr(w, "shape", ())) or (getattr(w, "N", None), getattr(w, "K", None))
        return Product(run, Props(True, "R", True), launches=(f"{type(w).__name__}.matmul",),
                       scalars={"format": self.name, "kind": type(w).__name__, "shape": list(shape)})
