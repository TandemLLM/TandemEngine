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


_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def dequant_nvfp4_block16(packed: torch.Tensor, micro_scale: torch.Tensor,
                          outer_scale: torch.Tensor | float = 1.0,
                          out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """CPU reference dequantizer for [1, 16]-block NVFP4 weights.

    `packed`: uint8 [..., K // 2] (low nibble = even index, high nibble = odd index).
    `micro_scale`: fp8 e4m3 [..., K // 16].
    `outer_scale`: scalar or broadcastable tensor (pre-divided by outer_scale_denominator if applicable).
    """
    lut = _E2M1_LUT.to(device=packed.device)
    lo = lut[(packed & 0x0F).to(torch.long)]
    hi = lut[((packed >> 4) & 0x0F).to(torch.long)]
    vals = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    K = vals.shape[-1]
    ms = micro_scale.float().unsqueeze(-1).expand(*micro_scale.shape[:-1], K // 16, 16).reshape(*vals.shape)
    out = vals * ms * (outer_scale.float() if torch.is_tensor(outer_scale) else float(outer_scale))
    return out.to(out_dtype)


class NVFP4MoEBank:
    """3D NVFP4 expert bank ([E, 2I, H//2], [E, I, H//2] or transposed) with per-tensor/expert outer scales."""

    def __init__(self, w13: torch.Tensor, w13_scale: torch.Tensor, w13_scale_2: torch.Tensor,
                 w2: torch.Tensor, w2_scale: torch.Tensor, w2_scale_2: torch.Tensor, E: int,
                 clamp: tuple[float, float] | None = None, interleaved: bool = False):
        self.w13, self.w13_scale, self.w13_scale_2 = w13, w13_scale, w13_scale_2
        self.w2, self.w2_scale, self.w2_scale_2 = w2, w2_scale, w2_scale_2
        self.E, self.clamp, self.interleaved = int(E), clamp, bool(interleaved)

    def scale_2_of(self, ex: int) -> tuple[torch.Tensor, torch.Tensor]:
        s13 = self.w13_scale_2[ex] if self.w13_scale_2.ndim > 0 and self.w13_scale_2.numel() > 1 else self.w13_scale_2.reshape(())
        s2 = self.w2_scale_2[ex] if self.w2_scale_2.ndim > 0 and self.w2_scale_2.numel() > 1 else self.w2_scale_2.reshape(())
        return s13, s2

    def dequant_expert(self, ex: int, dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
        s13, s2 = self.scale_2_of(ex)
        return (dequant_nvfp4_block16(self.w13[ex], self.w13_scale[ex], s13, out_dtype=dtype),
                dequant_nvfp4_block16(self.w2[ex], self.w2_scale[ex], s2, out_dtype=dtype))
