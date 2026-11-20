"""Int8 rows and fp16 matrices (ENG-496, R21; design D11): tools/fn_kernels.gemv, unchanged: fp32 sums, one row its
own programs at any row count (a CPU takes the kernel's own host branch), cast to the rows' dtype after. The
weights the hyper-connection mixers and routers keep as `Int8Rows` (`.q`, `.s`) or as an fp16 [N, K] tensor.
`bf16`: the sums rounded to bf16 in the kernel (fn_kernels.gemv_bf16, what a family's gates take); its host form is
`gemv`'s host branch rounded after."""

from __future__ import annotations

import torch

from engine.methods.formats.base import Format, Product
from engine.methods.ops.base import Props


class Int8Rows(Format):
    name = "int8_rows"

    def __init__(self, bf16: bool = False):
        self.bf16 = bool(bf16)

    def handles(self, w) -> bool:
        return hasattr(w, "q") or (torch.is_tensor(w) and w.dtype == torch.float16 and w.dim() == 2)

    def bind(self, w, regime: str, device=None, rows: int | None = None) -> Product:
        from tools import fn_kernels as FK

        def run(x2, out=None, f32=False):
            if self.bf16 and x2.is_cuda and not f32:
                y = FK.gemv_bf16(x2.contiguous(), w)
                return y if out is None else out.copy_(y)
            y = FK.gemv(x2.contiguous(), w)
            if not f32:
                y = y.to(torch.bfloat16 if self.bf16 else x2.dtype)
            return y if out is None else out.copy_(y)
        q = w.q if hasattr(w, "q") else w
        return Product(run, Props(True, "R", True), launches=("fn_kernels.gemv_bf16" if self.bf16 else "fn_kernels.gemv",),
                       scalars={"format": self.name, "N": int(q.shape[0]), "K": int(q.shape[1]),
                                "int8": hasattr(w, "q"), "bf16": self.bf16})
