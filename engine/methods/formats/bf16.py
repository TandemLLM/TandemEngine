"""Plain weights (ENG-496, R21; design D11): a tensor [N, K]. Rows on the family's row-invariant kernel up to its
row limit (handed in with the family's kernel group: `rows(x, w, out=None, f32=False)`), else the library's
`F.linear`, unchanged.

    rows, rows_max   the row kernel and the rows it takes (None: F.linear at every row count)
    cast             the weight cast to the rows' dtype first (the references' product)
    cuts             the output cut to cuts[id(w)] (a padded projection)
    chunk            the chunk regime's rule: "rows" (the rule above at the chunk's rows) or "linear" (F.linear)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from engine.methods.formats.base import Format, Product
from engine.methods.ops.base import Props


class Plain(Format):
    name = "bf16"

    def __init__(self, rows=None, rows_max: int = 32, cast: bool = False, cuts: dict | None = None,
                 chunk: str = "rows"):
        if chunk not in ("rows", "linear"):
            raise ValueError(f"chunk {chunk!r}: rows or linear")
        self.rows, self.rows_max, self.cast, self.cuts, self.chunk = rows, int(rows_max), bool(cast), cuts, chunk

    def handles(self, w) -> bool:
        return torch.is_tensor(w)

    def _cut(self, y, w):
        n = self.cuts.get(id(w)) if self.cuts else None
        return y if n is None else y[:, :n]

    def bind(self, w, regime: str, device=None, rows: int | None = None) -> Product:
        R = self.rows_of(regime, rows)
        use_rows = self.rows is not None and not (regime == "chunk" and self.chunk == "linear")

        def run(x2, out=None, f32=False):
            if use_rows and x2.shape[0] <= self.rows_max:
                y = self.rows(x2, w, out=out, f32=True) if f32 else self.rows(x2, w, out=out)
                return self._cut(y, w)
            y = self._cut(F.linear(x2, w if not self.cast or w.dtype == x2.dtype else w.to(x2.dtype)), w)
            if f32:
                y = y.float()
            return y if out is None else out.copy_(y)
        covered = use_rows and R <= self.rows_max
        props = Props(True, "R", regime == "chunk") if covered else Props(False, "G", False)
        launches = (["rows"] if use_rows else []) + ([] if covered else ["F.linear"])
        return Product(run, props, launches=tuple(launches),
                       scalars={"format": self.name, "N": int(w.shape[0]), "K": int(w.shape[1]),
                                "dtype": str(w.dtype), "rows_max": self.rows_max if use_rows else 0,
                                "rows_kernel": getattr(self.rows, "__qualname__", None) if use_rows else None,
                                "cast": self.cast, "cut": self.cuts.get(id(w)) if self.cuts else None,
                                "chunk": self.chunk})
