"""`residual.add`: the plain residual stream and its seam (ENG-498, R24; design D7, 3.3).

    ResidualAdd(add_rms, eps, add2=None, kw=None)

    open(regime, device, norm)                  (h, n): the stream as it is and the first site's input, norm(h) * w
    close(regime, device, next_norm=..., absorb=None)
                                                (h + d, norm(h + d) * w_next) in one launch: the sublayer's output put
                                                back and the next site opened (the final norm after the last site);
                                                given two addends (an MoE's routed and shared outputs, `join="pair"`),
                                                `add2` adds both in the same launch

`add_rms(h, d, w, eps, **kw)` is the family's kernel group's (d None: no add), `add2(h, d1, d2, w, eps)` its two-addend
form; `kw` the launch's extra arguments (a programmatic dependent launch). One program a row: R and X.
`absorb`: the producer's last step taken into the close; the plain stream has none to take (D7).
"""

from __future__ import annotations

from engine.methods.ops.base import Props, Residual, Step, check_regime
from engine.methods.ops.registry import register


@register
class ResidualAdd(Residual):
    name = "residual.add"

    def __init__(self, add_rms, eps: float, add2=None, kw: dict | None = None):
        self.add_rms, self.add2, self.eps, self.kw = add_rms, add2, eps, dict(kw or {})

    def _scalars(self, w):
        return {"eps": self.eps, "kw": self.kw, "width": None if w is None else int(w.shape[-1])}

    def open(self, regime: str, device=None, norm=None) -> Step:
        check_regime(regime)

        def run(ctx, h):
            return self.add_rms(h, None, norm, self.eps, **self.kw)
        return Step(self.name, f"{self.name}.open/{regime}", run, Props(True, "R", True),
                    launches=(getattr(self.add_rms, "__qualname__", "add_rms"),), scalars=self._scalars(norm))

    def close(self, regime: str, device=None, absorb=None, next_norm=None) -> Step:
        check_regime(regime)
        if absorb is not None:
            raise ValueError("the plain stream takes no producer's step into its close")

        def run(ctx, h, d):
            if isinstance(d, tuple):
                if self.add2 is None:
                    raise ValueError("two addends and no two-addend kernel")
                return self.add2(h, d[0], d[1], next_norm, self.eps)
            return self.add_rms(h, d, next_norm, self.eps, **self.kw)
        launches = (getattr(self.add_rms, "__qualname__", "add_rms"),) + \
            ((getattr(self.add2, "__qualname__", "add2"),) if self.add2 is not None else ())
        return Step(self.name, f"{self.name}.close/{regime}", run, Props(True, "R", True), launches=launches,
                    scalars=self._scalars(next_norm))

    def bind(self, regime: str, device=None, rows: int | None = None) -> list:
        raise TypeError("a residual binds its open and its close at a site (`open`, `close`), each with its norm")
