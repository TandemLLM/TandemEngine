"""`residual.gated_hc`: hyper-connections over gated streams (ENG-500, R42; design D7, 3.3, 3.4).

The stream is S copies of the row ([M, S, H]). A site opens with one kernel that first puts the previous site's
output back (the pending inject), then mixes the streams by their gates and norms the mix (the site's input), and
gives the post gates its output will be put back with. The close launches nothing: it hands its output and the post
gates on as the pending inject, which the next site's open takes in (or, before a pre-site op that reads the stream,
`flush` puts it back alone). The head's open is the same kernel's head form (no post gates).

    ResidualGatedHC(group, eps, hc_eps, magnitude, streams)

    group.hc(h, pend, fn, base, scale, w, eps, hc_eps, mag, head=False) -> (x, post, h)   the open, three launches
    group.inject(h, y, post) -> h                                                           the inject alone

    start(regime)                         (ctx, e) -> h: the row's embedding as S streams
    open(regime, weights=(fn, base, scale), norm=w)
                                          (ctx, h, pend) -> (x, post, h)
    close(regime)                         (ctx, y, post) -> pend
    flush(regime)                         (ctx, h, pend) -> h (pend None: h as it is)
    head(regime, weights, norm)           (ctx, h, pend) -> x: the head's input

One program a row in every kernel (R, X: a chunk runs them at its rows).

The seam as the generic passes run it (engine/methods/passes/plan.py): the stream between sites is one value, and
    begin_step(regime, device, **begin)           (ctx, e) -> stream          the embedding rows into the stream
    open_step(regime, device, **site.open)        (ctx, stream) -> (x, carry, stream)   a site's input
    close_step(regime, device, **site.close)      (ctx, stream, y, carry) -> stream     its output put back
    pre_step(regime, device, step)                (ctx, stream) -> stream     a pre-site op's step on the stream
    end_step(regime, device, **end)               (ctx, stream) -> n          the head's input
Here the stream is (h, pend): the streams and the pending inject (None after a flush or at the start).
"""

from __future__ import annotations

from engine.methods.ops.base import Props, Residual, Step, check_regime
from engine.methods.ops.registry import register


@register
class ResidualGatedHC(Residual):
    name = "residual.gated_hc"

    def __init__(self, group, eps: float, hc_eps: float, magnitude: float, streams: int):
        self.G, self.eps, self.hc_eps, self.mag, self.S = group, eps, hc_eps, magnitude, int(streams)

    def _sc(self, **kw):
        return {"eps": self.eps, "hc_eps": self.hc_eps, "magnitude": self.mag, "streams": self.S, **kw}

    def start(self, regime: str, device=None) -> Step:
        check_regime(regime)
        S = self.S
        return Step(self.name, f"{self.name}.start/{regime}",
                    lambda ctx, e: e.unsqueeze(1).expand(-1, S, -1).contiguous(), Props(True, "R", True),
                    launches=("expand",), scalars=self._sc())

    def open(self, regime: str, device=None, weights=None, norm=None) -> Step:
        check_regime(regime)
        fn, base, scale = weights

        def run(ctx, h, pend):
            return self.G.hc(h, pend, fn, base, scale, norm, self.eps, self.hc_eps, self.mag)
        return Step(self.name, f"{self.name}.open/{regime}", run, Props(True, "R", True), launches=("hc",),
                    scalars=self._sc(width=int(norm.shape[-1])))

    def close(self, regime: str, device=None, absorb=None) -> Step:
        check_regime(regime)
        if absorb is not None:
            raise ValueError("the gated streams put an output back at the next open: nothing to absorb")
        return Step(self.name, f"{self.name}.close/{regime}", lambda ctx, y, post: (y, post), Props(True, "R", True),
                    scalars=self._sc())

    def flush(self, regime: str, device=None) -> Step:
        check_regime(regime)

        def run(ctx, h, pend):
            return h if pend is None else self.G.inject(h, pend[0], pend[1])
        return Step(self.name, f"{self.name}.flush/{regime}", run, Props(True, "R", True), launches=("inject",),
                    scalars=self._sc())

    def head(self, regime: str, device=None, weights=None, norm=None) -> Step:
        check_regime(regime)
        fn, base, scale = weights

        def run(ctx, h, pend):
            return self.G.hc(h, pend, fn, base, scale, norm, self.eps, self.hc_eps, self.mag, head=True)[0]
        return Step(self.name, f"{self.name}.head/{regime}", run, Props(True, "R", True), launches=("hc",),
                    scalars=self._sc(width=int(norm.shape[-1])))

    def bind(self, regime: str, device=None, rows: int | None = None) -> list:
        raise TypeError("a residual binds its open and its close at a site, each with its weights")

    # ------------------------------------------------------------------ the seam as the passes run it
    def begin_step(self, regime: str, device=None) -> Step:
        st = self.start(regime, device)
        return Step(self.name, f"{self.name}.begin/{regime}", lambda ctx, e: (st(ctx, e), None), st.props,
                    launches=st.launches, scalars=st.scalars, subs=(st,))

    def open_step(self, regime: str, device=None, weights=None, norm=None) -> Step:
        o = self.open(regime, device, weights, norm)

        def run(ctx, s):
            x, post, h = o(ctx, s[0], s[1])
            return x, post, (h, None)
        return Step(self.name, f"{self.name}.site/{regime}", run, o.props, launches=o.launches, scalars=o.scalars,
                    subs=(o,))

    def close_step(self, regime: str, device=None, absorb=None) -> Step:
        c = self.close(regime, device, absorb)
        return Step(self.name, c.name, lambda ctx, s, y, post: (s[0], c(ctx, y, post)), c.props, scalars=c.scalars,
                    subs=(c,))

    def pre_step(self, regime: str, device=None, step=None) -> Step:
        fl = self.flush(regime, device)
        return Step(self.name, f"{self.name}.pre/{regime}", lambda ctx, s: (step(ctx, fl(ctx, s[0], s[1])), None),
                    step.props, launches=fl.launches + step.launches, subs=(fl, step))

    def end_step(self, regime: str, device=None, weights=None, norm=None) -> Step:
        hd = self.head(regime, device, weights, norm)
        return Step(self.name, f"{self.name}.end/{regime}", lambda ctx, s: hd(ctx, s[0], s[1]), hd.props,
                    launches=hd.launches, scalars=hd.scalars, subs=(hd,))
