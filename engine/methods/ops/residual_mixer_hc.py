"""`residual.mixer_hc`: hyper-connection streams with low-rank mixers (ENG-500, R42; design D7, 3.3).

The stream is hc copies of the row, flat ([M, hc H]). A site's input is its mixer's output: the streams normed per
copy with weight (1 + w), their down projection with the inject logits beside it (`down_inject`, rank R + hc), and
the up half: x = mean over the copies of sigmoid(up(silu(down / hc))) * the normed streams. The close puts the
sublayer's output back into every copy, weighted by 2 sigmoid(inject / hc), and norms the streams for the next site
in the same launch; it can take the MoE's combine into that launch (`absorb`). The head's input is the final mixer
without an inject.

    ResidualMixerHC(hidden, streams, eps, fused_mix=False)

    start(regime, norm)                   (ctx, h) -> n            the streams normed (the first site, after a pre-site
                                                                   op that changed the stream, before the head)
    open(regime, down, up)                (ctx, n) -> (x, di)      the mixer; di (fp32) is carried to the close
    close(regime, rank, next_norm, absorb=None)
                                          (ctx, h, out, di) -> (h, n)     n None where `next_norm` is None
                                          absorb: (ctx, h, (yd, ids, wts), di) -> (h, n), the combine in the launch
    final(regime, down, up)               (ctx, n) -> x            the head's mixer

On a device the shared kernels, unchanged: tools/fn_kernels `hc_norm`, `gemv` (or `gemv_mix` and `mix_up_a` for int8
mixers with `fused_mix`, one launch fewer and the same bits), `mix_up`, `inject_norm`, `combine_inject_norm`. Off a
device the torch references below, which take the roundings those kernels document, a row at a time; `gemv` has its
own host branch.
One program a row (R, X: a chunk runs them at its rows unless its family hands in its prompt kernels with its landing).

The seam as the generic passes run it (engine/methods/passes/plan.py): the stream between sites is one value, and
    begin_step(regime, device, **begin)           (ctx, e) -> stream          the embedding rows into the stream
    open_step(regime, device, **site.open)        (ctx, stream) -> (x, carry, stream)   a site's input
    close_step(regime, device, **site.close)      (ctx, stream, y, carry) -> stream     its output put back
    pre_step(regime, device, step)                (ctx, stream) -> stream     a pre-site op's step on the stream
    end_step(regime, device, **end)               (ctx, stream) -> n          the head's input
Here the stream is (h, n), n None where the last close made no norm (a pre-site op follows): the next open norms the
streams first. The begin is the embedding row repeated over the streams.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from engine.methods.ops.base import Props, Residual, Step, check_regime
from engine.methods.ops.registry import register


def _w(w) -> torch.Tensor:
    """A mixer weight [N, K] as fp32: int8 rows (`q`, `s`) dequantised, an fp16 matrix as it is."""
    return w.dequant().float() if hasattr(w, "q") else w.float()


def _rows(fn, *xs):
    """`fn` a row at a time, the rows stacked: a CPU's vector math may round a value by where it sits in the vector,
    and a library product may change a row's bits with the call's row count."""
    outs = [fn(*(x[i:i + 1] for x in xs)) for i in range(xs[0].shape[0])]
    return torch.cat(outs)


def _hc_norm_row(x, w, group, eps):
    v = x.float().view(x.shape[0], -1, group)
    y = (v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps)).view(x.shape) * (1 + w.float())
    return y.to(x.dtype)


def hc_norm_reference(x: torch.Tensor, w: torch.Tensor, group: int, eps: float) -> torch.Tensor:
    return _rows(lambda r: _hc_norm_row(r, w, group, eps), x)


def mix_up_reference(d: torch.Tensor, n: torch.Tensor, w_up, hc: int) -> torch.Tensor:
    wu = _w(w_up)

    def row(dr, nr):
        a = F.silu(dr[:, :wu.shape[1]].to(torch.bfloat16).float() / hc).to(torch.bfloat16)
        u = a.float() @ wu.T
        return (torch.sigmoid(u) * nr.float()).view(1, hc, -1).mean(1).to(torch.bfloat16)
    return _rows(row, d, n)


def inject_norm_reference(h0, out, d, R: int, w, hc: int, eps: float):
    def row(hr, outr, dr):
        inj = 2 * torch.sigmoid(dr[:, R:R + hc].to(torch.bfloat16).float() / hc)
        prod = (outr.float()[:, None, :] * inj[:, :, None]).to(torch.bfloat16)
        return (hr.float() + prod.float().reshape(hr.shape)).to(torch.bfloat16)
    h = _rows(row, h0, out, d)
    return h, (hc_norm_reference(h, w, h.shape[1] // hc, eps) if w is not None else None)


@register
class ResidualMixerHC(Residual):
    name = "residual.mixer_hc"

    def __init__(self, hidden: int, streams: int, eps: float, fused_mix: bool = False):
        self.H, self.hc, self.eps, self.fused_mix = int(hidden), int(streams), eps, bool(fused_mix)

    @staticmethod
    def _host(device) -> bool:
        return device is None or torch.device(device).type != "cuda"

    def _sc(self, **kw):
        return {"hidden": self.H, "streams": self.hc, "eps": self.eps, "fused_mix": self.fused_mix, **kw}

    def start(self, regime: str, device=None, norm=None) -> Step:
        check_regime(regime)
        H, eps = self.H, self.eps
        if self._host(device):
            def run(ctx, h):
                return hc_norm_reference(h, norm, H, eps)
        else:
            from tools import fn_kernels as K

            def run(ctx, h):
                return K.hc_norm(h, norm, H, eps)
        return Step(self.name, f"{self.name}.start/{regime}", run, Props(True, "R", True), launches=("hc_norm",),
                    scalars=self._sc())

    def _mix(self, device, down, up):
        hc = self.hc
        if self._host(device):
            from tools import fn_kernels as K

            def mix(n):
                di = K.gemv(n, down)
                return mix_up_reference(di, n, up, hc), di
            return mix, ("gemv", "mix_up")
        from tools import fn_kernels as K
        int8 = hasattr(down, "q") and hasattr(up, "q") and down.q.dtype == torch.int8 and up.q.dtype == torch.int8
        if self.fused_mix and int8:
            def mix(n):
                di, a = K.gemv_mix(n, down, up.q.shape[1], hc)
                return K.mix_up_a(a, n, up, hc), di
            return mix, ("gemv_mix", "mix_up_a")

        def mix(n):
            di = K.gemv(n, down)
            return K.mix_up(di, n, up, hc), di
        return mix, ("gemv", "mix_up")

    def open(self, regime: str, device=None, down=None, up=None) -> Step:
        check_regime(regime)
        mix, launches = self._mix(device, down, up)
        return Step(self.name, f"{self.name}.open/{regime}", lambda ctx, n: mix(n), Props(True, "R", True),
                    launches=launches, scalars=self._sc())

    def final(self, regime: str, device=None, down=None, up=None) -> Step:
        check_regime(regime)
        mix, launches = self._mix(device, down, up)
        return Step(self.name, f"{self.name}.final/{regime}", lambda ctx, n: mix(n)[0], Props(True, "R", True),
                    launches=launches, scalars=self._sc())

    def close(self, regime: str, device=None, absorb=None, rank: int = 0, next_norm=None) -> Step:
        check_regime(regime)
        hc, eps, R = self.hc, self.eps, int(rank)
        host = self._host(device)
        if absorb is not None:
            comb = absorb.bind(regime, device)[0]
            if host:
                def run(ctx, h, parts, di):
                    yd, ids, wts = parts
                    return inject_norm_reference(h, comb(ctx, yd, ids, wts), di, R, next_norm, hc, eps)
            else:
                from tools import fn_kernels as K

                def run(ctx, h, parts, di):
                    yd, ids, wts = parts
                    return K.combine_inject_norm(h, yd, ids, wts, di, R, next_norm, hc, eps)
            return Step(self.name, f"{self.name}.close/{regime}", run, Props(True, "R", True),
                        launches=("combine_inject_norm",), scalars=self._sc(rank=R, absorb=absorb.name))
        if host:
            def run(ctx, h, out, di):
                return inject_norm_reference(h, out, di, R, next_norm, hc, eps)
        else:
            from tools import fn_kernels as K

            def run(ctx, h, out, di):
                return K.inject_norm(h, out, di, R, next_norm, hc, eps)
        return Step(self.name, f"{self.name}.close/{regime}", run, Props(True, "R", True), launches=("inject_norm",),
                    scalars=self._sc(rank=R))

    def bind(self, regime: str, device=None, rows: int | None = None) -> list:
        raise TypeError("a residual binds its open and its close at a site, each with its weights")

    # ------------------------------------------------------------------ the seam as the passes run it
    def begin_step(self, regime: str, device=None) -> Step:
        check_regime(regime)
        hc = self.hc
        return Step(self.name, f"{self.name}.begin/{regime}", lambda ctx, e: (e.repeat(1, hc), None),
                    Props(True, "R", True), launches=("repeat",), scalars=self._sc())

    def open_step(self, regime: str, device=None, norm=None, down=None, up=None) -> Step:
        start, mix = self.start(regime, device, norm), self.open(regime, device, down, up)

        def run(ctx, s):
            h, n = s
            if n is None:
                n = start(ctx, h)
            x, di = mix(ctx, n)
            return x, di, (h, n)
        return Step(self.name, f"{self.name}.site/{regime}", run, Props(True, "R", True), subs=(start, mix),
                    launches=start.launches + mix.launches, scalars=self._sc())

    def close_step(self, regime: str, device=None, absorb=None, rank: int = 0, next_norm=None) -> Step:
        c = self.close(regime, device, absorb, rank, next_norm)
        return Step(self.name, c.name, lambda ctx, s, y, di: c(ctx, s[0], y, di), c.props, launches=c.launches,
                    scalars=c.scalars, subs=(c,))

    def pre_step(self, regime: str, device=None, step=None) -> Step:
        check_regime(regime)
        return Step(self.name, f"{self.name}.pre/{regime}", lambda ctx, s: (step(ctx, s[0]), None),
                    step.props, launches=step.launches, subs=(step,))

    def end_step(self, regime: str, device=None, norm=None, down=None, up=None) -> Step:
        start, fin = self.start(regime, device, norm), self.final(regime, device, down, up)

        def run(ctx, s):
            h, n = s
            return fin(ctx, start(ctx, h) if n is None else n)
        return Step(self.name, f"{self.name}.end/{regime}", run, Props(True, "R", True), subs=(start, fin),
                    launches=start.launches + fin.launches, scalars=self._sc())
