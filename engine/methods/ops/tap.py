"""`tap.rows`: the residual stream entering a site, copied out for a reader outside the model (a draft module that
reads the target's hidden rows); it writes nothing back (ENG-607 round 4 D5b).

    Tap(key)

    the step, every regime: (ctx, h) -> h itself, after each part's rows of `h` were copied into its sequence's sink
    (`part.state.taps`, a `TapSink`; None or absent: nothing is copied) at the positions part.start .. + M

WHY A PRE-SITE OP AND NOT A SITE'S OBSERVER. A site's observers (engine/methods/passes/plan.py `Site.observers`) are
handed the site's input and its output: on the plain stream that input is the stream's norm times the site's norm
weight (residual.add's open), never the stream. A reader of "layer k's output" needs the stream itself. A pre-site op
is handed the stream's rows (the residual's `pre_step`), and a step that returns them as they came leaves the stream,
its norm and their bits as they were, with no launch (residual.add `pre_step`: "when it returns h itself, the stream
is passed on as it was"). So the tap is an observer in what it does and a pre-site op in where it sits.

`tapped(model, at)` hands back the description with a tap before each site named in `at` (site index -> the sink's
key), after any pre-site op already there (site 0's image rows: the tap reads the stream the site reads). The seam
norm a pre-site op needs is the one that opens the site (the previous site's close, or the begin's); the tap never
uses it. The model itself is not changed: its plans and digests stay those of the description without taps.

The copy is a host-side index into the sink: a captured graph would freeze it, so a step under capture is refused.
In a block the rows are taken at part.start + row (a chain's positions); a tree's siblings share a position and the
sink keeps the last.
"""

from __future__ import annotations

import copy

import torch

from engine.methods.ops.base import Op, Props, Step, check_regime
from engine.methods.ops.registry import register


class TapSink:
    """Rows by key and position: `rows[key]` [cap, hidden] in the stream's dtype, `hi[key]` one past the sequence's
    last row. `put` is the tap's write (from at most `hi`: a write from an earlier row, a rollback's, ends the
    sequence there); `get(key, a, b)` the rows a .. b (a view)."""

    def __init__(self, keys, cap: int, hidden: int, device="cpu", dtype=torch.bfloat16,
                 ring: bool = False, on_chunk=None):
        self.keys = tuple(keys)
        self.cap = int(cap)
        self.ring = bool(ring)
        self.on_chunk = on_chunk
        self.rows = {k: torch.zeros(self.cap, int(hidden), device=device, dtype=dtype) for k in self.keys}
        self.hi = {k: 0 for k in self.keys}
        self.gen = 0

    def write_range(self, key, start: int, h: torch.Tensor) -> None:
        a, n = int(start), int(h.shape[0])
        b = a + n
        buf = self.rows[key]
        if n == 0:
            return
        if self.ring:
            if n > self.cap:
                drop = n - self.cap
                h = h[drop:]
                a += drop
                n = self.cap
            r0 = a % self.cap
            if r0 + n <= self.cap:
                buf[r0:r0 + n].copy_(h)
            else:
                first = self.cap - r0
                buf[r0:].copy_(h[:first])
                buf[:n - first].copy_(h[first:])
        else:
            if b > buf.shape[0]:
                raise ValueError(f"tap {key!r}: rows to {b} past the sink's {buf.shape[0]}")
            buf[a:b].copy_(h)
        self.hi[key] = b

    def get_range(self, key, a: int, b: int) -> torch.Tensor:
        a, b = int(a), int(b)
        n = b - a
        if n <= 0:
            return self.rows[key][:0]
        if not self.ring:
            return self.rows[key][a:b]
        if n > self.cap:
            raise ValueError(f"tap {key!r}: requested {n} rows exceeds ring cap {self.cap}")
        r0 = a % self.cap
        if r0 + n <= self.cap:
            return self.rows[key][r0:r0 + n]
        return torch.cat([self.rows[key][r0:], self.rows[key][:n - (self.cap - r0)]], dim=0)

    def put(self, key, start: int, h: torch.Tensor) -> None:
        a, b = int(start), int(start) + int(h.shape[0])
        buf = self.rows[key]
        if not self.ring and b > buf.shape[0]:
            raise ValueError(f"tap {key!r}: rows to {b} past the sink's {buf.shape[0]}")
        if a > self.hi[key]:
            raise ValueError(f"tap {key!r}: rows from {a} leave a gap after the {self.hi[key]} written")
        self.write_range(key, start, h)

    def get(self, key, a: int, b: int) -> torch.Tensor:
        if b > self.hi[key]:
            raise ValueError(f"tap {key!r}: rows to {b} asked, {self.hi[key]} written")
        return self.get_range(key, a, b)

    def reset(self) -> None:
        for k in self.keys:
            self.hi[k] = 0
        self.gen += 1


def sink_of(part):
    """The part's tap sink, or None."""
    return getattr(part.state, "taps", None)


@register
class Tap(Op):
    name = "tap.rows"

    def __init__(self, key, device_buf: bool = False):
        self.key = key
        self.device_buf = bool(device_buf)

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        key = self.key
        if self.device_buf:
            chunk = (regime == "chunk")

            def run_dev(ctx, h):
                cap = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
                for p in ctx.parts:
                    sink = sink_of(p)
                    if sink is not None and key in sink.rows:
                        rows_h = h[p.sl] if len(ctx.parts) > 1 else h[:int(p.M)]
                        slot_col = p.d.get("slot")
                        if not chunk and slot_col is not None and slot_col.numel() >= rows_h.shape[0]:
                            idx = slot_col[:rows_h.shape[0]].long()
                            if sink.ring:
                                idx = idx % sink.cap
                            sink.rows[key].index_copy_(0, idx, rows_h)
                            if not cap:
                                sink.hi[key] = int(p.start) + int(rows_h.shape[0])
                        else:
                            sink.write_range(key, int(p.start), rows_h)
                return h
            return [Step(self.name, f"{self.name}/{regime}", run_dev, Props(True, "R", True),
                         scalars={"key": str(key), "device_buf": True})]

        def run(ctx, h):
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"tap {key!r}: a graph capture would freeze the sink's index; run taps eager")
            for p in ctx.parts:
                sink = sink_of(p)
                if sink is not None and key in sink.rows:
                    sink.put(key, int(p.start), h[p.sl] if len(ctx.parts) > 1 else h[:int(p.M)])
            return h
        return [Step(self.name, f"{self.name}/{regime}", run, Props(True, "R", True), scalars={"key": str(key)})]


@register
class EndTap(Op):
    """Records post-final-norm hidden rows (`n`) before the head computes logits."""
    name = "tap.end"

    def __init__(self, key, device_buf: bool = False):
        self.key = key
        self.device_buf = bool(device_buf)

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        key = self.key

        def run(ctx, n):
            cap = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
            if not self.device_buf and cap:
                raise RuntimeError(f"tap {key!r}: a graph capture would freeze the sink's index; run taps eager")
            for p in ctx.parts:
                sink = sink_of(p)
                if sink is not None and key in sink.rows:
                    rows_n = n[p.sl] if len(ctx.parts) > 1 else n[:int(p.M)]
                    if self.device_buf and "slot" in p.d and p.d["slot"].numel() >= rows_n.shape[0]:
                        idx = p.d["slot"][:rows_n.shape[0]].long()
                        if sink.ring:
                            idx = idx % sink.cap
                        sink.rows[key].index_copy_(0, idx, rows_n)
                        if not cap:
                            sink.hi[key] = int(p.start) + int(rows_n.shape[0])
                    else:
                        sink.put(key, int(p.start), rows_n)
            return n
        scalars = {"key": str(key), **({"device_buf": True} if self.device_buf else {})}
        return [Step(self.name, f"{self.name}/{regime}", run, Props(True, "R", True), scalars=scalars)]


def site_norm(model, k: int):
    """The norm that opens site `k` on the plain stream: the previous site's close (`next_norm`), or the begin's."""
    if k == 0:
        return model.begin.get("norm")
    return model.sites[k - 1].close.get("next_norm")


def tapped(model, at: dict):
    """`model` with a tap before each site in `at` (site index -> key), after the site's own pre-site ops; a new Model
    and new Sites, the given ones untouched."""
    m = copy.copy(model)
    sites = list(model.sites)
    for k, key in sorted(at.items()):
        if not 0 <= int(k) < len(sites):
            raise ValueError(f"tap {key!r}: no site {k} (the model has {len(sites)})")
        s = copy.copy(sites[int(k)])
        seam = dict(s.pre_seam) if s.pre_seam else {"norm": site_norm(model, int(k))}
        if seam.get("norm") is None:
            raise ValueError(f"tap {key!r}: site {k} has no norm on its seam to name")
        s.pre, s.pre_seam = tuple(s.pre) + (Tap(key),), seam
        sites[int(k)] = s
    m.sites = sites
    return m


__all__ = ["Tap", "TapSink", "sink_of", "site_norm", "tapped"]
