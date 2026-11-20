"""The plan (ENG-504, R28b; design D2, D7, D9, D49, section 3.4): a description is compiled for a regime into a plan of
bound steps, and its digest stands for the passes in a fingerprint.

A description is data (D2):

    Site(op, open={...}, close={...}, pre=(...), observers=(...))
        one sublayer op and the seam that joins it to the stream: the residual's arguments at this site's open (its
        norm, its mixer) and close (the next site's norm, a rank, an `absorb`), the pre-site ops that change the
        stream before it (a table lookup, image rows), the observers that read its input and output and write nothing
    Model(embed, residual, begin={...}, sites=[...], end={...}, head, pick, vocab, hidden, dtype, block_rows=32)
        the whole forward: the embedding, the residual op and its begin and end arguments, the flat list of sites, the
        head and the pick; `block_rows`: the most rows a block takes, alone or with other lanes' blocks in one pass.
        The block plan is compiled at that width and the runtime admits no wider block, so every property the plan
        claims holds at every width it runs (a family's drafter cuts at it: `max_rows`)

`compile(model, regime, device, rows)` binds every op for the regime (one step a part, in the forward's order) and
decides the lane mode (D9) of each op's step (the embedding, each site's op and observers, the head): "once" over
every lane's rows when its steps that run once are block-invariant and R (their kernels give a row the bits of its
lone call), else "each", the whole step a lane at a time inside the same pass. A stateful op's core runs a lane at a
time inside its step either way. The residual's seam steps must run once (a residual's kernel is R by its contract);
a plan whose seam would not is refused. `joint` (the `joint_verify` capability): some op that reads weights (a site's
op, the head) runs once over every lane's rows, so a pass of several lanes saves reads. The plan runs (`run`) the
forward's dataflow and nothing else: every tensor operation is a step's (D49), and the fan-out of an "each" step is a
step of its own ("lanes/<name>").

The digest (D49): the regime, the rows, and each step in order with its op, name, launches, bound scalars, properties,
lane mode and sub-steps. A pass edit then moves a family's fingerprint only when that family's plan changes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import torch

from engine.methods.ops.base import Props, Step, check_regime


@dataclass
class Site:
    op: object
    open: dict = field(default_factory=dict)
    close: dict = field(default_factory=dict)
    pre: tuple = ()
    observers: tuple = ()


@dataclass
class Model:
    embed: object
    residual: object
    sites: list
    head: object
    pick: object
    vocab: int
    hidden: int
    dtype: object = torch.bfloat16
    begin: dict = field(default_factory=dict)
    end: dict = field(default_factory=dict)
    block_rows: int = 32

    def ops(self) -> list:
        """Every op whose state and columns the passes build, in the forward's order."""
        out = [self.embed]
        for s in self.sites:
            out += list(s.pre) + [s.op]
        return out + [self.head]

    def state_decls(self, cap: int) -> list:
        return [op.state(cap) for op in self.ops()]

    def scratch(self, cap: int) -> list:
        return [x for d in self.state_decls(cap) for x in d.scratch]

    def rows_for(self, regime: str) -> int:
        return {"row": 1, "block": self.block_rows, "chunk": 4096}[check_regime(regime)]


@dataclass
class Bound:
    pre: list
    open: Step
    op: Step
    close: Step
    observers: list


def _walk(step: Step):
    yield step
    for s in step.subs:
        yield from _walk(s)


def lane_mode(step: Step) -> str:
    """D9: "once" when every step under it that runs once over all lanes' rows is block-invariant and R."""
    for s in _walk(step):
        if s.lanes == "once" and not s.stateful and not (s.props.block_invariant and s.props.cut == "R"):
            return "each"
    return "once"


def _fan_out(step: Step, nin: int) -> Step:
    """`step` a lane at a time: each lane's rows of its `nin` row inputs, its output rows put back in lane order."""
    def run(ctx, *a):
        parts = ctx.parts
        if len(parts) == 1:
            return step(ctx, *a)
        outs = []
        for p in parts:
            sub = _One(ctx, p)
            outs.append(step(sub, *[x[p.sl] if i < nin and torch.is_tensor(x) else x for i, x in enumerate(a)]))
        if all(o is None for o in outs):
            return None
        return torch.cat(outs)
    return Step("lanes", f"lanes/{step.name}", run, step.props, launches=step.launches, stateful=step.stateful,
                lanes="each", subs=(step,))


class _One:
    """A call's context narrowed to one lane (its rows from 0)."""

    def __init__(self, ctx, part):
        import copy
        self.regime, self.write, self.trace = ctx.regime, ctx.write, ctx.trace
        q = copy.copy(part)
        q.sl = slice(0, part.M)
        self.parts = [q]


class Plan:
    def __init__(self, regime: str, rows: int, embed: Step, begin: Step, sites: list, end: Step, head: Step, pick: Step):
        self.regime, self.rows = regime, rows
        for st in [begin, end] + [x for b in sites for x in list(b.pre) + [b.open, b.close]]:
            if lane_mode(st) != "once":
                raise ValueError(f"{st.name}: the residual's seam runs once over every lane's rows (block-invariant "
                                 "and R)")
        self.lanes: list = []

        def mode(step, nin):
            m = lane_mode(step)
            self.lanes.append((step.name, m))
            return step if m == "once" else _fan_out(step, nin)
        embed = mode(embed, 0)
        weighty = []
        for b in sites:
            b.op = mode(b.op, 1)
            weighty.append(self.lanes[-1][1])
            b.observers = [mode(o, 2) for o in b.observers]
        head = mode(head, 1)
        weighty.append(self.lanes[-1][1])
        self.joint = "once" in weighty
        self.embed, self.begin, self.sites, self.end, self.head, self.pick = embed, begin, sites, end, head, pick

    def steps(self) -> list:
        out = [self.embed, self.begin]
        for b in self.sites:
            out += list(b.pre) + [b.open, b.op] + list(b.observers) + [b.close]
        return out + [self.end, self.head, self.pick]

    def describe(self) -> dict:
        return {"regime": self.regime, "rows": self.rows, "steps": [s.describe() for s in self.steps()]}

    def digest(self) -> str:
        got = getattr(self, "_digest", None)
        if got is None:
            got = self._digest = hashlib.sha256(json.dumps(self.describe(), sort_keys=True).encode()).hexdigest()
        return got

    def run(self, ctx) -> None:
        """The forward over the call's lanes: each lane's logits, greedy tokens and final rows in its row buffers."""
        s = self.begin(ctx, self.embed(ctx))
        for b in self.sites:
            for pre in b.pre:
                s = pre(ctx, s)
            x, carry, s = b.open(ctx, s)
            y = b.op(ctx, x)
            for ob in b.observers:
                ob(ctx, x, y)
            s = b.close(ctx, s, y, carry)
        self.head(ctx, self.end(ctx, s))
        self.pick(ctx)


def compile(model: Model, regime: str, device=None, rows: int | None = None) -> Plan:
    check_regime(regime)
    R = rows if rows is not None else model.rows_for(regime)
    res = model.residual

    def one(op):
        return op.bind(regime, device, R)[0]
    sites = []
    for s in model.sites:
        sites.append(Bound([res.pre_step(regime, device, one(p)) for p in s.pre], res.open_step(regime, device, **s.open),
                           one(s.op), res.close_step(regime, device, **s.close), [one(o) for o in s.observers]))
    return Plan(regime, R, one(model.embed), res.begin_step(regime, device, **model.begin), sites,
                res.end_step(regime, device, **model.end), model.head.outputs(regime, device, R),
                model.pick.outputs(regime, device, R))


__all__ = ["Bound", "Model", "Plan", "Props", "Site", "compile", "lane_mode"]
