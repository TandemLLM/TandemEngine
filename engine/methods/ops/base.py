"""The op interface (ENG-496, R20; design D1, D4, D7, D10, section 3.3).

An op is one kind of layer part. `bind(regime, device)` gives its steps for a regime:

    "row"     one row a lane (a decode step)
    "block"   up to 33 rows a lane, from 1 to 32 rows a call on the row kernels (a verify block, a joint pass)
    "chunk"   a prompt chunk (up to 4,096 rows)

A step is one unit the passes run: `step(ctx, *inputs)`. It owns every tensor operation it issues (D49): the passes
only call steps. Each step carries the properties of the kernels it bound (D4), which can depend on the weight and
on a knob, so they are computed when the step is bound, not declared by the op:

    block_invariant   a row's bits do not depend on the other rows of the call (required of every row and block step)
    cut               "R": a row's bits do not depend on how the prompt was cut into chunks or sub-batches;
                      "G": they are reproduced only by replaying the same cuts (the grid)
    chunk_equals_row  "X": the chunk kernel gives the row kernel's bits (stronger than R)

and how it meets several lanes (D9, set by the plan compiler, `lanes`): "once" over all the lanes' rows (a
stateless step on a block-invariant R kernel), or "each" a lane at a time on its own rows and state.

A residual op owns the seam (D7): `open` reads the stream for the next site, `close` puts a sublayer's output back
and opens the next site in the same launch; `absorb` takes the producer's last step into the close.

An op's state is declared (D10): its sections (recurrent tensors, kept whole) and views (position-indexed buffers,
kept by length on their token axis), named, in the order the op lists them, and its scratch rows for a block. The
generic state (engine/methods/passes/state.py) builds them.

What a step reads of its call (`ctx`, made by the runtime):

    ctx.regime, ctx.write    the regime; `write`: a decode step, whose stateful steps advance the state in place
    ctx.parts                the lanes of the call, in order; each `part` has
        part.state           its sequence's state: `part.state[name]` a section or view by its declared name,
                             `part.state.length`, `part.state.cap`
        part.d               its staged device columns (stage.py): "tok", "pos", "slot", "ctl", "anc", ...
        part.rb              its row buffers: outputs, `part.rb["scratch"][name]` the declared scratch rows, and a
                             place an op keeps per-buffer workspaces (`part.rb.setdefault(key, {})`)
        part.M, part.sl      its rows, and their slice of the call's rows
        part.start           the position of its first row: the state's length, or for a chunk of a window past
                             the earlier chunks of the same state (a stateful chunk step reads this, not the length)
        part.cls             its context classes by key (an attention kind's class), computed by the runtime
    ctx.trace                the launch recorder while the call is traced, else None
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar

REGIMES = ("row", "block", "chunk")
#: the token axis placeholder in a view's shape: the state's capacity there
ROWS = "rows"
#: the slot axis placeholder in a scratch entry's shape: the tiles the block's tree walk saves for a later row other
#: than the next one (tools/fn_seq_kernels `tree_ctl`'s count), at least one; a chain saves none
SLOTS = "slots"


@dataclass(frozen=True)
class Props:
    """D4's properties of a bound kernel or step."""
    block_invariant: bool = True
    cut: str = "R"                 # "R" or "G"
    chunk_equals_row: bool = False

    def __post_init__(self):
        if self.cut not in ("R", "G"):
            raise ValueError(f"cut is R or G, not {self.cut!r}")
        if self.chunk_equals_row and self.cut != "R":
            raise ValueError("chunk-equals-row (X) is stronger than R: a G kernel cannot claim it")

    def weakest(self, other: "Props") -> "Props":
        """The weaker of two (a step of several kernels has the weakest of them)."""
        return Props(self.block_invariant and other.block_invariant,
                     "G" if "G" in (self.cut, other.cut) else "R",
                     self.chunk_equals_row and other.chunk_equals_row)

    def as_dict(self) -> dict:
        return {"block_invariant": self.block_invariant, "cut": self.cut, "chunk_equals_row": self.chunk_equals_row}


ROW_KERNEL = Props(True, "R", False)


def _plain(v):
    """A bound scalar as the plan digest records it."""
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, (tuple, list)):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
    return repr(v) if type(v).__repr__ is not object.__repr__ else f"<{type(v).__name__}>"


@dataclass
class Step:
    """One bound unit of an op: `fn(ctx, *inputs)`. Its name, kernel names, bound scalars and properties are what
    the plan digest reads (D49)."""
    op: str
    name: str
    fn: Callable
    props: Props = ROW_KERNEL
    launches: tuple = ()
    scalars: dict = field(default_factory=dict)
    stateful: bool = False
    lanes: str = "once"
    #: the steps this one calls, in order (a composite: attention's projections once and its core a lane at a time)
    subs: tuple = ()

    def __call__(self, ctx, *inputs, **kw):
        with _step_scope(ctx, self.name):
            return self.fn(ctx, *inputs, **kw)

    def describe(self) -> dict:
        out = {"op": self.op, "name": self.name, "launches": list(self.launches), "scalars": _plain(self.scalars),
               "props": self.props.as_dict(), "stateful": self.stateful, "lanes": self.lanes}
        if self.subs:
            out["subs"] = [s.describe() for s in self.subs]
        return out


def composite(op: str, name: str, fn: Callable, subs, scalars: dict | None = None, stateful: bool = False,
              lanes: str = "once", props: "Props | None" = None) -> Step:
    """A step that calls `subs` (and only them, D49): its properties the weakest of theirs unless given."""
    subs = tuple(s for s in subs if s is not None)
    if props is None:
        props = ROW_KERNEL
        for s in subs:
            props = props.weakest(s.props)
    return Step(op, name, fn, props, launches=tuple(x for s in subs for x in s.launches), scalars=dict(scalars or {}),
                stateful=stateful or any(s.stateful for s in subs), lanes=lanes, subs=subs)


def _step_scope(ctx, name: str):
    """The recorder's step region when the call is traced (`ctx.trace`), else nothing."""
    rec = getattr(ctx, "trace", None) if ctx is not None else None
    return rec.step(name) if rec is not None else contextlib.nullcontext()


@dataclass(frozen=True)
class Section:
    """A recurrent tensor of the state, kept whole (a conv window, a recurrent matrix)."""
    name: str
    shape: tuple
    dtype: Any


@dataclass(frozen=True)
class View:
    """A position-indexed buffer, kept by length: `shape` holds ROWS at its token axis."""
    name: str
    shape: tuple
    dtype: Any

    @property
    def axis(self) -> int:
        if list(self.shape).count(ROWS) != 1:
            raise ValueError(f"view {self.name}: its shape {self.shape} names the token axis ({ROWS!r}) once")
        return list(self.shape).index(ROWS)

    def sized(self, cap: int) -> tuple:
        return tuple(cap if d == ROWS else d for d in self.shape)


@dataclass(frozen=True)
class StateDecl:
    """What an op keeps of a sequence: sections, views (in this order), and scratch rows a block needs
    (name -> (shape with ROWS for the block's rows or SLOTS for its saved slots, dtype)); `held`: (name, shape,
    dtype) buffers it keeps for the sequence between calls that are not its stored state (a parked commit's rows and
    their count): made with the state, outside its sections, views and snapshots."""
    sections: tuple = ()
    views: tuple = ()
    scratch: tuple = ()
    held: tuple = ()

    def __add__(self, other: "StateDecl") -> "StateDecl":
        return StateDecl(self.sections + other.sections, self.views + other.views, self.scratch + other.scratch,
                         self.held + other.held)

    def names(self) -> list[str]:
        return [s.name for s in self.sections] + [v.name for v in self.views]


EMPTY = StateDecl()


class Op:
    """One kind of layer part. A subclass sets `name` (its registry key, e.g. "attn.gqa") and implements `bind`;
    the rest has a default that means "none"."""

    name: ClassVar[str] = ""
    #: the op keeps state of a sequence: it runs a lane at a time in every regime (D9)
    stateful: ClassVar[bool] = False

    def weights(self) -> dict:
        """name -> bound weight (a tensor, a packed weight, a bank)."""
        return {}

    def state(self, cap: int) -> StateDecl:
        return EMPTY

    def columns(self) -> tuple:
        """The staging columns its steps read (engine/methods/passes/stage.py)."""
        return ()

    def column(self, name: str):
        """Its own definition of a column it names (a `stage.Column`), or None: the standard one."""
        return None

    def read_floor(self) -> int:
        """Rows past the length its kernels may touch (a sparse gather)."""
        return 0

    def bind(self, regime: str, device) -> list[Step]:
        raise NotImplementedError(f"{type(self).__name__}.bind")

    def commit(self, ctx, path: list[int]) -> None:
        """Move a verified path's rows into the state (a stateless op has nothing to move). A stateful op gives its
        commit as `commit_step() -> Step` run on the commit's context (engine/methods/passes/runtime.py `CommitCtx`:
        the state, the block's row buffers, the commit's device columns "idx", "src", "dst" and the op's own from
        `commit_columns() -> [(name, width, fill(path))]`), in the plan's order. An op whose commit parks the path's
        rows for the state's next call (`parks` true; its steps walk them in at their lane's entry) also gives
        `flush_step()` (walk them in now) and `drop_step()` (forget them), run on a context with the state only."""

    def reference(self, ctx, *inputs):
        """The arithmetic's definition in torch."""
        raise NotImplementedError(f"{type(self).__name__}.reference")

    def check(self, device) -> list[str]:
        """Its own checks (twin, cut, chunk-equals-row where claimed): the failures, empty when they pass."""
        return []

    def cost(self) -> dict:
        """Bytes read a row, launches a row, transient bytes a chunk row."""
        return {}

    def __repr__(self) -> str:
        return f"<{self.name or type(self).__name__}>"


class Residual(Op):
    """An op that owns the seam (D7): `open` gives the site's input from the stream, `close` puts a sublayer's output
    back and gives the next site's input in the same launch (`absorb`: the producer's last step taken in)."""

    def open(self, regime: str, device) -> Step:
        raise NotImplementedError(f"{type(self).__name__}.open")

    def close(self, regime: str, device, absorb: Step | None = None) -> Step:
        raise NotImplementedError(f"{type(self).__name__}.close")

    def bind(self, regime: str, device) -> list[Step]:
        return [self.open(regime, device), self.close(regime, device)]


def check_regime(regime: str) -> str:
    if regime not in REGIMES:
        raise ValueError(f"regime {regime!r}: one of {REGIMES}")
    return regime
