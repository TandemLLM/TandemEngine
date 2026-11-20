"""What an op's step reads of its call, made by hand for the op tests until the runtime makes it (ENG-498; the
interface is engine/methods/ops/base.py's):

    Named(st)      a family's state read by the ops' names: "k.2" is st.k[2], "conv.0" st.conv[0], ...
    Part(...)      one lane of a call: its state, staged device columns, row buffers, rows and slice
    Ctx(...)       the call: its regime, its lanes, whether it writes the state (a decode step)
    lfm_part(eng, st, M, key, sl)   a lane over LFM2.5's engine's own staging (its row buffers of that key)
"""

from __future__ import annotations

from dataclasses import dataclass, field


class Named:
    """A family's state by the ops' names: "<kind>.<layer>" is getattr(st, kind)[layer]."""

    def __init__(self, st):
        self.st = st

    def __getitem__(self, name: str):
        kind, layer = name.rsplit(".", 1)
        return getattr(self.st, kind)[int(layer)]

    @property
    def length(self) -> int:
        return self.st.length

    @property
    def cap(self) -> int:
        return self.st.cap


@dataclass
class Part:
    state: object
    d: dict
    rb: dict
    M: int
    sl: slice
    cls: dict = field(default_factory=dict)


@dataclass
class Ctx:
    regime: str
    parts: list
    write: bool = False
    trace: object = None


def lfm_part(eng, st, M: int, key=None, sl: slice | None = None) -> Part:
    """A lane over LFM2.5's engine's row buffers of `key` (staged by its own `stage` / `stage_rows`): the device
    columns, the conv layers' B * x rows as the scratch, the attention workspaces shared."""
    rb = eng._rows_buffers(M, key)
    rows = {"scratch": {f"bx.{li}": t for li, t in rb["bx"].items()}, "attn": rb["attn"]}
    return Part(Named(st), rb["d"], rows, M, sl if sl is not None else slice(0, M))
