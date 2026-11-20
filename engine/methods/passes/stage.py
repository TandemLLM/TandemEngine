"""Staging (ENG-504, R28a; design 3.5): a block's tree walk on the host, once, and the control columns of its rows,
built from the union of the ops' columns into one pinned buffer copied to the device in one launch.

    walk(tokens, parents, length, delta=0) -> Walk      the block in DFS pre-order: each row's path from the block's
                                                         first row and its depth (row 0 sits at the state's length)
    columns(ops) -> [Column]                             the columns the plan's ops read, each named once
    row_buffers(cols, M, device, ...) -> dict            the buffers of an M-row call: the control image on the host
                                                         and the device ("h", "d": one view a column), the outputs
                                                         (logits, greedy tokens and their pinned copy, the final
                                                         rows), the ops' scratch rows, their workspaces
    stage(rb, cols, w)                                   the walk's columns into the host image, then one copy

The standard columns, which an op names and does not define: "tok" the row's token, "pos" its position (length +
depth + delta), "slot" its cache row (length + its row), "ctl" (visible keys, block start), "anc" (the cache rows of
its path, by depth; the entries past the path are left as they are and never read). An op defines its own columns
(`op.column(name) -> Column`): a window's sources, a recurrent mixer's (load, save) control. Two ops that define one
name differently are refused. The int64 columns sit first, then the int32 ones, in the order the ops name them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

INT64, INT32 = "int64", "int32"


@dataclass
class Walk:
    tokens: list
    parents: list
    length: int
    paths: list
    depth: np.ndarray
    delta: int = 0

    @property
    def M(self) -> int:
        return len(self.tokens)


def walk(tokens, parents, length: int, delta: int = 0) -> Walk:
    if len(tokens) != len(parents):
        raise ValueError(f"{len(tokens)} tokens for {len(parents)} parents")
    paths: list = []
    for i, p in enumerate(parents):
        if p >= i:
            raise ValueError(f"row {i}: parent {p} is not before it (DFS pre-order)")
        if p < 0 and i:
            raise ValueError(f"row {i}: a block has one root, row 0")
        paths.append([i] if p < 0 else paths[p] + [i])
    return Walk([int(t) for t in tokens], [int(p) for p in parents], int(length), paths,
                np.asarray([len(pa) - 1 for pa in paths], dtype=np.int64), int(delta))


class Column:
    """A staged column: its dtype, its width (values a row; 1: a flat [M] column) and its fill from the walk.
    `partial`: the fill writes only some entries (`fill(view, walk)` writes into the host view itself)."""

    def __init__(self, name: str, dtype: str, width: int, fill, partial: bool = False):
        if dtype not in (INT64, INT32):
            raise ValueError(f"column {name}: dtype {dtype!r}")
        self.name, self.dtype, self.width, self.fill, self.partial = name, dtype, int(width), fill, partial

    def key(self) -> tuple:
        return (self.name, self.dtype, self.width, getattr(self.fill, "__qualname__", repr(self.fill)))


def anc_fill(view, w: Walk):
    """Each row's path's cache rows by depth; the entries past its path are left as they are (never read)."""
    for i, pa in enumerate(w.paths):
        view[i, :len(pa)] = w.length + np.asarray(pa)


STANDARD = {
    "tok": lambda: Column("tok", INT64, 1, lambda w: np.asarray(w.tokens, dtype=np.int64)),
    "pos": lambda: Column("pos", INT64, 1, lambda w: w.length + w.depth + w.delta),
    "slot": lambda: Column("slot", INT64, 1, lambda w: w.length + np.arange(w.M)),
    "ctl": lambda: Column("ctl", INT32, 2, lambda w: np.stack([w.length + w.depth + 1,
                                                               np.full(w.M, w.length)], 1)),
    "anc": lambda: Column("anc", INT32, 33, anc_fill, partial=True),
}


def columns(ops) -> list[Column]:
    """The columns the ops name, each defined once (an op's own definition, else the standard one)."""
    got: dict = {}
    for op in ops:
        for name in op.columns():
            col = op.column(name) if hasattr(op, "column") else None
            if col is None:
                if name not in STANDARD:
                    raise ValueError(f"{op!r} names the column {name!r}, which nothing defines")
                col = STANDARD[name]()
            have = got.get(name)
            if have is not None and have.key() != col.key():
                raise ValueError(f"the column {name!r} is defined twice, differently ({have.key()} and {col.key()})")
            got.setdefault(name, col)
    order = list(got.values())
    return [c for c in order if c.dtype == INT64] + [c for c in order if c.dtype == INT32]


class _NoEvent:
    def record(self) -> None:
        pass

    def synchronize(self) -> None:
        pass


def _event(dev):
    return torch.cuda.Event() if dev.type == "cuda" else _NoEvent()


def row_buffers(cols: list[Column], M: int, device, vocab: int, hidden: int, dtype, scratch=()) -> dict:
    """An M-row call's buffers. `scratch`: the ops' (name, shape with ROWS, dtype) rows."""
    from engine.methods.ops.base import ROWS
    dev = torch.device(device)
    n64 = sum(M * c.width for c in cols if c.dtype == INT64)
    n32 = sum(M * c.width for c in cols if c.dtype == INT32)
    n32 += n32 % 2
    nb = 8 * n64 + 4 * n32

    def views(b):
        i64 = b[:8 * n64].view(torch.int64)
        i32 = b[8 * n64:].view(torch.int32)
        out, k64, k32 = {}, 0, 0
        for c in cols:
            src, k = (i64, k64) if c.dtype == INT64 else (i32, k32)
            v = src[k:k + M * c.width]
            out[c.name] = v if c.width == 1 else v.view(M, c.width)
            if c.dtype == INT64:
                k64 += M * c.width
            else:
                k32 += M * c.width
        return out
    pin = dev.type == "cuda"
    hbuf = torch.zeros(nb, dtype=torch.uint8, pin_memory=pin)
    dbuf = torch.zeros(nb, dtype=torch.uint8, device=dev)
    copied = _event(dev)
    copied.record()
    return {"M": M, "hbuf": hbuf, "dbuf": dbuf, "h": views(hbuf), "d": views(dbuf), "copied": copied,
            "logits": torch.zeros(M, vocab, dtype=torch.float32, device=dev),
            "next": torch.zeros(M, dtype=torch.long, device=dev),
            "next_h": torch.zeros(M, dtype=torch.long, pin_memory=pin),
            "hidden": torch.zeros(M, hidden, dtype=dtype, device=dev),
            "scratch": {name: torch.zeros(*(M if d == ROWS else d for d in shape), dtype=dt, device=dev)
                        for name, shape, dt in scratch},
            "attn": {}}


def stage(rb: dict, cols: list[Column], w: Walk) -> None:
    """The walk's columns into the host image (after the previous call's copy left it), then one copy to the device."""
    if w.M != rb["M"]:
        raise ValueError(f"a block of {w.M} rows into buffers of {rb['M']}")
    rb["copied"].synchronize()
    h = rb["h"]
    for c in cols:
        view = h[c.name].numpy()
        if c.partial:
            c.fill(view, w)
        else:
            view[:] = c.fill(w)
    rb["dbuf"].copy_(rb["hbuf"], non_blocking=True)
    rb["copied"].record()
