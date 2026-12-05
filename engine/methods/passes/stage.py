"""Staging (ENG-504, R28a; design 3.5): a block's tree walk on the host, once, and the control columns of its rows,
built from the union of the ops' columns into one pinned buffer copied to the device in one launch.

    walk(tokens, parents, length, delta=0) -> Walk      the block in DFS pre-order: each row's path from the block's
                                                         first row and its depth (row 0 sits at the state's length)
    chain(tokens, length, delta=0) -> Walk               a prompt chunk: a chain, its paths never built (a chunk of
                                                         4,096 rows would hold 8 million entries); `chain_window`
                                                         gives a window's sources in closed form
    columns(ops, chunk=False) -> [Column]                the columns the plan's ops read, each named once (for a
                                                         chunk without the rows-only ones: the ancestors)
    row_buffers(cols, M, device, ...) -> dict            the buffers of an M-row call: the control image on the host
                                                         and the device ("h", "d": one view a column), the outputs
                                                         (logits, greedy tokens and their pinned copy, the final
                                                         rows), the ops' scratch rows, their workspaces
    saved_slots(w) -> int                                the tiles a walk saves for a later row other than the next
                                                         one (tools/fn_seq_kernels `tree_ctl`'s count; a chain none)
    scratch_shape(shape, M, slots), scratch_bytes(scratch, M, slots)
                                                         a scratch entry in an M-row call's buffers: ROWS the call's
                                                         rows, SLOTS the saved slots, at least one tile; the bytes
                                                         `row_buffers` allocates for them (a lane's constant)
    fit_slots(rb, scratch, slots)                        the buffers' SLOTS entries grown to a walk that saves more
    lane_backing(R, device, ...) -> dict                 a lane's one slab at its widest width R: the outputs and
                                                         every scratch entry whose rows lead (or that has none)
    lane_view(cols, M, device, backing, scratch) -> dict an M-row call's buffers over its lane's slab: the outputs
                                                         and those scratch entries its first M rows (contiguous
                                                         views), a scratch entry whose rows do not lead its own; the
                                                         control image its own
    grow_backing(backing, scratch, slots) -> bool        the slab's SLOTS entries grown to `slots` tiles
    lane_bytes(cols, R, vocab, hidden, dtype, scratch, slots)
                                                         the bytes a lane's slab and its views at every width hold
    stage(rb, cols, w)                                   the walk's columns into the host image, then one copy
    chunk_buffers(cols, M, device) -> dict               a chunk's control image on the host and the device only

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
    paths: list | None
    depth: np.ndarray
    delta: int = 0
    #: a chain (a prompt chunk): row i's parent is row i - 1, and `paths` is None
    chain: bool = False

    @property
    def M(self) -> int:
        return len(self.tokens)


def chain(tokens, length: int, delta: int = 0) -> Walk:
    M = len(tokens)
    return Walk([int(t) for t in tokens], list(range(-1, M - 1)), int(length), None, np.arange(M, dtype=np.int64),
                int(delta), chain=True)


def chain_window(M: int, S: int) -> np.ndarray:
    """A chain's window sources [M, S] int32: row i's input at distance S .. 1 is row i - d where that is in the chain,
    else -1 - the state column (the state's S columns, the last the newest) — what a tree walk gives a chain."""
    i = np.arange(M)[:, None]
    d = np.arange(S, 0, -1)[None, :]
    return np.where(i - d >= 0, i - d, -1 - (S - (d - i))).astype(np.int32)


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
    `partial`: the fill writes only some entries (`fill(view, walk)` writes into the host view itself). `rows_only`: a
    block's column no chunk step reads (the ancestors: a chunk's paths are as long as the chunk)."""

    def __init__(self, name: str, dtype: str, width: int, fill, partial: bool = False, rows_only: bool = False):
        if dtype not in (INT64, INT32):
            raise ValueError(f"column {name}: dtype {dtype!r}")
        self.name, self.dtype, self.width, self.fill, self.partial = name, dtype, int(width), fill, partial
        self.rows_only = bool(rows_only)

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
    "anc": lambda: Column("anc", INT32, 33, anc_fill, partial=True, rows_only=True),
}


def columns(ops, chunk: bool = False) -> list[Column]:
    """The columns the ops name, each defined once (an op's own definition, else the standard one); for a chunk,
    without the rows-only ones."""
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
    order = [c for c in got.values() if not (chunk and c.rows_only)]
    return [c for c in order if c.dtype == INT64] + [c for c in order if c.dtype == INT32]


class _NoEvent:
    def record(self) -> None:
        pass

    def synchronize(self) -> None:
        pass


def _event(dev):
    return torch.cuda.Event() if dev.type == "cuda" else _NoEvent()


def _control(cols: list[Column], M: int, dev) -> dict:
    """The control image of M rows: one pinned host buffer and its device twin, a view a column."""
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
    return {"M": M, "hbuf": hbuf, "dbuf": dbuf, "h": views(hbuf), "d": views(dbuf), "copied": copied}


def chunk_buffers(cols: list[Column], M: int, device) -> dict:
    """A chunk's control image (its outputs are the pass's own tensors: the final rows, the head's logits)."""
    return _control(cols, M, torch.device(device))


def saved_slots(w: Walk) -> int:
    """The tiles the walk saves for a later row other than the next one: the count of the shared delta-rule kernels'
    tree control (tools/fn_seq_kernels `tree_ctl`), whose save indices the tiles hold; a chain saves none."""
    if w.chain:
        return 0
    from tools import fn_seq_kernels as SK
    return int(SK.tree_ctl(w.parents)[1])


def scratch_shape(shape, M: int, slots: int = 0) -> tuple:
    """A scratch entry's shape in an M-row call's buffers: ROWS the call's rows, SLOTS `slots` tiles, at least one (a
    chain's block saves none and its kernels still take a tile)."""
    from engine.methods.ops.base import ROWS, SLOTS
    n = max(1, int(slots))
    return tuple(M if d == ROWS else n if d == SLOTS else d for d in shape)


def scratch_bytes(scratch, M: int, slots: int = 0) -> int:
    """The bytes an M-row call's buffers hold for the ops' scratch (name, shape, dtype) when its walks save at most
    `slots` tiles (0: chains): what `row_buffers` and `fit_slots` allocate."""
    return sum(int(np.prod(scratch_shape(shape, M, slots))) * torch.empty(0, dtype=dt).element_size()
               for _, shape, dt in scratch)


def row_buffers(cols: list[Column], M: int, device, vocab: int, hidden: int, dtype, scratch=(),
                slots: int = 0) -> dict:
    """An M-row call's buffers. `scratch`: the ops' (name, shape with ROWS or SLOTS, dtype) rows; `slots`: the tiles
    the first walk saves (`rb["slots"]` the tiles held, at least one)."""
    dev = torch.device(device)
    pin = dev.type == "cuda"
    return {**_control(cols, M, dev),
            "logits": torch.zeros(M, vocab, dtype=torch.float32, device=dev),
            "next": torch.zeros(M, dtype=torch.long, device=dev),
            "next_h": torch.zeros(M, dtype=torch.long, pin_memory=pin),
            "hidden": torch.zeros(M, hidden, dtype=dtype, device=dev),
            "scratch": {name: torch.zeros(*scratch_shape(shape, M, slots), dtype=dt, device=dev)
                        for name, shape, dt in scratch},
            "slots": max(1, int(slots)),
            "attn": {}}


def rows_lead(shape) -> bool:
    """A scratch entry a lane's slab holds for every width: ROWS its first axis and nowhere else (a width's rows are
    the slab's first rows, one contiguous view), or no ROWS at all (the slab's tensor whole)."""
    from engine.methods.ops.base import ROWS
    shape = tuple(shape)
    return ROWS not in shape or (shape[0] == ROWS and ROWS not in shape[1:])


def lane_backing(R: int, device, vocab: int, hidden: int, dtype, scratch=(), slots: int = 0) -> dict:
    """A lane's slab: its outputs at its widest width `R` and the scratch entries `rows_lead` takes, SLOTS `slots`
    tiles (at least one). A lane runs one width at a time (a block's commit lands before its next pass), so every
    width's buffers are views of it: one slab a lane, not one a width."""
    dev = torch.device(device)
    pin = dev.type == "cuda"
    return {"M": int(R),
            "logits": torch.zeros(R, vocab, dtype=torch.float32, device=dev),
            "next": torch.zeros(R, dtype=torch.long, device=dev),
            "next_h": torch.zeros(R, dtype=torch.long, pin_memory=pin),
            "hidden": torch.zeros(R, hidden, dtype=dtype, device=dev),
            "scratch": {name: torch.zeros(*scratch_shape(shape, R, slots), dtype=dt, device=dev)
                        for name, shape, dt in scratch if rows_lead(shape)},
            "slots": max(1, int(slots))}


def _lane_entry(backing: dict, name: str, shape, M: int):
    from engine.methods.ops.base import ROWS
    t = backing["scratch"][name]
    return t[:M] if ROWS in tuple(shape) else t


def lane_view(cols: list[Column], M: int, device, backing: dict, scratch=()) -> dict:
    """An M-row call's buffers over its lane's slab (`lane_backing`): the outputs' first M rows, the scratch entries
    the slab holds as its first M rows (ROWS) or whole (no ROWS), each exactly the shape `row_buffers` gives an M-row
    call; a scratch entry whose rows do not lead its own tensor; its own control image and workspaces. A one-row
    call (a decode step) keeps outputs of its own (one row each): a plain step's logits, picks and final rows never
    alias a block's, whichever ran last."""
    dev = torch.device(device)
    if M > backing["M"]:
        raise ValueError(f"a call of {M} rows over a lane's slab of {backing['M']}")
    sc = {}
    for name, shape, dt in scratch:
        if name in backing["scratch"]:
            sc[name] = _lane_entry(backing, name, shape, M)
        else:
            sc[name] = torch.zeros(*scratch_shape(shape, M, backing["slots"]), dtype=dt, device=dev)
    if M == 1:
        pin = dev.type == "cuda"
        out = {"logits": torch.zeros_like(backing["logits"][:1]), "next": torch.zeros_like(backing["next"][:1]),
               "next_h": torch.zeros(1, dtype=torch.long, pin_memory=pin),
               "hidden": torch.zeros_like(backing["hidden"][:1])}
    else:
        out = {k: backing[k][:M] for k in ("logits", "next", "next_h", "hidden")}
    return {**_control(cols, M, dev), **out, "scratch": sc, "slots": backing["slots"], "attn": {}}


def grow_backing(backing: dict, scratch, slots: int) -> bool:
    """The slab's SLOTS entries grown to `slots` tiles when they hold fewer, never shrunk (new tensors: the caller
    rebinds every view of the lane). True when they grew."""
    if slots <= backing["slots"]:
        return False
    from engine.methods.ops.base import SLOTS
    dev = backing["logits"].device
    for name, shape, dt in scratch:
        if SLOTS in tuple(shape) and name in backing["scratch"]:
            backing["scratch"][name] = torch.zeros(*scratch_shape(shape, backing["M"], slots), dtype=dt, device=dev)
    backing["slots"] = int(slots)
    return True


def refit_view(rb: dict, backing: dict, scratch) -> None:
    """A lane's view rebound to its slab after `grow_backing`: its SLOTS entries the slab's (or its own, grown)."""
    from engine.methods.ops.base import SLOTS
    dev = backing["logits"].device
    for name, shape, dt in scratch:
        if SLOTS not in tuple(shape):
            continue
        if name in backing["scratch"]:
            rb["scratch"][name] = _lane_entry(backing, name, shape, rb["M"])
        else:
            rb["scratch"][name] = torch.zeros(*scratch_shape(shape, rb["M"], backing["slots"]), dtype=dt, device=dev)
    rb["slots"] = backing["slots"]


def _control_bytes(cols: list[Column], M: int) -> int:
    n64 = sum(M * c.width for c in cols if c.dtype == INT64)
    n32 = sum(M * c.width for c in cols if c.dtype == INT32)
    n32 += n32 % 2
    return 2 * (8 * n64 + 4 * n32)


def lane_bytes(cols: list[Column], R: int, vocab: int, hidden: int, dtype, scratch=(), slots: int = 0) -> int:
    """The bytes a lane's buffers hold once it has run every width 1 .. R: its slab (`lane_backing`) once, the decode
    step's own one-row outputs, and each width's control image and the scratch entries whose rows do not lead."""
    h = torch.empty(0, dtype=dtype).element_size()
    lead = [x for x in scratch if rows_lead(x[1])]
    rest = [x for x in scratch if not rows_lead(x[1])]
    return ((R + 1) * (vocab * 4 + 16 + hidden * h) + scratch_bytes(lead, R, slots)
            + sum(_control_bytes(cols, M) + scratch_bytes(rest, M, slots) for M in range(1, R + 1)))


def fit_slots(rb: dict, scratch, slots: int) -> bool:
    """The buffers' SLOTS entries grown to `slots` tiles when they hold fewer, never shrunk. They are new tensors, so a
    graph captured on the old ones is keyed by the old count (graphs.key). True when they grew."""
    if slots <= rb["slots"]:
        return False
    from engine.methods.ops.base import SLOTS
    dev = rb["logits"].device
    for name, shape, dt in scratch:
        if SLOTS in shape:
            rb["scratch"][name] = torch.zeros(*scratch_shape(shape, rb["M"], slots), dtype=dt, device=dev)
    rb["slots"] = int(slots)
    return True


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
