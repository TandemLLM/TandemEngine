"""The format interface (ENG-496, R21; design D11, D4).

`Format.bind(w, regime, device, rows=None) -> Product`: the weight's product for a regime, `product(x2, out=None,
f32=False) -> y` on rows x2 [M, K] (the `linear` op reshapes), deciding by the call's row count exactly as the
family's `lin` does today. `rows` is the most rows the regime's calls take (row 1, block 33, chunk 4,096 unless the
caller says): the product's properties (D4) follow from which kernels serve those rows. `handles(w)` says whether
a weight is this format's; a description lists its formats in its family's order and the first that handles a
weight binds it.

The device is a key of the binding: only CUDA devices and the host bind today (D11)."""

from __future__ import annotations

from typing import Callable

from engine.methods.ops.base import Props, check_regime

#: the most rows a regime's call takes when the caller does not say
REGIME_ROWS = {"row": 1, "block": 33, "chunk": 4096}


class Product:
    """A weight's bound product: `p(x2, out=None, f32=False)`; `props`, `launches`, `scalars` for the plan digest."""

    def __init__(self, fn: Callable, props: Props, launches: tuple = (), scalars: dict | None = None):
        self.fn, self.props, self.launches, self.scalars = fn, props, tuple(launches), dict(scalars or {})

    def __call__(self, x2, out=None, f32: bool = False):
        return self.fn(x2, out, f32)


class Format:
    name = ""

    def handles(self, w) -> bool:
        raise NotImplementedError

    def bind(self, w, regime: str, device=None, rows: int | None = None) -> Product:
        raise NotImplementedError

    @staticmethod
    def rows_of(regime: str, rows: int | None) -> int:
        return REGIME_ROWS[check_regime(regime)] if rows is None else int(rows)


def pick(formats: list, w) -> Format:
    """The first of `formats` (a family's order) that handles `w`."""
    for f in formats:
        if f.handles(w):
            return f
    raise TypeError(f"no format of {[f.name for f in formats]} holds a {type(w).__name__}")
