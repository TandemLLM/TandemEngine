"""The generic state (ENG-502, R25; design D10, D32): one sequence's state built from the ops' declarations, on the
interface every cache tier already reads (engine/models/state.py `ModelState`, `SectionState`).

    GenericState(decls, cap, device, paged=False, owner=None, name="seq")

    state[name]       a section or view by its declared name (what an op's step reads)
    sections()        name -> tensor, in the order the ops declared them: the recurrent tensors, kept whole
    views()           [(name, tensor, token axis)], in the order declared: the position-indexed buffers, kept by length
    nbytes(), clone(), restore(snap), signature()   as `SectionState`'s (a snapshot is the sections, by value)
    length, cap       rows the sequence holds, rows it can hold
    block             the last verify block (tokens, parents, its rows' paths, its row buffers' key)
    hidden            the final normed rows of the last prompt pass, every chunk's (what a drafter syncs from)
    pages             the KV pool's paged set of its views, or None
    held()            name -> tensor, the buffers the ops hold for the sequence between calls outside its stored state
                      (a parked commit's rows and their count): read as `state[name]`, never in `sections()`,
                      `views()`, `names()` or a snapshot
    parked            rows a commit parked for the next call, 0 for none (the host's count: `Runtime.parked`)

The names and their order are a stored format: the tiers compare layouts by position, so two views of the same shape
and dtype in the other order would restore one into the other and pass every check. A name declared twice is refused.
With `paged` and the KV pool on (engine/kvpool.py, a CUDA device, at least `PAGED_MIN_ROWS` rows), every view is a
`PagedBuffer` of the sequence's `PagedSet`: addresses are reserved and rows committed as they are written (the
caller's `ensure` before each write); the pool and its rules are not changed. Scratch rows a block needs are not
state: they live in the row buffers (engine/methods/passes/stage.py).
"""

from __future__ import annotations

import torch

from engine.models.state import SectionState


class GenericState(SectionState):

    def __init__(self, decls, cap: int, device="cpu", paged: bool = False, owner=None, name: str = "seq"):
        from engine import kvpool as _kvp
        self.cap, self.length = int(cap), 0
        self.block = None
        self.hidden = None
        self.pages = None
        dev = torch.device(device)
        if paged and _kvp.POOL is not None and self.cap >= _kvp.PAGED_MIN_ROWS and dev.type == "cuda":
            self.pages = _kvp.PagedSet(owner if owner is not None else _kvp.OWNER)
        self.parked = 0
        self._t: dict = {}
        self._sec: list = []
        self._views: list = []
        self._held: list = []
        for d in decls:
            for s in d.sections:
                self._add(s.name, torch.zeros(*s.shape, dtype=s.dtype, device=dev))
                self._sec.append(s.name)
            for v in d.views:
                shape = v.sized(self.cap)
                if self.pages is None:
                    t = torch.zeros(*shape, dtype=v.dtype, device=dev)
                else:
                    t = self.pages.add(_kvp.PagedBuffer(shape, v.axis, v.dtype, dev, owner=self.pages.owner,
                                                        name=f"{name}.{v.name}")).tensor
                self._add(v.name, t)
                self._views.append((v.name, v.axis))
            for name, shape, dtype in d.held:
                self._add(name, torch.zeros(*shape, dtype=dtype, device=dev))
                self._held.append(name)

    def _add(self, name: str, t: torch.Tensor) -> None:
        if name in self._t:
            raise ValueError(f"the state name {name!r} is declared twice")
        self._t[name] = t

    def __getitem__(self, name: str) -> torch.Tensor:
        return self._t[name]

    def __contains__(self, name: str) -> bool:
        return name in self._t

    def names(self) -> list[str]:
        return list(self._sec) + [n for n, _ in self._views]

    # ------------------------------------------------------------------ the ModelState interface
    def sections(self) -> dict:
        return {n: self._t[n] for n in self._sec}

    def views(self) -> list:
        return [(n, self._t[n], ax) for n, ax in self._views]

    def held(self) -> dict:
        return {n: self._t[n] for n in self._held}

    def reset_inplace(self) -> None:
        """A new sequence in the same buffers: the sections and the held buffers zeroed, nothing parked, the length 0
        (view rows past the length are never read)."""
        self.length = 0
        self.block = None
        self.hidden = None
        self.parked = 0
        for n in self._sec + self._held:
            self._t[n].zero_()
