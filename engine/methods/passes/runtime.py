"""The runtime (ENG-504, R28c, R29a, R29b; design 3.5, D9, D49): a description's plans run over its states.

    rt = Runtime(model, device, max_len)
    st = rt.new_state(cap)                    the generic state the ops declare (engine/methods/passes/state.py)
    part = rt.stage(st, tokens, parents, key) a block's host work: its control columns into its row buffers (`key`
                                              names the buffers: a width, a lane's (slot, width), a joint pass's)
    rt.rows(parts, write=False)               the staged rows of one or more lanes through the row pass: the steps
                                              that run once over every lane's rows do (their weights read once), the
                                              stateful cores a lane at a time; each lane's logits, greedy tokens and
                                              final rows land in its row buffers. `write`: a decode step, whose
                                              stateful ops advance the state in place. The caller moves the length.
    rt.decode(token, st), rt.verify(tokens, parents, st), rt.verify_multi([(tokens, parents, st)])
    rt.commit(st, path)                       keep a root path of the lane's last block: each op's commit step in the
                                              plan's order (window rows taken from the block, cache rows moved down,
                                              a matrix state walked over the path), then the length moved; captured
                                              with `graphs` for a lone block when every op's commit step can be

One part and one row is a decode step, one part and M rows a verify block, several parts the joint pass (D9). A
lane's rows get the bits of its lone call: the steps that run once are block-invariant and R, and the plan runs the
others a lane at a time in the same pass. The runtime holds no value of a sequence after a call returns; everything a sequence owns is on its
state, everything a call needs on its row buffers. It computes nothing itself: staging fills host buffers, the plan
runs steps, and the copies of the control buffers to the device are the recorder's staging copies (D49).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from engine.methods.passes import plan as P
from engine.methods.passes import stage as S
from engine.methods.passes.state import GenericState


@dataclass
class Part:
    state: object
    d: dict
    rb: dict
    M: int
    sl: slice
    cls: dict = field(default_factory=dict)
    key: object = None


@dataclass
class Ctx:
    regime: str
    parts: list
    write: bool = False
    trace: object = None


@dataclass
class CommitCtx:
    """What an op's commit step reads: the lane's state, the block's row buffers, the commit's device columns
    ("idx" the path's rows, "src" their cache rows, "dst" where they go, an op's own), the path's length, whether any
    row of it moves."""
    state: object
    rb: dict
    d: dict
    n: int
    moved: bool
    trace: object = None


class Runtime:
    def __init__(self, model: P.Model, device="cuda", max_len: int = 32768):
        self.model, self.device, self.max_len = model, torch.device(device), int(max_len)
        self.plans = {r: P.compile(model, r, self.device) for r in ("row", "block")}
        self.cols = S.columns(model.ops())
        self.classed = [op for op in model.ops() if hasattr(op, "ctx_class")]
        self.committers = [op for op in model.ops() if hasattr(op, "commit_step")]
        #: a commit is captured only when every op's commit step can be (`commit_graph`, default true)
        self.commit_graph = all(getattr(op, "commit_graph", True) for op in self.committers)
        self._ccols = _commit_columns(self.committers)
        self._rb: dict = {}
        self._cb: dict = {}

    # ------------------------------------------------------------------ state and buffers
    def new_state(self, cap: int | None = None, paged: bool = False, owner=None) -> GenericState:
        cap = cap or self.max_len
        return GenericState(self.model.state_decls(cap), cap, self.device, paged=paged, owner=owner)

    def row_buffers(self, M: int, key=None) -> dict:
        key = M if key is None else key
        rb = self._rb.get(key)
        if rb is None:
            m = self.model
            rb = self._rb[key] = S.row_buffers(self.cols, M, self.device, m.vocab, m.hidden, m.dtype,
                                               m.scratch(self.max_len))
        return rb

    def plan_digest(self, regime: str) -> str:
        return self.plans[regime].digest()

    # ------------------------------------------------------------------ rows
    def stage(self, st, tokens, parents, key=None, trace=None) -> Part:
        M = len(tokens)
        if M > self.model.block_rows:
            raise ValueError(f"a block of {M} rows: the row pass takes {self.model.block_rows} at most (the width "
                             "its block plan is compiled for)")
        w = S.walk(tokens, parents, st.length, getattr(st, "delta", 0))
        rb = self.row_buffers(M, key)
        if trace is not None:
            trace.control(rb["hbuf"], rb["dbuf"])
        S.stage(rb, self.cols, w)
        st.block = (w.tokens, w.parents, w.paths, M if key is None else key)
        cls = {op.cls_key: op.ctx_class(st.length + M, st.cap) for op in self.classed}
        return Part(st, rb["d"], rb, M, slice(0, M), cls, M if key is None else key)

    def rows(self, parts: list, write: bool = False, trace=None, graphs=None) -> None:
        r0 = 0
        for p in parts:
            p.sl = slice(r0, r0 + p.M)
            r0 += p.M
        plan = self.plans["row" if r0 == 1 else "block"]
        if len(parts) > 1 and r0 > self.model.block_rows:
            raise ValueError(f"a joint pass of {r0} rows: at most {self.model.block_rows}")
        ctx = Ctx("row" if r0 == 1 else "block", parts, write, trace)
        if graphs is None or trace is not None:
            plan.run(ctx)
            return
        from engine.methods.passes import graphs as G
        graphs.run(G.key(plan, parts, write), lambda: plan.run(ctx), [p.state for p in parts])

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.current_stream().synchronize()

    @torch.no_grad()
    def decode(self, token: int, st, key=None, trace=None, graphs=None) -> dict:
        """One decode token at the state's length: the stateful ops advance in place; the caller moves the length."""
        part = self.stage(st, [int(token)], [-1], key, trace)
        self.rows([part], write=True, trace=trace, graphs=graphs)
        self._sync()
        return part.rb

    @torch.no_grad()
    def verify(self, tokens, parents, st, key=None, trace=None, graphs=None) -> dict:
        """A block in DFS pre-order at the state's length: every row's logits; nothing kept until `commit`."""
        part = self.stage(st, tokens, parents, key, trace)
        self.rows([part], trace=trace, graphs=graphs)
        self._sync()
        return part.rb

    @torch.no_grad()
    def verify_multi(self, items: list, trace=None) -> list:
        """The blocks of several lanes [(tokens, parents, state)] in one pass: each lane's rows its lone verify's."""
        parts = [self.stage(st, toks, par, ("joint", j, len(toks)), trace) for j, (toks, par, st) in enumerate(items)]
        self.rows(parts, trace=trace)
        self._sync()
        return [p.rb for p in parts]

    # ------------------------------------------------------------------ commit (R29b)
    def _commit_buffers(self, key: tuple) -> dict:
        cb = self._cb.get(key)
        if cb is not None:
            return cb
        n = key[1]
        sizes = [("idx", n), ("src", n), ("dst", n)] + [(c[0], c[1]) for c in self._ccols]
        tot = sum(w for _, w in sizes)
        hbuf = torch.zeros(tot, dtype=torch.int64, pin_memory=self.device.type == "cuda")
        dbuf = torch.zeros(tot, dtype=torch.int64, device=self.device)

        def views(b):
            out, k = {}, 0
            for name, w in sizes:
                out[name] = b[k:k + w]
                k += w
            return out
        copied = S._event(self.device)
        copied.record()
        cb = self._cb[key] = {"hbuf": hbuf, "dbuf": dbuf, "h": views(hbuf), "d": views(dbuf), "copied": copied}
        return cb

    @torch.no_grad()
    def commit(self, st, path: list, trace=None, graphs=None) -> None:
        """Keep the rows `path` (row 0 first, each the next one's parent) of the lane's last block."""
        tokens, parents, paths, rbkey = st.block
        path = [int(r) for r in path]
        if path and (path[0] != 0 or any(parents[b] != a for a, b in zip(path, path[1:]))):
            raise ValueError(f"{path} is not a root path of the last block")
        n = len(path)
        if n:
            moved = any(path[j] != j for j in range(n))
            cb = self._commit_buffers((len(tokens), n, moved))
            if trace is not None:
                trace.control(cb["hbuf"], cb["dbuf"])
            cb["copied"].synchronize()
            h, L = cb["h"], st.length
            h["idx"].numpy()[:] = path
            h["src"].numpy()[:] = [L + r for r in path]
            h["dst"].numpy()[:] = L + np.arange(n)
            for name, _, fill in self._ccols:
                h[name].numpy()[:] = fill(path)
            cb["dbuf"].copy_(cb["hbuf"], non_blocking=True)
            cb["copied"].record()
            cctx = CommitCtx(st, self._rb[rbkey], cb["d"], n, moved, trace)
            steps = self._commit_steps()

            def run():
                for step in steps:
                    step(cctx)
            if graphs is None or trace is not None or not self.commit_graph:
                run()
            else:
                # a joint pass's block has its own buffers: its commit runs eagerly, as the families' do
                if rbkey == len(tokens):
                    graphs.run(("commit", len(tokens), n, moved, id(st)), run, [st])
                else:
                    run()
        st.length += n

    def _commit_steps(self) -> list:
        got = getattr(self, "_csteps", None)
        if got is None:
            got = self._csteps = [op.commit_step() for op in self.committers]
        return got


def _commit_columns(ops) -> list:
    """The commit columns the ops define (`commit_columns()` -> [(name, width, fill(path))]), each once."""
    got: dict = {}
    for op in ops:
        for name, width, fill in (op.commit_columns() if hasattr(op, "commit_columns") else ()):
            k = (name, int(width), getattr(fill, "__qualname__", repr(fill)))
            have = got.get(name)
            if have is not None and have[0] != k:
                raise ValueError(f"the commit column {name!r} is defined twice, differently")
            got.setdefault(name, (k, (name, int(width), fill)))
    return [v[1] for v in got.values()]
