"""`mix.conv`: a gated short convolution over a window of earlier rows (ENG-498, R27; design 3.3, D52).

    MixConv(layer, in_proj, out_proj, weight, hidden, taps, group, dtype=bf16)

y = C * conv(B * x) over the last `taps` inputs of the row's own path: B | C | x from the input projection (once over
every lane's rows), the convolution a lane at a time on its own window state, the output projection once. The kernel
is the family's group, handed in (D52):

    group.conv_rows(bcx, state, wc, src, rec, y=None, write=False) -> y   each row reads its taps - 1 earlier inputs
                            where `src` says (a row of the block, or -1 - a state column), and leaves its B * x in
                            `rec` (what a commit keeps); `write` (one row, a decode step) shifts the state in place
    group.window_src(parents, taps)   the `src` column of a block (stage.py stages it as "csrc")

A row's bits are its own call's (R; X: the chunk runs the row kernel at its rows). A prompt chunk shifts the state to
its last inputs. State: the section "conv.<layer>" [taps - 1, hidden], oldest first; scratch "bx.<layer>" [rows,
hidden], a block's B * x rows.
"""

from __future__ import annotations

import torch

from engine.methods.ops.base import ROWS, Op, Props, Section, StateDecl, Step, check_regime, composite
from engine.methods.ops.registry import register


class _ConvCols:
    """A commit's window: the last taps - 1 inputs along the path, as rows of [state (taps - 1 rows) | the block's B * x
    rows]."""

    def __init__(self, S):
        self.S = S
        self.__qualname__ = f"conv_commit_cols.{S}"

    def __call__(self, path):
        S = self.S
        return (list(range(S)) + [S + r for r in path])[-S:]


class _ConvSrc:
    """The conv window's sources of a block (one definition for every conv layer of a model: equal by kernel and taps)."""

    def __init__(self, fn, taps, np):
        self.fn, self.taps, self.np = fn, taps, np
        self.__qualname__ = f"conv_window_src.{taps}"

    def __call__(self, w):
        if w.chain:
            from engine.methods.passes.stage import chain_window
            return chain_window(w.M, self.taps - 1)
        return self.np.asarray(self.fn(w.parents, self.taps), dtype=self.np.int32)


@register
class MixConv(Op):
    name = "mix.conv"
    stateful = True

    def __init__(self, layer: int, in_proj, out_proj, weight, hidden: int, taps: int, group, dtype=torch.bfloat16):
        self.layer, self.inp, self.outp, self.H, self.taps, self.G, self.dtype = int(layer), in_proj, out_proj, \
            int(hidden), int(taps), group, dtype
        # the taps as [hidden, taps] in the rows' dtype, laid out once (the loader's form of the conv weight)
        self.wc = weight.reshape(self.H, -1).to(dtype).contiguous()
        self.sec, self.bx = f"conv.{self.layer}", f"bx.{self.layer}"

    def weights(self) -> dict:
        out = {"conv": self.wc}
        out.update({f"in.{k}": v for k, v in self.inp.weights().items()})
        out.update({f"out.{k}": v for k, v in self.outp.weights().items()})
        return out

    def state(self, cap: int) -> StateDecl:
        return StateDecl(sections=(Section(self.sec, (self.taps - 1, self.H), self.dtype),),
                         scratch=((self.bx, (ROWS, self.H), self.dtype),))

    def columns(self) -> tuple:
        return ("csrc",)

    def window_src(self, parents: list[int]) -> list[list[int]]:
        return self.G.window_src(parents, self.taps)

    def column(self, name: str):
        """"csrc": where each row's taps - 1 earlier inputs live (`group.window_src`)."""
        if name != "csrc":
            return None
        import numpy as np
        from engine.methods.passes import stage
        return stage.Column("csrc", stage.INT32, self.taps - 1,
                            _ConvSrc(self.G.window_src, self.taps, np))

    def commit_columns(self) -> list:
        return [("cols", self.taps - 1, _ConvCols(self.taps - 1))]

    def commit_step(self) -> Step:
        """The window after the path: its rows from [state | the block's B * x rows] by the commit's `cols`."""
        def run(cctx):
            state = cctx.state[self.sec]
            state.copy_(torch.cat([state, cctx.rb["scratch"][self.bx]], 0).index_select(0, cctx.d["cols"]))
        return Step(self.name, f"{self.name}.commit", run, Props(True, "R", True), stateful=True, lanes="each",
                    launches=("index_select",), scalars={"layer": self.layer, "taps": self.taps})

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        in_s = self.inp.bind(regime, device, rows)[0]
        out_s = self.outp.bind(regime, device, rows)[0]
        G, H, S = self.G, self.H, self.taps - 1
        scal = {"taps": self.taps, "hidden": H}
        if regime == "chunk":
            def chunk(p, x):
                state = p.state[self.sec]
                bx = torch.empty(x.shape[0], H, dtype=self.dtype, device=x.device)
                y = G.conv_rows(x, state, self.wc, p.d["csrc"], bx)
                state.copy_(torch.cat([state, bx], 0)[-S:])
                return y

            def core_fn(ctx, bcx):
                # several parts: prompts of a burst, or consecutive chunks of one prompt (a window: each reads the
                # window the one before it left)
                if len(ctx.parts) == 1:
                    return chunk(ctx.parts[0], bcx)
                return torch.cat([chunk(p, bcx[p.sl]) for p in ctx.parts])
        else:
            def core_fn(ctx, bcx):
                y = torch.empty(bcx.shape[0], H, dtype=self.dtype, device=bcx.device)
                for p in ctx.parts:
                    G.conv_rows(bcx[p.sl], p.state[self.sec], self.wc, p.d["csrc"], p.rb["scratch"][self.bx],
                                y=y[p.sl], write=ctx.write)
                return y
        core = Step(self.name, f"{self.name}.core/{regime}", core_fn, Props(True, "R", True), stateful=True,
                    lanes="each", launches=("conv_rows",), scalars=scal)

        def run(ctx, n):
            return out_s(ctx, core(ctx, in_s(ctx, n)))
        return [composite(self.name, f"{self.name}/{regime}", run, (in_s, core, out_s), stateful=True,
                          scalars={"layer": self.layer})]
