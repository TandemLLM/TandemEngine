"""`mix.gdn`: the gated delta-rule mixer (ENG-500, R42; design 3.3).

    MixGDN(layer, qkvz, ab, out, conv_weight, a_log, dt_bias, norm, key_heads, value_heads, key_dim, value_dim, eps,
           sigmoid_gate=False, chunk=None, dtype=bf16)

The rows' q | k | v | z projection and their a | b gates once over every lane's rows (two `linear`s), then a lane at
a time: the short conv over each row's last inputs on its own path (`csrc`, the staged window of distances 3, 2, 1)
with silu, the gates g = -exp(A_log) softplus(a + dt_bias) and beta = sigmoid(b); the delta rule over the block's
tree (`gctl`: each row's (load, save) of its parent's state, tools/fn_seq_kernels `tree_ctl`), q and k normed, the
value heads sharing the key heads `value_heads / key_heads` at a time; the output norm gated by z (`norm.gated`); the
output projection once.

On a device the shared row kernels, unchanged: tools/fn_seq_kernels `gdn_pre` and `gdn_rows` (a decode step shifts
the conv window and writes the state; a block writes neither and keeps a row's state tile where a later row loads
it). Off a device the references below: the same tree walk, each row's conv and each row's delta step in fp32 as
`gdn_rows_reference` defines them, so a block's rows are the one-row calls' rows. A prompt chunk is a chain on the
same steps, the window and the state advanced to its last row; on a device a chunk takes the family's prompt kernels,
handed in (`chunk(ctx, qkvz, ab) -> (y [T, C], o [T, H, Dv])`), with its landing.

State: sections "gdn.S.<layer>" [1, value heads, key dim, value dim] fp32 and "gdn.conv.<layer>" [1, conv channels,
taps - 1], the window oldest first; scratch "gdn.tiles.<layer>" [rows, value heads, key dim, value dim] fp32. A
block's conv outputs and gates are kept on the lane's row buffers for its commit.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from engine.methods.ops.base import ROWS, Op, Props, Section, StateDecl, Step, check_regime, composite
from engine.methods.ops.norm_gated import NormGated
from engine.methods.ops.registry import register


def gdn_pre_reference(x, state, wc, src, ab, a_log, dt_bias, shift: bool = False):
    """(y [M, C] in x's dtype = silu(conv), g [M, H] fp32, beta [M, H] fp32); `shift` (one row): the window advances."""
    C, H, M = wc.shape[0], a_log.numel(), x.shape[0]
    xc, w, st = x[:, :C].float(), wc.float(), state[0].float()
    y = torch.empty(M, C, dtype=torch.float32, device=x.device)
    g = torch.empty(M, H, dtype=torch.float32, device=x.device)
    beta = torch.empty(M, H, dtype=torch.float32, device=x.device)
    a, A = ab.float(), -torch.exp(a_log.float())
    # a row at a time: a CPU's vector math may round a value by where it sits in the vector, so a row's bits would
    # depend on the rows beside it
    for m in range(M):
        acc = torch.zeros(C, dtype=torch.float32, device=x.device)
        for j, s in enumerate(src[m].tolist()):                       # the taps oldest first, then the row itself
            acc = acc + w[:, j] * (xc[s] if s >= 0 else st[:, -1 - s])
        y[m] = F.silu(acc + w[:, -1] * xc[m])
        g[m] = A * F.softplus(a[m, :H] + dt_bias.float())
        beta[m] = torch.sigmoid(a[m, H:2 * H])
    if shift:
        state.copy_(torch.cat([state[..., 1:], x[:1, :C].T.unsqueeze(0).to(state.dtype)], -1))
    return y.to(x.dtype), g, beta


def _gdn_step(s, row, key_dim: int, Dk: int, g, beta, rep: int):
    H, _, Dv = s.shape
    q = row[:key_dim].float().view(-1, Dk).repeat_interleave(rep, 0)
    k = row[key_dim:2 * key_dim].float().view(-1, Dk).repeat_interleave(rep, 0)
    v = row[2 * key_dim:2 * key_dim + H * Dv].float().view(H, Dv)
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * Dk ** -0.5
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    s = s * torch.exp(g).view(H, 1, 1)
    kv = torch.einsum("hkv,hk->hv", s, k)
    s = s + k.unsqueeze(-1) * ((v - kv) * beta.view(H, 1)).unsqueeze(1)
    return s, torch.einsum("hkv,hk->hv", s, q)


def gdn_rows_reference_ctl(y, key_dim: int, g, beta, S, tiles, ctl, rep: int, write: bool):
    """`gdn_rows` in torch with its control: row m loads the entry state (-2), the previous row's (-1) or a saved tile,
    and saves its own where `ctl[m, 1] >= 0`; `write`: the last row's state into S. -> out [M, H, Dv] in y's dtype."""
    H, Dk, Dv = S.shape[-3:]
    out = torch.empty(y.shape[0], H, Dv, dtype=y.dtype, device=y.device)
    cur = None
    for m in range(y.shape[0]):
        ld, sv = (int(v) for v in ctl[m].tolist())
        s = S.view(H, Dk, Dv).float() if ld == -2 else (cur if ld == -1 else tiles[ld].float())
        cur, o = _gdn_step(s, y[m], key_dim, Dk, g[m], beta[m], rep)
        out[m] = o.to(y.dtype)
        if sv >= 0:
            tiles[sv].copy_(cur)
    if write and cur is not None:
        S.view(H, Dk, Dv).copy_(cur)
    return out


class _GdnSrc:
    def __init__(self, S):
        self.S = S
        self.__qualname__ = f"gdn_window_src.{S}"

    def __call__(self, w):
        import numpy as np
        if w.chain:
            from engine.methods.passes.stage import chain_window
            return chain_window(w.M, self.S)
        from tools import fn_seq_kernels as SK
        return np.asarray(SK.window_src(w.parents, tuple(range(self.S, 0, -1)), self.S), dtype=np.int32)


def _gdn_ctl(w):
    import numpy as np
    from tools import fn_seq_kernels as SK
    return np.asarray(SK.tree_ctl(w.parents)[0], dtype=np.int32)


@register
class MixGDN(Op):
    name = "mix.gdn"
    stateful = True
    #: its commit walks the path on the host (`idx.tolist()`, the decode step's arithmetic a row at a time): the pass
    #: runs it eagerly, never inside a captured graph, until a device commit kernel is handed in
    commit_graph = False

    def __init__(self, layer: int, qkvz, ab, out, conv_weight, a_log, dt_bias, norm, key_heads: int, value_heads: int,
                 key_dim: int, value_dim: int, eps: float, sigmoid_gate: bool = False, chunk=None, dtype=torch.bfloat16):
        if value_heads % key_heads:
            raise ValueError(f"{value_heads} value heads over {key_heads} key heads")
        self.layer, self.qkvz, self.ab, self.outp = int(layer), qkvz, ab, out
        self.Hk, self.Hv, self.Dk, self.Dv = int(key_heads), int(value_heads), int(key_dim), int(value_dim)
        self.key_dim = self.Hk * self.Dk
        self.C = 2 * self.key_dim + self.Hv * self.Dv
        self.wc = conv_weight.reshape(self.C, -1).to(dtype).contiguous()
        self.taps = self.wc.shape[1]
        self.a_log, self.dt_bias = a_log.float().contiguous(), dt_bias.float().contiguous()
        self.norm = NormGated(norm, eps, sigmoid=sigmoid_gate)
        self.chunk_k, self.dtype, self.eps = chunk, dtype, eps
        li = self.layer
        self.S, self.conv, self.tiles = f"gdn.S.{li}", f"gdn.conv.{li}", f"gdn.tiles.{li}"

    def weights(self) -> dict:
        out = {"conv": self.wc, "a_log": self.a_log, "dt_bias": self.dt_bias}
        for tag, op in (("qkvz", self.qkvz), ("ab", self.ab), ("out", self.outp), ("norm", self.norm)):
            out.update({f"{tag}.{k}": v for k, v in op.weights().items()})
        return out

    def state(self, cap: int) -> StateDecl:
        return StateDecl(sections=(Section(self.S, (1, self.Hv, self.Dk, self.Dv), torch.float32),
                                   Section(self.conv, (1, self.C, self.taps - 1), self.dtype)),
                         scratch=((self.tiles, (ROWS, self.Hv, self.Dk, self.Dv), torch.float32),))

    def columns(self) -> tuple:
        return ("csrc", "gctl")

    def column(self, name: str):
        """"csrc": the conv's sources at distances taps - 1 .. 1; "gctl": each row's (load, save) of the delta rule's
        state over the block's tree (tools/fn_seq_kernels `window_src`, `tree_ctl`)."""
        from engine.methods.passes import stage
        S = self.taps - 1
        if name == "csrc":
            return stage.Column("csrc", stage.INT32, S, _GdnSrc(S))
        if name == "gctl":
            return stage.Column("gctl", stage.INT32, 2, _gdn_ctl)
        return None

    def _host(self, device) -> bool:
        return device is None or torch.device(device).type != "cuda"

    def commit_step(self) -> Step:
        """The second commit kind (design 3.5): the state walked over the path's rows from the entry state (the decode
        step's arithmetic on the block's own conv outputs and gates, kept by its verify), and the window the path's last
        taps - 1 conv inputs."""
        rep = self.Hv // self.Hk

        def run(cctx):
            rec, idx, st = cctx.rb[("gdn", self.layer)], cctx.d["idx"], cctx.state
            S, conv = st[self.S], st[self.conv]
            s = S.view(self.Hv, self.Dk, self.Dv).float()
            for r in idx.tolist():
                s, _ = _gdn_step(s, rec["y"][r], self.key_dim, self.Dk, rec["g"][r], rec["beta"][r], rep)
            S.view(self.Hv, self.Dk, self.Dv).copy_(s)
            x = rec["x"].index_select(0, idx)
            conv.copy_(torch.cat([conv, x.T.unsqueeze(0).to(conv.dtype)], -1)[..., 1 - self.taps:])
        return Step(self.name, f"{self.name}.commit", run, Props(True, "R", True), stateful=True, lanes="each",
                    launches=("gdn_walk", "index_select"), scalars={"layer": self.layer})

    def _lane(self, device, regime):
        rep = self.Hv // self.Hk
        host = self._host(device)
        if host:
            def lane(ctx, p, qkvz, ab):
                st, d = p.state, p.d
                if regime == "chunk":
                    conv = st[self.conv]
                    y, g, beta = gdn_pre_reference(qkvz, conv, self.wc, d["csrc"], ab, self.a_log, self.dt_bias)
                    conv.copy_(torch.cat([conv, qkvz[:, :self.C].T.unsqueeze(0).to(conv.dtype)], -1)[..., 1 - self.taps:])
                    tiles, write = None, True
                else:
                    y, g, beta = gdn_pre_reference(qkvz, st[self.conv], self.wc, d["csrc"], ab, self.a_log,
                                                   self.dt_bias, shift=ctx.write)
                    tiles, write = p.rb["scratch"][self.tiles], ctx.write
                o = gdn_rows_reference_ctl(y, self.key_dim, g, beta, st[self.S], tiles, d["gctl"], rep, write)
                return y, g, beta, o
            return lane
        if regime == "chunk":
            if self.chunk_k is None:
                raise ValueError("a prompt chunk on a device takes the family's prompt kernels, handed in")

            def lane(ctx, p, qkvz, ab):
                y, o = self.chunk_k(ctx, qkvz, ab)
                return y, None, None, o
            return lane
        from tools import fn_seq_kernels as SK

        def lane(ctx, p, qkvz, ab):
            st, d = p.state, p.d
            y, g, beta = SK.gdn_pre(qkvz, st[self.conv], self.wc, d["csrc"], ab, self.a_log, self.dt_bias,
                                    shift=ctx.write)
            o = SK.gdn_rows(y, self.key_dim, g, beta, st[self.S], p.rb["scratch"][self.tiles], d["gctl"], rep,
                            ctx.write)
            return y, g, beta, o
        return lane

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        qkvz_s = self.qkvz.bind(regime, device, rows)[0]
        ab_s = self.ab.bind(regime, device, rows)[0]
        out_s = self.outp.bind(regime, device, rows)[0]
        norm_s = self.norm.bind(regime, device, rows)[0]
        lane = self._lane(device, regime)
        Dv, C = self.Dv, self.C

        def one(ctx, p, qkvz, ab):
            y, g, beta, o = lane(ctx, p, qkvz, ab)
            if not ctx.write and regime != "chunk":
                p.rb.setdefault(("gdn", self.layer), {}).update(y=y, g=g, beta=beta, x=qkvz[:, :C])
            return norm_s(ctx, o.reshape(-1, Dv), qkvz[:, C:].reshape(-1, Dv)).view(o.shape[0], -1)

        def core_fn(ctx, qkvz, ab):
            if len(ctx.parts) == 1:
                return one(ctx, ctx.parts[0], qkvz, ab)
            hh = torch.empty(qkvz.shape[0], self.Hv * Dv, dtype=self.dtype, device=qkvz.device)
            for p in ctx.parts:
                hh[p.sl] = one(ctx, p, qkvz[p.sl], ab[p.sl])
            return hh
        props = Props(True, "R", regime != "chunk" or self._host(device))
        core = Step(self.name, f"{self.name}.core/{regime}", core_fn, props, stateful=True, lanes="each",
                    launches=("gdn_pre", "gdn_rows", "gated_norm"),
                    scalars={"key_heads": self.Hk, "value_heads": self.Hv, "key_dim": self.Dk, "value_dim": Dv,
                             "taps": self.taps, "eps": self.eps}, subs=(norm_s,))

        def run(ctx, x):
            return out_s(ctx, core(ctx, qkvz_s(ctx, x), ab_s(ctx, x)))
        return [composite(self.name, f"{self.name}/{regime}", run, (qkvz_s, ab_s, core, out_s), stateful=True,
                          scalars={"layer": self.layer})]
