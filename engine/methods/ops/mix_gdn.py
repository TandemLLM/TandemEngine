"""`mix.gdn`: the gated delta-rule mixer (ENG-500, R42; design 3.3).

    MixGDN(layer, qkvz, ab, out, conv_weight, a_log, dt_bias, norm, key_heads, value_heads, key_dim, value_dim, eps,
           sigmoid_gate=False, chunk=None, dtype=bf16, decay="head", gate="softplus", lower=None,
           beta_dtype=fp32, commit="walk", norm_rows=None, kernels=None, capture_commit=False)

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
taps - 1], the window oldest first; scratch "gdn.tiles.<value heads>.<key dim>.<value dim>" [slots, value heads,
key dim, value dim] fp32, one tile a row whose state a later row other than the next one loads (SLOTS: a chain's block
holds one tile). The tiles are the row kernel's own scratch, written and read inside one layer's call and never by a
commit, so every layer of one shape shares one (the model's scratch names it once, passes/plan.py). A block's conv
outputs and gates are kept for its commit as copies in the scratch "gdn.rec.{y,g,beta,x}.<layer>" [rows, ...], made
with the buffers: a commit (eager or captured) reads the tensors the row buffers hold whichever pass, captured or eager,
wrote the block, never a tensor a pass made (a graph's own scratch, which the next capture into the slot's shared
graph pool may reuse).

The options, each today's form at its default (and in the plan digest only when set):

    decay="channel"   one decay a value head and key channel: g [value heads, key dim], each key row of the state
                      decayed by its own (`ab` is then the decay's value heads x key dim gate rows, then the value
                      heads' beta rows; `dt_bias` one a channel, `A_log` one a head); "head": one a value head
    gate="bounded"    g = lower sigmoid(exp(A_log) (a + dt_bias)), `lower` < 0; "softplus":
                      g = -exp(A_log) softplus(a + dt_bias)
    beta_dtype        beta rounded to it after the sigmoid (bf16); fp32: not rounded
    commit="parked"   the commit keeps the path's conv outputs and gates on the state ("gdn.park.{y,g,beta,n}.<layer>",
                      held buffers, at most PARK_ROWS rows) and moves the window; every call on the state walks them
                      into the matrix first, in the decode step's arithmetic, row by row ("walk": the commit walks
                      them itself). `Runtime.flush` walks them in before anything else reads the state.

    norm_rows         the output norm's row form, handed in (`norm.gated`'s `rows(o, z, w, eps, sigmoid)`: a family
                      computing in fp32 keeps its rows unrounded); None: the shared kernels, or the bf16 reference
    kernels           the family's row kernels, handed in, on any device (`gdn_pre`, `gdn_rows`, `flush` with
                      tools/fn_seq_kernels' arguments plus the options above, as tools/k_gdn_kc's): the parked rows
                      handed to the row kernel (`pre=`), which folds them in and zeroes their count in the pass; a
                      flush is its call over no rows; a prompt chunk the same rows as a chain. None: as below
    capture_commit    commit="parked" only: the commit may run inside a captured graph (`commit_graph`). A parked
                      commit is device copies by the path's staged rows ("idx") and a count of the path's length,
                      which the commit's graph key holds (passes/runtime.py), so a replay writes what the eager
                      commit writes; what a capture's warm-ups write (the window, the held rows and their count) is
                      put back by passes/graphs.py `saved`. The block's records it reads are the row buffers'
                      scratch (mix.conv's `bx` form), each a copy of the pass's own tensor: a pass rebinds its
                      outputs at every Python run, which a graph never sees. Not an arithmetic option (copies):
                      not in the plan digest. False: the commit runs eagerly, on the same copies.
                      The walk's commit reads the path on the host: never captured

fp32 gate rows are an `ab` linear with fp32 out (`Linear(f32=True)`), read as they come. On a device the shared row
kernels take today's form only: every option above, and fp32 gate rows, bind on a host or on kernels handed in.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from engine.methods.ops.base import ROWS, SLOTS, Op, Props, Section, StateDecl, Step, check_regime, composite
from engine.methods.ops.norm_gated import NormGated
from engine.methods.ops.registry import register

DECAYS = ("head", "channel")
GATES = ("softplus", "bounded")
COMMITS = ("walk", "parked")
#: the most rows a parked commit holds: a block's (ops/base.py, up to 33 rows a lane)
PARK_ROWS = 33


def _decay_gate(a, dt_bias, a_log, gate: str, lower):
    """g of one row, fp32 [H, W / H], from its gate rows a [W] (W = H: one a head; H Dk: one a key channel)."""
    H = a_log.numel()
    f = (a + dt_bias.float()).view(H, -1)
    e = torch.exp(a_log.float()).view(H, 1)
    if gate == "bounded":
        return torch.sigmoid(f * e) * lower
    return F.softplus(f) * -e


def gdn_pre_reference(x, state, wc, src, ab, a_log, dt_bias, shift: bool = False, decay: str = "head",
                      gate: str = "softplus", lower=None, beta_dtype=torch.float32):
    """(y [M, C] in x's dtype = silu(conv), g [M, H] fp32 ([M, H, Dk] with `decay="channel"`), beta [M, H] fp32);
    `shift` (one row): the window advances. The gate's form and beta's rounding as MixGDN's options name them."""
    C, H, M = wc.shape[0], a_log.numel(), x.shape[0]
    xc, w, st = x[:, :C].float(), wc.float(), state[0].float()
    y = torch.empty(M, C, dtype=torch.float32, device=x.device)
    form = decay != "head" or gate != "softplus"
    W = dt_bias.numel() if form else H                 # the decay's gate rows: one a head, or one a key channel
    g = torch.empty((M, H) if decay == "head" else (M, H, W // H), dtype=torch.float32, device=x.device)
    beta = torch.empty(M, H, dtype=torch.float32, device=x.device)
    a, A = ab.float(), -torch.exp(a_log.float())
    # a row at a time: a CPU's vector math may round a value by where it sits in the vector, so a row's bits would
    # depend on the rows beside it
    for m in range(M):
        acc = torch.zeros(C, dtype=torch.float32, device=x.device)
        for j, s in enumerate(src[m].tolist()):                       # the taps oldest first, then the row itself
            acc = acc + w[:, j] * (xc[s] if s >= 0 else st[:, -1 - s])
        y[m] = F.silu(acc + w[:, -1] * xc[m])
        if not form:
            g[m] = A * F.softplus(a[m, :H] + dt_bias.float())
        else:
            g[m] = _decay_gate(a[m, :W], dt_bias, a_log, gate, lower).view(g.shape[1:])
        beta[m] = torch.sigmoid(a[m, W:W + H])
        if beta_dtype != torch.float32:
            beta[m] = beta[m].to(beta_dtype).float()
    if shift:
        state.copy_(torch.cat([state[..., 1:], x[:1, :C].T.unsqueeze(0).to(state.dtype)], -1))
    return y.to(x.dtype), g, beta


def _gdn_step(s, row, key_dim: int, Dk: int, g, beta, rep: int):
    """One row's delta rule on the state s [H, Dk, Dv] fp32: g [H] decays a head, g [H, Dk] each key row."""
    H, _, Dv = s.shape
    q = row[:key_dim].float().view(-1, Dk).repeat_interleave(rep, 0)
    k = row[key_dim:2 * key_dim].float().view(-1, Dk).repeat_interleave(rep, 0)
    v = row[2 * key_dim:2 * key_dim + H * Dv].float().view(H, Dv)
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * Dk ** -0.5
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    s = s * torch.exp(g).view(H, -1, 1)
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
    #: runs it eagerly, never inside a captured graph, until a device commit kernel is handed in; a parked commit is
    #: captured when `capture_commit` asks for it (the instance's own attribute)
    commit_graph = False

    def __init__(self, layer: int, qkvz, ab, out, conv_weight, a_log, dt_bias, norm, key_heads: int, value_heads: int,
                 key_dim: int, value_dim: int, eps: float, sigmoid_gate: bool = False, chunk=None, dtype=torch.bfloat16,
                 decay: str = "head", gate: str = "softplus", lower: float | None = None, beta_dtype=torch.float32,
                 commit: str = "walk", norm_rows=None, kernels=None, capture_commit: bool = False):
        if value_heads % key_heads:
            raise ValueError(f"{value_heads} value heads over {key_heads} key heads")
        if decay not in DECAYS or gate not in GATES or commit not in COMMITS:
            raise ValueError(f"decay {decay!r}, gate {gate!r}, commit {commit!r}: one of {DECAYS}, {GATES}, {COMMITS}")
        if (gate == "bounded") != (lower is not None) or (lower is not None and not float(lower) < 0):
            raise ValueError(f"the bounded gate takes a lower bound below 0, the softplus gate none (lower={lower!r})")
        self.layer, self.qkvz, self.ab, self.outp = int(layer), qkvz, ab, out
        self.Hk, self.Hv, self.Dk, self.Dv = int(key_heads), int(value_heads), int(key_dim), int(value_dim)
        self.key_dim = self.Hk * self.Dk
        self.C = 2 * self.key_dim + self.Hv * self.Dv
        self.wc = conv_weight.reshape(self.C, -1).to(dtype).contiguous()
        self.taps = self.wc.shape[1]
        self.a_log, self.dt_bias = a_log.float().contiguous(), dt_bias.float().contiguous()
        if decay != "head" or gate != "softplus":
            want = self.Hv * (self.Dk if decay == "channel" else 1)
            if self.a_log.numel() != self.Hv or self.dt_bias.numel() != want:
                raise ValueError(f"A_log {self.a_log.numel()} (one a value head) and dt_bias {self.dt_bias.numel()} "
                                 f"(one a {'key channel' if decay == 'channel' else 'value head'}) for {self.Hv} value "
                                 f"heads of {self.Dk}")
        self.norm = NormGated(norm, eps, sigmoid=sigmoid_gate, rows=norm_rows)
        self.chunk_k, self.dtype, self.eps = chunk, dtype, eps
        self.decay, self.gate, self.lower = decay, gate, (None if lower is None else float(lower))
        self.beta_dtype, self.commit_kind, self.kernels = beta_dtype, commit, kernels
        li = self.layer
        self.S, self.conv = f"gdn.S.{li}", f"gdn.conv.{li}"
        #: the row kernel's tiles, one buffer for every layer of this shape (intra-call scratch, never committed)
        self.tiles = f"gdn.tiles.{self.Hv}.{self.Dk}.{self.Dv}"
        self.park = tuple(f"gdn.park.{k}.{li}" for k in ("y", "g", "beta", "n"))
        self.rec = {k: f"gdn.rec.{k}.{li}" for k in ("y", "g", "beta", "x")}
        if capture_commit and not self.parks:
            raise ValueError(f"capture_commit with commit {commit!r}: the walk reads the path on the host "
                             "(idx.tolist()); only a parked commit is captured")
        #: the runtime captures a commit only when every committing op's can be (passes/runtime.py)
        self.commit_graph = bool(capture_commit)

    @property
    def parks(self) -> bool:
        """Its commit parks the path's rows for the state's next call (`commit="parked"`)."""
        return self.commit_kind == "parked"

    def _options(self) -> dict:
        """The options set (not at today's default), as the plan digest records them."""
        out = {}
        if self.decay != "head":
            out["decay"] = self.decay
        if self.gate != "softplus":
            out.update(gate=self.gate, lower=self.lower)
        if self.beta_dtype != torch.float32:
            out["beta_dtype"] = str(self.beta_dtype)
        if self.parks:
            out["commit"] = self.commit_kind
        return out

    def weights(self) -> dict:
        out = {"conv": self.wc, "a_log": self.a_log, "dt_bias": self.dt_bias}
        for tag, op in (("qkvz", self.qkvz), ("ab", self.ab), ("out", self.outp), ("norm", self.norm)):
            out.update({f"{tag}.{k}": v for k, v in op.weights().items()})
        return out

    def _g_shape(self) -> tuple:
        return (self.Hv,) if self.decay == "head" else (self.Hv, self.Dk)

    def state(self, cap: int) -> StateDecl:
        held = ()
        if self.parks:
            y, g, beta, n = self.park
            held = ((y, (PARK_ROWS, self.C), self.dtype), (g, (PARK_ROWS,) + self._g_shape(), torch.float32),
                    (beta, (PARK_ROWS, self.Hv), torch.float32), (n, (1,), torch.int32))
        r = self.rec
        # the block's records, whether or not the commit is captured: g and beta in fp32, the parked rows' own dtype
        # (a bf16 or fp16 value is exact in it)
        scratch = ((self.tiles, (SLOTS, self.Hv, self.Dk, self.Dv), torch.float32),
                   (r["y"], (ROWS, self.C), self.dtype), (r["g"], (ROWS,) + self._g_shape(), torch.float32),
                   (r["beta"], (ROWS, self.Hv), torch.float32), (r["x"], (ROWS, self.C), self.dtype))
        return StateDecl(sections=(Section(self.S, (1, self.Hv, self.Dk, self.Dv), torch.float32),
                                   Section(self.conv, (1, self.C, self.taps - 1), self.dtype)),
                         scratch=scratch, held=held)

    def _records(self, rb: dict, **got) -> dict:
        """The block's records copied into the row buffers' scratch (fixed tensors), which the commit reads; each the pass's shape, its dtype (y, x) or fp32 for the gates (where the parked rows keep them:
        a widening, no rounding)."""
        sc, out = rb["scratch"], {}
        for k, t in got.items():
            dst = sc[self.rec[k]]
            exact = dst.dtype == t.dtype or (dst.dtype == torch.float32 and k in ("g", "beta")
                                             and t.dtype in (torch.bfloat16, torch.float16))
            if not exact or dst.shape != t.shape:
                raise ValueError(f"mix.gdn layer {self.layer}: the commit's {k} rows {tuple(t.shape)} {t.dtype}, kept "
                                 f"in {tuple(dst.shape)} {dst.dtype}")
            out[k] = dst.copy_(t)
        return out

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
        taps - 1 conv inputs. `commit="parked"`: the path's rows kept on the state for its next call, which walks them
        (the window moved now)."""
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

        def park(cctx):
            rec, idx, st, n = cctx.rb[("gdn", self.layer)], cctx.d["idx"], cctx.state, cctx.n
            if n > PARK_ROWS:
                raise ValueError(f"a parked commit of {n} rows: at most {PARK_ROWS}")
            py, pg, pb, pn = (st[k] for k in self.park)
            if rec["y"].dtype != py.dtype:
                raise ValueError(f"conv rows in {rec['y'].dtype}, parked in {py.dtype}: the rows would be rounded")
            py[:n].copy_(rec["y"].index_select(0, idx))
            pg[:n].copy_(rec["g"].index_select(0, idx))
            pb[:n].copy_(rec["beta"].index_select(0, idx))
            pn.fill_(n)
            conv = st[self.conv]
            x = rec["x"].index_select(0, idx)
            conv.copy_(torch.cat([conv, x.T.unsqueeze(0).to(conv.dtype)], -1)[..., 1 - self.taps:])
        if self.parks:
            return Step(self.name, f"{self.name}.commit", park, Props(True, "R", True), stateful=True, lanes="each",
                        launches=("index_select", "index_select"), scalars={"layer": self.layer, "commit": "parked"})
        return Step(self.name, f"{self.name}.commit", run, Props(True, "R", True), stateful=True, lanes="each",
                    launches=("gdn_walk", "index_select"), scalars={"layer": self.layer})

    def _walk_parked(self, st) -> None:
        """The parked rows walked into the state, in the order kept (the decode step's arithmetic), none left."""
        py, pg, pb, pn = (st[k] for k in self.park)
        n = int(pn[0])
        if n:
            rep = self.Hv // self.Hk
            S = st[self.S]
            s = S.view(self.Hv, self.Dk, self.Dv).float()
            for r in range(n):
                s, _ = _gdn_step(s, py[r], self.key_dim, self.Dk, pg[r], pb[r], rep)
            S.view(self.Hv, self.Dk, self.Dv).copy_(s)
            pn.zero_()

    def flush_step(self) -> Step:
        """`Runtime.flush`: the state's parked rows walked in now (kernels handed in: their `flush`)."""
        K = self.kernels
        if K is None:
            return Step(self.name, f"{self.name}.flush", lambda cctx: self._walk_parked(cctx.state),
                        Props(True, "R", True), stateful=True, lanes="each", launches=("gdn_walk",),
                        scalars={"layer": self.layer})

        def run(cctx):
            st = cctx.state
            K.flush(st[self.S], tuple(st[k] for k in self.park), self.key_dim, self.Hv // self.Hk)
        return Step(self.name, f"{self.name}.flush", run, Props(True, "R", True), stateful=True, lanes="each",
                    launches=(f"{K.__name__}.flush",), scalars={"layer": self.layer, "kernels": K.__name__})

    def drop_step(self) -> Step:
        """`Runtime.drop_parked`: the state's parked rows forgotten."""
        return Step(self.name, f"{self.name}.drop", lambda cctx: cctx.state[self.park[3]].zero_(),
                    Props(True, "R", True), stateful=True, lanes="each", launches=("zero",),
                    scalars={"layer": self.layer})

    def _kernel_lane(self, regime):
        """The row kernels handed in: the parked rows to the row kernel (`pre=`), a prompt chunk a chain of rows (the
        window moved to its last taps, the state written)."""
        K, rep = self.kernels, self.Hv // self.Hk
        kw = {"decay": self.decay, "gate": self.gate, "lower": self.lower, "beta_dtype": self.beta_dtype}

        def lane(ctx, p, qkvz, ab):
            st, d = p.state, p.d
            pre = tuple(st[k] for k in self.park) if self.parks else None
            conv = st[self.conv]
            if regime == "chunk":
                y, g, beta = K.gdn_pre(qkvz, conv, self.wc, d["csrc"], ab, self.a_log, self.dt_bias, **kw)
                conv.copy_(torch.cat([conv, qkvz[:, :self.C].T.unsqueeze(0).to(conv.dtype)], -1)[..., 1 - self.taps:])
                tiles, write = torch.empty(0, dtype=torch.float32, device=qkvz.device), True
            else:
                y, g, beta = K.gdn_pre(qkvz, conv, self.wc, d["csrc"], ab, self.a_log, self.dt_bias, shift=ctx.write,
                                       **kw)
                tiles, write = p.rb["scratch"][self.tiles], ctx.write
            o = K.gdn_rows(y, self.key_dim, g, beta, st[self.S], tiles, d["gctl"], rep, write, pre=pre)
            return y, g, beta, o
        return lane

    def _lane(self, device, regime):
        if self.kernels is not None:
            return self._kernel_lane(regime)
        rep = self.Hv // self.Hk
        host = self._host(device)
        if host:
            kw = {k: v for k, v in (("decay", self.decay), ("gate", self.gate), ("lower", self.lower),
                                    ("beta_dtype", self.beta_dtype)) if k in self._options()}

            def lane(ctx, p, qkvz, ab):
                st, d = p.state, p.d
                if self.parks:
                    self._walk_parked(st)
                if regime == "chunk":
                    conv = st[self.conv]
                    y, g, beta = gdn_pre_reference(qkvz, conv, self.wc, d["csrc"], ab, self.a_log, self.dt_bias, **kw)
                    conv.copy_(torch.cat([conv, qkvz[:, :self.C].T.unsqueeze(0).to(conv.dtype)], -1)[..., 1 - self.taps:])
                    tiles, write = None, True
                else:
                    y, g, beta = gdn_pre_reference(qkvz, st[self.conv], self.wc, d["csrc"], ab, self.a_log,
                                                   self.dt_bias, shift=ctx.write, **kw)
                    tiles, write = p.rb["scratch"][self.tiles], ctx.write
                o = gdn_rows_reference_ctl(y, self.key_dim, g, beta, st[self.S], tiles, d["gctl"], rep, write)
                return y, g, beta, o
            return lane
        forms = sorted(self._options()) + (["fp32 gate rows"] if getattr(self.ab, "f32", False) else [])
        if forms:
            raise ValueError(f"mix.gdn layer {self.layer}: the shared row kernels take the head decay, the softplus "
                             f"gate, bf16 gate rows, fp32 beta and the walked commit; {', '.join(forms)} bind on a "
                             "host until a device kernel takes them")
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
                rec = self._records(p.rb, y=y, g=g, beta=beta, x=qkvz[:, :C])
                p.rb.setdefault(("gdn", self.layer), {}).update(rec)
            return norm_s(ctx, o.reshape(-1, Dv), qkvz[:, C:].reshape(-1, Dv)).view(o.shape[0], -1)

        def core_fn(ctx, qkvz, ab):
            if len(ctx.parts) == 1:
                return one(ctx, ctx.parts[0], qkvz, ab)
            hh = torch.empty(qkvz.shape[0], self.Hv * Dv, dtype=self.dtype, device=qkvz.device)
            for p in ctx.parts:
                hh[p.sl] = one(ctx, p, qkvz[p.sl], ab[p.sl])
            return hh
        K = self.kernels
        props = Props(True, "R", regime != "chunk" or self._host(device) or K is not None)
        launches = ("gdn_pre", "gdn_rows", "gated_norm") if K is None else \
            (f"{K.__name__}.gdn_pre", f"{K.__name__}.gdn_rows", "gated_norm")
        core = Step(self.name, f"{self.name}.core/{regime}", core_fn, props, stateful=True, lanes="each",
                    launches=launches,
                    scalars={"key_heads": self.Hk, "value_heads": self.Hv, "key_dim": self.Dk, "value_dim": Dv,
                             "taps": self.taps, "eps": self.eps, **self._options(),
                             **({} if K is None else {"kernels": K.__name__})}, subs=(norm_s,))

        def run(ctx, x):
            return out_s(ctx, core(ctx, qkvz_s(ctx, x), ab_s(ctx, x)))
        return [composite(self.name, f"{self.name}/{regime}", run, (qkvz_s, ab_s, core, out_s), stateful=True,
                          scalars={"layer": self.layer})]
