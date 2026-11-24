"""ENG-591 (WP3): the op options on the CPU (their host forms), each off by default.

  1  `mix.gdn`'s forms (a decay a key channel, the bounded gate, beta rounded to bf16, fp32 gate rows): a chain
     block's rows are the decode steps' rows, a tree's rows its paths' chain rows, a prompt chunk's rows, end state and
     window the steps', bit for bit; the gates and the delta rule follow the recurrence they name (a transcription of
     it) within fp32 rounding; fp32 gate rows are read unrounded; on a device the shared row kernels refuse every form
  2  `mix.gdn`'s parked commit, on a two-layer model of the forms: the commit keeps the path's rows on the state and
     moves the window; the next decode step, the next verify and its commit, a flush, a joint pass of two parked lanes
     and a prompt pass give the decode steps' (and the walked commit's) bits; a state put back from a snapshot and its
     parked rows dropped decodes as the snapshot did; the held rows are no part of the stored state; nothing is
     computed outside a step; the self-check passes at every width
  3  options off: each op's steps describe themselves as before (no option in the plan digest); a set option is in it

Run: python tests/test_ops_options.py
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from engine.methods.formats.bf16 import Plain  # noqa: E402
from engine.methods.ops.embed import Embed  # noqa: E402
from engine.methods.ops.head import Head  # noqa: E402
from engine.methods.ops.linear import Linear  # noqa: E402
from engine.methods.ops.mix_gdn import MixGDN, gdn_pre_reference  # noqa: E402
from engine.methods.ops.mlp_dense import DenseMLP  # noqa: E402
from engine.methods.ops.pick import Pick  # noqa: E402
from engine.methods.ops.residual_add import ResidualAdd  # noqa: E402
from engine.methods.passes import trace as T  # noqa: E402
from engine.methods.passes.plan import Model, Site  # noqa: E402
from engine.methods.passes.runtime import Runtime  # noqa: E402
from engine.methods.passes.selfcheck import self_check  # noqa: E402
from families import toy  # noqa: E402
from families.lanes import Ctx, Part  # noqa: E402

FMT = [Plain(rows=toy.rowwise, rows_max=1 << 30)]
#: the forms one at a time and all together (the key-channel decay with the bounded gate and bf16 beta)
FORMS = ({"decay": "channel", "gate": "bounded", "lower": -5.0, "beta_dtype": torch.bfloat16},
         {"decay": "channel"}, {"gate": "bounded", "lower": -5.0}, {"beta_dtype": torch.bfloat16})
H, HK, HV, DK, DV, TAPS = 32, 2, 2, 8, 8, 4


def rows32(x, w, out=None, f32=False):
    """A product a row at a time in fp32 (gate rows that are never rounded to bf16)."""
    y = torch.cat([F.linear(x[i:i + 1].float(), w.float()) for i in range(x.shape[0])])
    return y if out is None else out.copy_(y)


def _same(a, b, what):
    assert a.dtype == b.dtype and a.shape == b.shape, (what, a.dtype, b.dtype, a.shape, b.shape)
    assert torch.equal(a, b), (what, (a.float() - b.float()).abs().max().item())


def _gdn(li=0, seed=0, f32=True, **opts):
    """A small mixer of the forms' shapes (key heads = value heads), random weights; `opts` its options."""
    g = torch.Generator().manual_seed(300 + 7 * li + seed)

    def r(*shape, scale=0.2, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=g) * scale).to(dtype)
    C = 2 * HK * DK + HV * DV
    channel = opts.get("decay") == "channel"
    W = HV * DK if channel else HV
    ab = Linear(r(W + HV, H, scale=0.5, dtype=torch.float32), [Plain(rows=rows32, rows_max=1 << 30)], f32=True) if f32 \
        else Linear(r(2 * HV, H, scale=0.5), FMT)
    return MixGDN(li, Linear(r(C + HV * DV, H), FMT), ab, Linear(r(H, HV * DV), FMT), r(C, 1, TAPS, scale=0.5),
                  r(HV, scale=0.5, dtype=torch.float32), r(W, scale=0.5, dtype=torch.float32),
                  r(DV, scale=1.0) + 1, HK, HV, DK, DV, 1e-6, sigmoid_gate=True, **opts)


class _State(dict):
    def __init__(self, op, cap=64):
        super().__init__()
        for s in op.state(cap).sections:
            self[s.name] = torch.zeros(s.shape, dtype=s.dtype)
        self.length, self.cap = 0, cap

    def copy(self):
        out = _State.__new__(_State)
        dict.__init__(out, {k: v.clone() for k, v in self.items()})
        out.length, out.cap = self.length, self.cap
        return out


def _lane(op, st, parents):
    from tools import fn_seq_kernels as SK
    M = len(parents)
    ctl, _ = SK.tree_ctl(parents)
    d = {"csrc": torch.tensor(SK.window_src(parents, (3, 2, 1), 3), dtype=torch.int32),
         "gctl": torch.tensor(ctl, dtype=torch.int32)}
    return Part(st, d, {"scratch": {op.tiles: torch.zeros(M, op.Hv, op.Dk, op.Dv)}}, M, slice(0, M))


def _steps(op, st, x):
    row = op.bind("row", "cpu")[0]
    return torch.cat([row(Ctx("row", [_lane(op, st, [-1])], write=True), x[i:i + 1]) for i in range(x.shape[0])])


def _recurrence(q, k, v, g, beta, S):
    """The delta rule with a decay a key channel, as its reference states it (fp32, row after row): the state decayed
    by exp(g) on each key row, the delta step, the read; q and k l2-normed (1e-6), q times Dk ** -0.5."""
    def l2(x):
        return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)
    q, k = l2(q) * q.shape[-1] ** -0.5, l2(k)
    out = []
    for i in range(q.shape[0]):
        S = S * g[i].exp().unsqueeze(-1)
        kv = (S * k[i].unsqueeze(-1)).sum(-2)
        S = S + k[i].unsqueeze(-1) * ((v[i] - kv) * beta[i].unsqueeze(-1)).unsqueeze(-2)
        out.append((S * q[i].unsqueeze(-1)).sum(-2))
    return torch.stack(out), S


def test_the_mixers_forms_are_twins_and_follow_their_recurrence():
    gen = torch.Generator().manual_seed(2)
    warm = torch.randn(5, H, generator=gen).to(torch.bfloat16)
    x = torch.randn(6, H, generator=gen).to(torch.bfloat16)
    for opts in FORMS:
        op = _gdn(**opts)
        base = _State(op)
        _steps(op, base, warm)                                 # a state that is not zeros
        blk = op.bind("block", "cpu")[0]
        a = base.copy()
        got = blk(Ctx("block", [_lane(op, a, list(range(-1, 5)))]), x)
        assert torch.equal(a[op.S], base[op.S]) and torch.equal(a[op.conv], base[op.conv]), "a block keeps the state"
        b = base.copy()
        _same(got, _steps(op, b, x), f"{opts}: a chain block against its decode steps")
        tree = [-1, 0, 1, 0, 3, 3]
        rows = blk(Ctx("block", [_lane(op, base.copy(), tree)]), x)
        for leaf, path in ((2, [0, 1, 2]), (4, [0, 3, 4]), (5, [0, 3, 5])):
            _same(rows[leaf:leaf + 1], _steps(op, base.copy(), x[path])[-1:], f"{opts}: tree row {leaf}")
        ch = base.copy()
        got_c = op.bind("chunk", "cpu")[0](Ctx("chunk", [_lane(op, ch, list(range(-1, 5)))], write=True), x)
        _same(got_c, got, f"{opts}: a chunk's rows")
        _same(ch[op.S], b[op.S], f"{opts}: a chunk's end state")
        _same(ch[op.conv], b[op.conv], f"{opts}: a chunk's end window")
    # the gates and the delta rule of the forms against their definitions, from the op's own conv outputs
    op = _gdn(**FORMS[0])
    st = _State(op)
    qkvz = op.qkvz.bind("block", "cpu")[0](None, x)
    ab = op.ab.bind("block", "cpu")[0](None, x)
    assert ab.dtype == torch.float32
    lane = _lane(op, st, list(range(-1, 5)))
    y, g, beta = gdn_pre_reference(qkvz, st[op.conv], op.wc, lane.d["csrc"], ab, op.a_log, op.dt_bias,
                                   decay="channel", gate="bounded", lower=-5.0, beta_dtype=torch.bfloat16)
    f, bl = ab[:, :HV * DK].view(-1, HV, DK), ab[:, HV * DK:]
    want_g = torch.sigmoid((f + op.dt_bias.view(HV, DK)) * op.a_log.exp().view(HV, 1)) * -5.0
    _same(g, want_g, "the bounded gate a key channel")
    _same(beta, torch.sigmoid(bl).to(torch.bfloat16).float(), "beta rounded to bf16 after the sigmoid")
    assert bool((g < 0).all() and (g > -5.0).all()), "the bounded gate lies in (lower, 0)"
    kd = HK * DK
    q, k, v = y[:, :kd].float().view(-1, HK, DK), y[:, kd:2 * kd].float().view(-1, HK, DK), \
        y[:, 2 * kd:].float().view(-1, HV, DV)
    want_o, want_S = _recurrence(q, k, v, g, beta, torch.zeros(HV, DK, DV))
    S = torch.zeros(1, HV, DK, DV)
    from engine.methods.ops.mix_gdn import gdn_rows_reference_ctl
    o = gdn_rows_reference_ctl(y, kd, g, beta, S, None, lane.d["gctl"], 1, True)
    err_o, err_S = (o.float() - want_o).abs().max().item(), (S[0] - want_S).abs().max().item()
    assert err_o < 1e-2 * max(1.0, want_o.abs().max().item()), err_o      # the rows are bf16
    assert err_S < 1e-5 * max(1.0, want_S.abs().max().item()), err_S      # the state fp32
    err = max(err_o, err_S)
    # fp32 gate rows are read as they come: the same rows rounded to bf16 give other gates
    _, g16, _ = gdn_pre_reference(qkvz, st[op.conv], op.wc, lane.d["csrc"], ab.to(torch.bfloat16), op.a_log,
                                  op.dt_bias, decay="channel", gate="bounded", lower=-5.0, beta_dtype=torch.bfloat16)
    assert not torch.equal(g, g16), "fp32 gate rows rounded somewhere"
    return f"{len(FORMS)} forms: chains, trees and chunks equal the decode steps; the recurrence within {err:.1e}"


def test_the_shared_row_kernels_refuse_the_forms_on_a_device():
    cases = [dict(f) for f in FORMS] + [{"commit": "parked"}, {}]           # {}: fp32 gate rows alone
    for opts in cases:
        op = _gdn(**opts)
        for regime in ("row", "block", "chunk"):
            try:
                op._lane("cuda", regime)
            except ValueError as e:
                assert "bind on a host" in str(e), (opts, str(e))
            else:
                raise AssertionError(f"{opts} bound on a device in the {regime} regime")
    plain = _gdn(f32=False)
    assert plain._options() == {} and not plain.parks
    assert all(callable(plain._lane("cuda", r)) for r in ("row", "block")), "today's form binds on a device"
    return f"{len(cases)} forms (fp32 gate rows among them) refused on a device; today's binds"


def _model(commit="walk", layers=2, block_rows=8, vocab=64, seed=0, opts=None) -> Model:
    """Layers of the forms' mixer (all of them by default), each with a dense MLP, on tests/families/toy.py's residual
    and products."""
    g = torch.Generator().manual_seed(100 + seed)

    def r(*shape, scale=0.2):
        return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16)
    opts = FORMS[0] if opts is None else opts
    sites = []
    for li in range(layers):
        sites.append(Site(_gdn(li, seed, commit=commit, **opts), close={"next_norm": r(H, scale=1.0)}))
        sites.append(Site(DenseMLP(Linear(r(H, 48), FMT), 48, gate_up=Linear(r(96, H), FMT)),
                          close={"next_norm": r(H, scale=1.0)}))
    return Model(embed=Embed(r(vocab, H, scale=1.0)), residual=ResidualAdd(toy.add_rms, 1e-6), sites=sites,
                 head=Head(r(vocab, H), FMT), pick=Pick(), vocab=vocab, hidden=H, dtype=torch.bfloat16,
                 begin={"norm": r(H, scale=1.0)}, block_rows=block_rows)


PROMPT = [5, 9, 31, 17, 22]


def _fed(rt, prompt=PROMPT, cap=64):
    st = rt.new_state(cap)
    for t in prompt:
        rt.decode(t, st)
        st.length += 1
    return st


def _decoded(rt, st, toks):
    out = None
    for t in toks:
        out = rt.decode(t, st)["logits"][0].clone()
        st.length += 1
    return out


def _sections(st):
    return {k: v.clone() for k, v in st.sections().items()}


def _equal_sections(a, b, what):
    sa, sb = _sections(a), _sections(b)
    bad = [k for k in sa if not torch.equal(sa[k], sb[k])]
    assert not bad, (what, bad)


def test_the_parked_commit_is_the_decode_steps():
    rt, walk = Runtime(_model("parked"), "cpu", 64), Runtime(_model("walk"), "cpu", 64)
    assert [op.parks for op in rt.parkers] == [True, True] and walk.parkers == []
    a, b, w = _fed(rt), _fed(rt), _fed(walk)
    S0 = _sections(a)
    rt.verify([7, 11, 23, 44, 31], [-1, 0, 1, 0, 3], a)
    walk.verify([7, 11, 23, 44, 31], [-1, 0, 1, 0, 3], w)
    rt.commit(a, [0, 3, 4])
    walk.commit(w, [0, 3, 4])
    _decoded(rt, b, [7, 44, 31])
    assert rt.parked(a) and a.parked == 3 and a.length == b.length == len(PROMPT) + 3
    now = _sections(a)
    for k in now:
        if ".conv." in k:
            _same(now[k], _sections(b)[k], f"{k}: the window moves at the commit")
        else:
            _same(now[k], S0[k], f"{k}: the matrix waits for the next call")
    held = a.held()
    assert set(held) == {f"gdn.park.{x}.{li}" for x in ("y", "g", "beta", "n") for li in (0, 1)}
    assert not set(held) & set(a.names()) and a.signature() == w.signature() and a.names() == w.names()
    # the next decode step takes the rows in: the decode steps' logits and state, and the walked commit's
    la, lb, lw = _decoded(rt, a, [19]), _decoded(rt, b, [19]), _decoded(walk, w, [19])
    _same(la, lb, "the decode step after a parked commit")
    _same(la, lw, "the parked commit against the walked one")
    assert not rt.parked(a)
    _equal_sections(a, b, "after the decode step")
    # a verify after a parked commit, then its commit and a flush
    rt.verify([3, 4, 5, 6], [-1, 0, 1, 2], a)
    rt.commit(a, [0, 1])
    got = rt.verify([8, 9, 10], [-1, 0, 1], a)["logits"][:3].clone()
    assert not rt.parked(a)
    _decoded(rt, b, [3, 4])
    want = rt.verify([8, 9, 10], [-1, 0, 1], b)["logits"][:3].clone()
    _same(got, want, "a verify after a parked commit")
    rt.commit(a, [0, 1, 2])
    _decoded(rt, b, [8, 9, 10])
    assert rt.parked(a)
    rt.flush(a)
    assert not rt.parked(a) and int(a["gdn.park.n.0"][0]) == 0
    _equal_sections(a, b, "a flush")
    rt.flush(a)                                                # nothing parked: nothing done
    _equal_sections(a, b, "a second flush")
    return "commit -> decode, commit -> verify -> commit -> flush: the decode steps' bits"


def test_parked_lanes_snapshots_prompts_and_the_self_check():
    rt, walk = Runtime(_model("parked"), "cpu", 64), Runtime(_model("walk"), "cpu", 64)
    # two lanes with rows parked, in one joint pass: each lane's rows the walked lanes' lone verify
    a, b, a2, b2 = _fed(rt), _fed(rt, PROMPT[:2]), _fed(walk), _fed(walk, PROMPT[:2])
    for st, w, (t, p, path) in zip((a, b), (a2, b2), (([7, 11, 23], [-1, 0, 1], [0, 1, 2]),
                                                       ([5, 6, 47, 3], [-1, 0, 0, 2], [0, 2, 3]))):
        rt.verify(t, p, st)
        rt.commit(st, path)
        walk.verify(t, p, w)
        walk.commit(w, path)
    assert rt.parked(a) and rt.parked(b)
    blocks = (([7, 11, 23, 44], [-1, 0, 1, 1]), ([5, 6, 47], [-1, 0, 1]))
    rbs = rt.verify_multi([(t, p, st) for (t, p), st in zip(blocks, (a, b))])
    joint = [rb["logits"][:len(t)].clone() for rb, (t, _) in zip(rbs, blocks)]
    assert not rt.parked(a) and not rt.parked(b)
    for (t, p), st, want in zip(blocks, (a2, b2), joint):
        _same(walk.verify(t, p, st)["logits"][:len(t)], want, "a parked lane in the joint pass")
    # a prompt pass after a parked commit
    c, c2 = _fed(rt), _fed(walk)
    for r_, st in ((rt, c), (walk, c2)):
        r_.verify([7, 11, 23], [-1, 0, 1], st)
        r_.commit(st, [0, 1])
    lc = rt.prompt(c, [40, 41, 12, 7, 3, 9, 30])
    _same(lc, walk.prompt(c2, [40, 41, 12, 7, 3, 9, 30]), "a prompt pass after a parked commit")
    assert not rt.parked(c)
    _equal_sections(c, c2, "after the prompt pass")
    # a state put back from a snapshot: its parked rows dropped, it decodes as the snapshot did
    d, e = _fed(rt), _fed(rt)
    snap = d.clone()
    rt.verify([7, 11, 23], [-1, 0, 1], d)
    rt.commit(d, [0, 1, 2])
    d.restore(snap)
    d.length = e.length
    rt.drop_parked(d)
    assert not rt.parked(d) and int(d["gdn.park.n.1"][0]) == 0
    _same(_decoded(rt, d, [19, 4]), _decoded(rt, e, [19, 4]), "a restored state with its parked rows dropped")
    # a new sequence in the same buffers: nothing held, nothing parked
    rt.verify([3, 4], [-1, 0], d)
    rt.commit(d, [0, 1])
    d.reset_inplace()
    assert d.parked == 0 and all(not t.any() for t in d.held().values())
    # D49: decode, verify, a parked commit, the joint pass, a flush and a drop issue nothing outside a step
    f = _fed(rt)
    with T.Recorder() as rec:
        rt.decode(11, f, trace=rec)
        f.length += 1
        rt.verify([7, 11, 23, 44], [-1, 0, 1, 0], f, trace=rec)
        rt.commit(f, [0, 3], trace=rec)
        rt.flush(f, trace=rec)
        rt.verify([7, 8], [-1, 0], f, trace=rec)
        rt.commit(f, [0, 1], trace=rec)
        rt.verify_multi([([7, 8], [-1, 0], f), ([9, 10, 11], [-1, 0, 1], a)], trace=rec)
        rt.drop_parked(f, trace=rec)
    assert rec.outside() == [], [(ev["name"], ev["kind"]) for ev in rec.outside()[:5]]
    steps = {ev["step"] for ev in rec.events if ev["step"]}
    assert {"mix.gdn.commit", "mix.gdn.flush", "mix.gdn.drop", "mix.gdn.core/block"} <= steps, steps
    # the self-check at every width, prompt fed by decode steps and by the prompt pass
    for feed in ("decode", None):
        res = self_check(rt, PROMPT + [40, 41, 12], feed=feed, log=None)
        assert res["ok"] and sorted(w_ for c_, w_ in res["cases"] if c_ == "chain") == list(range(2, 9)), res
    return "joint pass, prompt, snapshot, reset, D49 and the self-check"


def _core(plan):
    """The mixer's core step of a plan's first site."""
    mix = [s for s in plan.steps() if s.name.startswith("mix.gdn/")][0]
    return [s for s in mix.subs if s.name.startswith("mix.gdn.core")][0]


def test_options_off_are_todays_steps_and_set_options_are_in_the_digest():
    from engine.methods.passes import plan as P
    keys = {"key_heads", "value_heads", "key_dim", "value_dim", "taps", "eps"}
    assert set(_core(P.compile(toy.model(layers=1), "block")).scalars) == keys
    assert set(_core(P.compile(_model(layers=1, opts={}), "block")).scalars) == keys, "no option set"
    named = {"decay": "decay", "gate": "gate", "lower": "lower", "beta_dtype": "beta_dtype"}
    seen = set()
    for commit in ("walk", "parked"):
        for opts in FORMS:
            pl = P.compile(_model(commit, layers=1, opts=opts), "block")
            assert pl.digest() not in seen
            seen.add(pl.digest())
            sc = _core(pl).scalars
            assert {k for k in sc if k not in keys} == {named[k] for k in opts} | ({"commit"} if commit == "parked"
                                                                                  else set()), sc
    return f"{len(seen)} option sets, a digest each"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
