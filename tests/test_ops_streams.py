"""ENG-500 (R42): `residual.mixer_hc` and `mix.gdn` on the CPU (their host references), on Flash-Next's tiny weights
(tests/fn_tiny.py).

  1  mixer streams: the start, the mixer, the close (and the close that takes the combine) and the head's mixer give a
     block's rows the one-row calls' rows; the mixer and the inject follow Flash-Next's reference (`mixer`,
     `inject`) within bf16 rounding
  2  the gated delta rule: a chain block's rows (the state kept) are the decode-step calls' rows (each shifting the
     window and writing the state), a tree's rows are its paths' chain rows, a prompt chunk's rows and end state are
     the steps' rows and state, bit for bit; a row follows Flash-Next's reference `gdn` within bf16 rounding

Run: python tests/test_ops_streams.py
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from engine.methods.formats.bf16 import Plain  # noqa: E402
from engine.methods.formats.int8_rows import Int8Rows  # noqa: E402
from engine.methods.ops.linear import Linear  # noqa: E402
from engine.methods.ops.mix_gdn import MixGDN  # noqa: E402
from engine.methods.ops.mlp_combine import Combine  # noqa: E402
from engine.methods.ops.residual_mixer_hc import ResidualMixerHC  # noqa: E402
from families.lanes import Ctx, Part  # noqa: E402



def _rowwise(x, w, out=None, f32=False):
    """A product a row at a time: a CPU BLAS may change a row's bits with the call's row count."""
    y = torch.cat([torch.nn.functional.linear(x[i:i + 1], w) for i in range(x.shape[0])])
    y = y.float() if f32 else y
    return y if out is None else out.copy_(y)


FMT = [Int8Rows(), Plain(rows=_rowwise, rows_max=1 << 30)]


def _tiny():
    from fn_tiny import tiny
    return tiny()


def _same(a, b, what):
    if isinstance(a, tuple):
        for x, y in zip(a, b):
            if x is None or y is None:
                assert x is y, what
                continue
            _same(x, y, what)
        return
    assert a.dtype == b.dtype and a.shape == b.shape, (what, a.dtype, b.dtype, a.shape, b.shape)
    assert torch.equal(a, b), (what, (a.float() - b.float()).abs().max().item())


def _close(a, b, what, tol=3e-2):
    err = (a.float() - b.float()).abs().max().item()
    assert err <= tol * max(1.0, b.float().abs().max().item()), (what, err)


def _mixer(cfg, W, p):
    down = torch.cat([W[p + ".input_mix_weight_down.weight"], W[p + ".block_inject_weight.weight"]]).half()
    return down, W[p + ".input_mix_weight_up.weight"].half()


def _rows(step, M, *ins):
    """The one-row calls of `step` over M rows of each input, stacked like the block's output."""
    outs = [step(None, *(x[i:i + 1] for x in ins)) for i in range(M)]
    if isinstance(outs[0], tuple):
        return tuple(None if outs[0][j] is None else torch.cat([o[j] for o in outs]) for j in range(len(outs[0])))
    return torch.cat(outs)


def test_mixer_streams_twins_and_reference():
    from engine.models.flashnext.ref import FlashNextRef
    cfg, W, tables = _tiny()
    H, hc, eps = cfg.hidden_size, cfg.hc_count, cfg.rms_norm_eps
    res = ResidualMixerHC(H, hc, eps)
    p = "layers.0.attn_hyper_connection"
    down, up = _mixer(cfg, W, p)
    R = W[p + ".input_mix_weight_down.weight"].shape[0]
    w_norm, w_next = W[p + ".hc_norm.weight"].to(torch.bfloat16), W["layers.0.mlp_hyper_connection.hc_norm.weight"].to(torch.bfloat16)
    g = torch.Generator().manual_seed(1)
    M = 7
    h = torch.randn(M, hc * H, generator=g).to(torch.bfloat16)
    out = torch.randn(M, H, generator=g).to(torch.bfloat16)
    start, opn = res.start("block", "cpu", w_norm), res.open("block", "cpu", down, up)
    close, fin = res.close("block", "cpu", rank=R, next_norm=w_next), res.final("block", "cpu", down, up)
    n = start(None, h)
    x, di = opn(None, n)
    _same(n, _rows(start, M, h), "start")
    _same((x, di), _rows(opn, M, n), "the mixer")
    _same(close(None, h, out, di), _rows(close, M, h, out, di), "the close")
    _same(fin(None, n), _rows(fin, M, n), "the head's mixer")
    last = res.close("block", "cpu", rank=R, next_norm=None)(None, h, out, di)
    assert last[1] is None, "no next norm: the streams only"
    ids = torch.tensor([[0, 3], [2, 1], [1, 0], [3, 2], [0, 1], [2, 3], [1, 2]], dtype=torch.int32)
    wts, yd = torch.rand(M, 2, generator=g), torch.randn(M * 2, H, generator=g)
    absorb = res.close("block", "cpu", absorb=Combine(), rank=R, next_norm=w_next)
    _same(absorb(None, h, (yd, ids, wts), di), close(None, h, Combine().bind("block")[0](None, yd, ids, wts), di),
          "the close that takes the combine")
    ref = FlashNextRef(cfg, {k: (v.to(torch.bfloat16) if torch.is_tensor(v) else v) for k, v in W.items()}, tables)
    xr, _, inj = ref.mixer(h, p)
    _close(x, xr, "the mixer against the reference")
    _close(close(None, h, out, di)[0], ref.inject(h, out, inj), "the inject against the reference")


def _gdn(cfg, W, li=0):
    p = f"layers.{li}.linear_attn."
    qkvz = torch.cat([W[p + "in_proj_qkv.weight"], W[p + "in_proj_z.weight"]]).to(torch.bfloat16)
    ab = torch.cat([W[p + "in_proj_a.weight"], W[p + "in_proj_b.weight"]]).half()
    return MixGDN(li, Linear(qkvz, FMT), Linear(ab, [Int8Rows(bf16=True)]),
                  Linear(W[p + "out_proj.weight"].to(torch.bfloat16), FMT), W[p + "conv1d.weight"], W[p + "A_log"],
                  W[p + "dt_bias"], W[p + "norm.weight"].to(torch.bfloat16), cfg.linear_num_key_heads,
                  cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim, cfg.rms_norm_eps,
                  sigmoid_gate=cfg.output_gate_type == "sigmoid")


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
    # the op's declared scratch at M rows (its tiles M deep, its block records M rows)
    from engine.methods.passes.stage import scratch_shape
    sc = {name: torch.zeros(*scratch_shape(shape, M, M), dtype=dt) for name, shape, dt in op.state(64).scratch}
    return Part(st, d, {"scratch": sc}, M, slice(0, M))


def _steps(op, st, x):
    """Each row of x as a decode step (the window shifted, the state written)."""
    row = op.bind("row", "cpu")[0]
    return torch.cat([row(Ctx("row", [_lane(op, st, [-1])], write=True), x[i:i + 1]) for i in range(x.shape[0])])


def test_gated_delta_rule_twins_chunks_and_reference():
    from engine.models.flashnext.ref import FNState, FlashNextRef
    cfg, W, tables = _tiny()
    op = _gdn(cfg, W)
    g = torch.Generator().manual_seed(2)
    warm = torch.randn(5, cfg.hidden_size, generator=g).to(torch.bfloat16)
    base = _State(op)
    _steps(op, base, warm)                                     # a state that is not zeros
    x = torch.randn(6, cfg.hidden_size, generator=g).to(torch.bfloat16)
    blk = op.bind("block", "cpu")[0]
    a = base.copy()
    S0, c0 = a[op.S].clone(), a[op.conv].clone()
    got = blk(Ctx("block", [_lane(op, a, list(range(-1, 5)))]), x)
    assert torch.equal(a[op.S], S0) and torch.equal(a[op.conv], c0), "a block keeps the state"
    b = base.copy()
    _same(got, _steps(op, b, x), "a chain block against its decode steps")
    tree = [-1, 0, 1, 0, 3, 3]
    t = base.copy()
    rows = blk(Ctx("block", [_lane(op, t, tree)]), x)
    for leaf, path in ((2, [0, 1, 2]), (4, [0, 3, 4]), (5, [0, 3, 5])):
        c = base.copy()
        _same(rows[leaf:leaf + 1], _steps(op, c, x[path])[-1:], f"tree row {leaf} against its path")
    ch = base.copy()
    chunk = op.bind("chunk", "cpu")[0]
    got_c = chunk(Ctx("chunk", [_lane(op, ch, list(range(-1, 5)))], write=True), x)
    _same(got_c, got, "a chunk's rows")
    _same(ch[op.S], b[op.S], "a chunk's end state")
    _same(ch[op.conv], b[op.conv], "a chunk's end window")
    ref = FlashNextRef(cfg, {k: (v.to(torch.bfloat16) if torch.is_tensor(v) else v) for k, v in W.items()}, tables)
    rst, fresh = FNState(), _State(op)
    for i in range(3):
        want = ref.gdn(x[i:i + 1], 0, rst)
        _close(_steps(op, fresh, x[i:i + 1]), want, f"row {i} against the reference")
    return "a chain, a tree and a chunk equal the decode steps; the rows follow the reference"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
