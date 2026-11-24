"""ENG-601 (WP9): tools/k_gdn_kc.py, the channel decay's row kernels, and `mix.gdn`'s kernels handed in.

  1  the hand-in on the host: `MixGDN(kernels=k_gdn_kc.REFERENCE)` runs the lane the device kernels take (the parked
     rows handed to the row call, which folds them and zeroes their count; a flush its call over no rows; a prompt
     chunk a chain of rows) and gives the host lane's bits in every path: decode, a tree verify and its parked commit,
     the decode step after it, a verify after a commit, a flush, a joint pass of two parked lanes, a prompt pass after
     a commit, a snapshot with its parked rows dropped; the self-check passes at every width; nothing is computed
     outside a step
  2  the plan: without kernels every step is as before; with them the core and the flush name the kernels
  3  the device kernels against the reference and against themselves (CUDA only; ENG-605 runs it): gdn_pre's conv
     rows to the bit and its gates within fp32 rounding; a chain block's rows and state the one-row calls', a tree's
     rows its paths' chain rows, to the bit; the fold the walked rows' state and the next row's output, to the bit,
     and the count zeroed; the flush the fold; the rows within the thresholds below of the fp32 reference

Run: python tests/test_k_gdn_kc.py
"""

from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from engine.methods.passes import trace as T  # noqa: E402
from engine.methods.passes.runtime import Runtime  # noqa: E402
from engine.methods.passes.selfcheck import self_check  # noqa: E402
from tools import k_gdn_kc as KC  # noqa: E402
import test_ops_options as O  # noqa: E402

#: the forms the channel kernels take (O.FORMS[0]: channel decay, bounded gate, beta rounded to bf16)
FORM = O.FORMS[0]
#: device thresholds against the fp32 reference, written before any device run: max |dev - ref| / max |ref|
TOL_OUT, TOL_STATE, TOL_GATE = 1e-2, 1e-4, 1e-6


def _runtimes():
    host = Runtime(O._model("parked", opts=dict(FORM)), "cpu", 64)
    kern = Runtime(O._model("parked", opts=dict(FORM, kernels=KC.REFERENCE)), "cpu", 64)
    assert all(op.kernels is KC.REFERENCE for op in kern.parkers) and all(op.kernels is None for op in host.parkers)
    return host, kern


def _script(rt):
    """The paths of WP3's parked-commit tests, every logit row and the states' sections and held rows after each."""
    out = []

    def keep(st, *xs):
        out.extend(x.clone() for x in xs)
        out.extend(v.clone() for _, v in sorted(st.sections().items()))
        out.extend(v.clone() for _, v in sorted(st.held().items()))
    a, b = O._fed(rt), O._fed(rt, O.PROMPT[:2])
    keep(a)
    keep(a, rt.verify([7, 11, 23, 44, 31], [-1, 0, 1, 0, 3], a)["logits"][:5])
    rt.commit(a, [0, 3, 4])
    keep(a)
    keep(a, O._decoded(rt, a, [19]))
    keep(a, rt.verify([3, 4, 5, 6], [-1, 0, 1, 2], a)["logits"][:4])
    rt.commit(a, [0, 1])
    keep(a, rt.verify([8, 9, 10], [-1, 0, 1], a)["logits"][:3])
    rt.commit(a, [0, 1, 2])
    rt.flush(a)
    assert not rt.parked(a)
    keep(a)
    rt.flush(a)
    keep(a)
    # two parked lanes in one joint pass
    for st, (t, p, path) in zip((a, b), (([7, 11, 23], [-1, 0, 1], [0, 1, 2]), ([5, 6, 47, 3], [-1, 0, 0, 2], [0, 2, 3]))):
        rt.verify(t, p, st)
        rt.commit(st, path)
    rbs = rt.verify_multi([([7, 11, 23, 44], [-1, 0, 1, 1], a), ([5, 6, 47], [-1, 0, 1], b)])
    keep(a, rbs[0]["logits"][:4])
    keep(b, rbs[1]["logits"][:3])
    # a prompt pass after a parked commit
    c = O._fed(rt)
    rt.verify([7, 11, 23], [-1, 0, 1], c)
    rt.commit(c, [0, 1])
    keep(c, rt.prompt(c, [40, 41, 12, 7, 3, 9, 30]))
    # a snapshot put back, its parked rows dropped
    d = O._fed(rt)
    snap = d.clone()
    rt.verify([7, 11, 23], [-1, 0, 1], d)
    rt.commit(d, [0, 1, 2])
    d.restore(snap)
    rt.drop_parked(d)
    keep(d, O._decoded(rt, d, [19, 4]))
    return out


# ------------------------------------------------------------------ 1
def test_the_kernel_lane_on_the_reference_is_the_host_lane():
    host, kern = _runtimes()
    want, got = _script(host), _script(kern)
    assert len(want) == len(got)
    for i, (w, g) in enumerate(zip(want, got)):
        O._same(g, w, f"item {i} of the script")
    f = O._fed(kern)
    with T.Recorder() as rec:
        kern.decode(11, f, trace=rec)
        f.length += 1
        kern.verify([7, 11, 23, 44], [-1, 0, 1, 0], f, trace=rec)
        kern.commit(f, [0, 3], trace=rec)
        kern.flush(f, trace=rec)
        kern.verify([7, 8], [-1, 0], f, trace=rec)
        kern.commit(f, [0, 1], trace=rec)
        kern.prompt(f, [3, 4, 5], trace=rec)
    assert rec.outside() == [], [(ev["name"], ev["kind"]) for ev in rec.outside()[:5]]
    for feed in ("decode", None):
        res = self_check(kern, O.PROMPT + [40, 41, 12], feed=feed, log=None)
        assert res["ok"] and sorted(w_ for c_, w_ in res["cases"] if c_ == "chain") == list(range(2, 9)), res
    return f"{len(want)} tensors equal to the host lane's; D49 clean; the self-check at every width"


# ------------------------------------------------------------------ 2
def _core_and_flush(op):
    core = [s for s in op.bind("block", "cpu")[0].subs if s.name.startswith("mix.gdn.core")][0]
    return core, op.flush_step()


def test_the_plan_names_the_kernels_only_when_handed_in():
    plain, handed = O._gdn(commit="parked", **FORM), O._gdn(commit="parked", kernels=KC.REFERENCE, **FORM)
    (c0, f0), (c1, f1) = _core_and_flush(plain), _core_and_flush(handed)
    assert c0.launches == ("gdn_pre", "gdn_rows", "gated_norm") and "kernels" not in c0.scalars
    assert f0.launches == ("gdn_walk",) and "kernels" not in f0.scalars
    assert c1.launches == ("k_gdn_kc.reference.gdn_pre", "k_gdn_kc.reference.gdn_rows", "gated_norm")
    assert c1.scalars["kernels"] == "k_gdn_kc.reference" and f1.launches == ("k_gdn_kc.reference.flush",)
    assert {k: v for k, v in c1.scalars.items() if k != "kernels"} == c0.scalars
    chunk = [s for s in handed.bind("chunk", "cpu")[0].subs if s.name.startswith("mix.gdn.core")][0]
    assert chunk.props.chunk_equals_row
    # the shared kernels still refuse the forms on a device; the kernels handed in take them there
    for regime in ("row", "block", "chunk"):
        try:
            plain._lane("cuda", regime)
        except ValueError:
            pass
        else:
            raise AssertionError(f"the shared kernels took the forms ({regime})")
        assert callable(handed._lane("cuda", regime))
    for bad in ({"decay": "head", "gate": "bounded", "lower": -5.0}, {"decay": "channel", "gate": "softplus"}):
        try:
            KC._form(bad["decay"], bad["gate"], bad.get("lower"), torch.bfloat16)
        except ValueError:
            continue
        raise AssertionError(f"the channel kernels took {bad}")
    return "no kernels: today's steps; kernels: named in the core, the flush and the digest's scalars"


# ------------------------------------------------------------------ 3
def _rel(a, b):
    return ((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-30)).item()


def _inputs(dev, H=4, M=6, seed=0):
    from tools import fn_seq_kernels as SK
    g = torch.Generator().manual_seed(seed)
    C, D = 3 * H * 128, 128

    def r(*shape, scale=0.5, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=g) * scale).to(dtype).to(dev)
    x, conv, wc = r(M, C + H * D), r(1, C, 3), r(C, 4)
    ab = r(M, H * D + H, dtype=torch.float32)
    a_log, dtb = r(H, dtype=torch.float32), r(H * D, dtype=torch.float32)
    S = r(1, H, D, D, scale=0.05, dtype=torch.float32)
    return types_ns(SK=SK, H=H, M=M, C=C, x=x, conv=conv, wc=wc, ab=ab, a_log=a_log, dtb=dtb, S=S)


def types_ns(**kw):
    import types
    return types.SimpleNamespace(**kw)


def _chain(I, K, rows, write=True, S=None, conv=None, pre=None):
    """`rows` of the inputs as one chain call of kernels K -> (y, g, beta, out, S, conv)."""
    SK = I.SK
    M = len(rows)
    parents = list(range(-1, M - 1))
    src = torch.tensor(SK.window_src(parents, (3, 2, 1), 3), dtype=torch.int32, device=I.x.device)
    ctl = torch.tensor(SK.tree_ctl(parents)[0], dtype=torch.int32, device=I.x.device)
    S = (I.S if S is None else S).clone()
    conv = (I.conv if conv is None else conv).clone()
    x, ab = I.x[rows], I.ab[rows]
    y, g, beta = K.gdn_pre(x, conv, I.wc, src, ab, I.a_log, I.dtb, lower=-5.0, beta_dtype=torch.bfloat16, **FORMKW)
    scratch = torch.zeros(max(1, M), I.H, 128, 128, device=I.x.device)
    out = K.gdn_rows(y, I.H * 128, g, beta, S, scratch, ctl, 1, write, pre=pre)
    return y, g, beta, out, S, conv


FORMKW = {"decay": "channel", "gate": "bounded"}


def _steps(I, K, rows, S=None, conv=None):
    S = (I.S if S is None else S).clone()
    conv = (I.conv if conv is None else conv).clone()
    ys, outs = [], []
    for r in rows:
        src = torch.tensor(I.SK.window_src([-1], (3, 2, 1), 3), dtype=torch.int32, device=I.x.device)
        y, g, beta = K.gdn_pre(I.x[r:r + 1], conv, I.wc, src, I.ab[r:r + 1], I.a_log, I.dtb, shift=True, lower=-5.0,
                               beta_dtype=torch.bfloat16, **FORMKW)
        ctl = torch.tensor([[-2, -1]], dtype=torch.int32, device=I.x.device)
        out = K.gdn_rows(y, I.H * 128, g, beta, S, torch.zeros(1, I.H, 128, 128, device=I.x.device), ctl, 1, True)
        ys.append(y)
        outs.append(out)
    return torch.cat(ys), torch.cat(outs), S, conv


def test_the_device_kernels():
    if not torch.cuda.is_available():
        raise unittest.SkipTest("no CUDA device (ENG-605 runs this on the box)")
    dev = torch.device("cuda")
    I = _inputs(dev)
    K, R = KC.KERNELS, KC.REFERENCE
    rows = list(range(I.M))
    # gdn_pre: conv rows and gates against the reference
    y, g, beta, out, S, conv = _chain(I, K, rows)
    yr, gr, br, outr, Sr, convr = _chain(I, R, rows)
    O._same(y, yr, "conv rows")
    assert _rel(g, gr) <= TOL_GATE and _rel(beta, br) <= TOL_GATE, (_rel(g, gr), _rel(beta, br))
    assert _rel(out, outr) <= TOL_OUT and _rel(S, Sr) <= TOL_STATE, (_rel(out, outr), _rel(S, Sr))
    # twins: the chain block's rows and state are the one-row calls'
    ys, outs, Ss, convs = _steps(I, K, rows)
    O._same(out, outs, "chain block rows against decode steps")
    O._same(S, Ss, "chain block state against decode steps")
    O._same(conv, I.conv, "a block moves no window")
    # a tree: each row is its path's chain row
    parents = [-1, 0, 1, 0, 3, 1]
    src = torch.tensor(I.SK.window_src(parents, (3, 2, 1), 3), dtype=torch.int32, device=dev)
    ctl_l, slots = I.SK.tree_ctl(parents)
    ctl = torch.tensor(ctl_l, dtype=torch.int32, device=dev)
    yt, gt, bt = K.gdn_pre(I.x, I.conv.clone(), I.wc, src, I.ab, I.a_log, I.dtb, lower=-5.0,
                           beta_dtype=torch.bfloat16, **FORMKW)
    St = I.S.clone()
    ot = K.gdn_rows(yt, I.H * 128, gt, bt, St, torch.zeros(max(1, slots), I.H, 128, 128, device=dev), ctl, 1, False)
    O._same(St, I.S, "a block writes no state")
    for m in range(len(parents)):
        path, p = [], m
        while p >= 0:
            path.insert(0, p)
            p = parents[p]
        O._same(ot[m], _chain(I, K, path)[3][-1], f"tree row {m}")
    # the fold: rows parked then a call = the rows walked (decode steps) then the call
    P = 3
    pr, pg, pb = y[:P].clone(), g[:P].clone(), beta[:P].clone()
    pre = (torch.zeros(33, I.C, dtype=torch.bfloat16, device=dev), torch.zeros(33, I.H, 128, device=dev),
           torch.zeros(33, I.H, device=dev), torch.tensor([P], dtype=torch.int32, device=dev))
    pre[0][:P], pre[1][:P], pre[2][:P] = pr, pg, pb
    walked = _steps(I, K, list(range(P)))
    nxt = _steps(I, K, [P], S=walked[2], conv=walked[3])
    Sf = I.S.clone()
    src1 = torch.tensor(I.SK.window_src([-1], (3, 2, 1), 3), dtype=torch.int32, device=dev)
    y1, g1, b1 = K.gdn_pre(I.x[P:P + 1], walked[3].clone(), I.wc, src1, I.ab[P:P + 1], I.a_log, I.dtb, shift=True,
                           lower=-5.0, beta_dtype=torch.bfloat16, **FORMKW)
    o1 = K.gdn_rows(y1, I.H * 128, g1, b1, Sf, torch.zeros(1, I.H, 128, 128, device=dev),
                    torch.tensor([[-2, -1]], dtype=torch.int32, device=dev), 1, True, pre=pre)
    O._same(o1, nxt[1], "the row after a fold")
    O._same(Sf, nxt[2], "the state after a fold and a row")
    assert int(pre[3][0]) == 0, "the count is zeroed in the pass"
    # the flush: the fold alone
    pre[3].fill_(P)
    Sz = I.S.clone()
    K.flush(Sz, pre, I.H * 128, 1)
    O._same(Sz, walked[2], "a flush")
    assert int(pre[3][0]) == 0
    return (f"pre: conv bits, gates {_rel(g, gr):.1e}; rows {_rel(out, outr):.1e}, state {_rel(S, Sr):.1e}; "
            "chain, tree, fold and flush twins to the bit")


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
