"""ENG-605 round 4 D6: LingSante's shared expert in the routed bank as expert E (describe.py SHARED "bank",
tools/k_moe_clamp.Shared). The default stays "dense"; window C's B1 flip moves it (ling3-serve/round4/D6).

  1  the knob: "dense" the default and its plans unchanged; "bank": no shared op, the router's ids with id E in one
     more slot at weight 1, the experts' group with each layer's shared clamp pair; the plans differ; an unknown kind
     refused                                                              test_the_knob_and_the_description
  2  the shared slot: the router's first k slots are the dense form's choice and weights, then E and 1; a call past
     SLOT_ROWS makes its own columns                                      test_the_shared_slot
  3  in bf16 the bank form is a model of its own: the self-check passes, the prompt pass's rows are the decode steps',
     a verified chain then decoded is plain decode, a block's MoE rows are its one-row calls'
                                                                          test_the_bank_form_twins
  4  why it is B1 (the host's evidence): the join alone, bf16(acc + y) against bf16(bf16(acc) + bf16(y)) on the
     combine op, differs; the bank form's bf16 logits differ from the dense form's within bf16 rounding; in fp32 (no
     rounding) the two forms agree to fp32 product order                  test_the_bank_form_moves_bits_once
  5  the device's binding (host form, the device flag stood in): an EXL3 bank becomes one MoEBank of E + 1 with the
     shared blocks last; a layer without a limit takes k_moe_clamp.pairs and a chunk on moe_grouped, a layer with one
     k_moe_clamp.Shared with its own pair; plain shared blocks on an EXL3 bank and a shape apart are refused
                                                                          test_the_device_binding
  6  k_moe_clamp's shared clamp on a host: `clamp_slots` and `clamp_grouped` clamp each slot or row by its own pair
     (None halves untouched); `Shared.chunk` hands the prefill module moe_grouped's launches with that buffer between
     the GEMMs; `Shared.pairs` past ROWS is `Shared.chunk`; `pairs_reference(shared=)` is the per-slot reference
                                                                          test_the_shared_clamp_on_a_host
  7  on a device that builds fn_kernels and fn_prefill_kernels inline (window C): the routed slots of a bank with the
     shared expert (at another K) are the routed-only bank's bits; a block is its one-row calls; a chunk (grouped
     launches) is the pair kernels' bits, with and without limits; within TOL of the reference
                                                                          test_on_the_device

CPU, no Triton (7 skips without CUDA). Run: python tests/test_lingsante_shared.py
"""

from __future__ import annotations

import os
import sys
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from engine.methods.passes import plan as P  # noqa: E402
from engine.methods.passes.runtime import Runtime  # noqa: E402
from engine.methods.passes.selfcheck import self_check  # noqa: E402
from engine.models.lingsante import describe as D  # noqa: E402
from engine.models.lingsante.config import config_from_dict  # noqa: E402
from test_lingsante_describe import MAX_LEN, PROMPT, TINY, _decode, release_tensors  # noqa: E402
from tools import k_moe_clamp as KM  # noqa: E402

#: device threshold against the reference, written before any device run: max |dev - ref| / max |ref|
#: (tests/test_k_moe_clamp.py's)
TOL = 2e-2
#: the host's bf16 forms, bank against dense, a logits row's rel l2: within bf16 rounding (WP12's P3 worst)
BF16_REL = 5e-2
#: the host's fp32 forms, bank against dense: only the order of a product's fp32 sums differs
FP32_REL = 1e-5


def _models(dtype=torch.bfloat16, gain=3.0):
    cfg = config_from_dict(TINY)
    loaded = D.host_loaded(cfg, release_tensors(cfg, 0, gain), dtype=None if dtype == torch.bfloat16 else dtype)
    dense = D.describe(cfg, loaded, "cpu", MAX_LEN, dtype=dtype, list_keys=64, shared="dense")
    bank = D.describe(cfg, loaded, "cpu", MAX_LEN, dtype=dtype, list_keys=64, shared="bank")
    return cfg, loaded, dense, bank


def _moe(model):
    return [s.op for s in model.sites if type(s.op).__name__ == "MoE"]


def _count(d: dict, prefix: str) -> int:
    return sum((s["name"].startswith(prefix)) + _count(s, prefix) for s in d.get("steps", d.get("subs", ())))


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


# ------------------------------------------------------------------ 1
def test_the_knob_and_the_description():
    assert D.SHARED == "dense"                    # B1 (window C) moves it to "bank": the one line the flip changes
    assert D.SHARED_KINDS == ("dense", "bank")
    cfg, loaded, dense, bank = _models()
    default = D.describe(cfg, loaded, "cpu", MAX_LEN, list_keys=64)
    rd, ra, rb = (Runtime(m, "cpu", MAX_LEN) for m in (dense, default, bank))
    for regime in ("row", "block", "chunk"):
        assert ra.plan_digest(regime) == {"dense": rd, "bank": rb}[D.SHARED].plan_digest(regime), \
            f"{regime}: the default is SHARED's form"
        assert rd.plan_digest(regime) != rb.plan_digest(regime), f"{regime}: 'bank' is its own plan"
    assert all(type(m.shared).__name__ == "DenseMLP" for m in _moe(dense))
    lim = {li: cfg.shared_limits[li] for li in range(cfg.num_hidden_layers) if not cfg.is_dense(li)}
    for m, (li, Ls) in zip(_moe(bank), lim.items()):
        assert m.shared is None and m.join == "add", li
        ex = m.experts
        assert isinstance(ex.rows, D.SharedPairs) and ex.chunk is ex.rows, (li, ex.rows)
        assert ex.rows.limits == ((D.GATE_LIMITS[Ls], Ls) if Ls else (None, None)), (li, ex.rows.limits)
        Lr = cfg.expert_limits[li]
        assert ex.clamp == ((D.GATE_LIMITS[Lr], Lr) if Lr else None), (li, ex.clamp)
        assert m.route.select.__qualname__ == "route_topk.reference+shared", m.route.select.__qualname__
    n = {name: _count(P.compile(mdl, "row").describe(), "mlp.dense/") for name, mdl in (("dense", dense), ("bank", bank))}
    assert n == {"dense": 1 + len(lim), "bank": 1}, n                     # layer 0's dense MLP stays
    try:
        D.describe(cfg, loaded, "cpu", MAX_LEN, shared="fused")
    except ValueError as e:
        assert "fused" in str(e)
    else:
        raise AssertionError("an unknown shared kind was taken")
    return f"{len(lim)} MoE layers on the bank (shared limits {list(lim.values())}); the default {D.SHARED!r}'s plans"


# ------------------------------------------------------------------ 2
def test_the_shared_slot():
    cfg, loaded, dense, bank = _models()
    x = torch.randn(7, cfg.hidden_size).to(torch.bfloat16)
    for md, mb in zip(_moe(dense), _moe(bank)):
        sd, sb = md.route.bind("block", None)[0], mb.route.bind("block", None)[0]
        ids0, w0 = sd(None, x)
        ids, w = sb(None, x)
        k = cfg.num_experts_per_tok
        assert ids.shape == (7, k + 1) and w.shape == (7, k + 1) and ids.dtype == torch.int32 and w.dtype == torch.float32
        assert torch.equal(ids[:, :k], ids0) and torch.equal(w[:, :k], w0), "the routed slots are the dense form's"
        assert bool((ids[:, k] == cfg.num_experts).all()) and bool((w[:, k] == 1.0).all())
    calls = []

    def sel(x):
        calls.append(x.shape[0])
        return torch.zeros(x.shape[0], 2, dtype=torch.int32), torch.full((x.shape[0], 2), 0.5)
    cols = (torch.full((4, 1), 9, dtype=torch.int32), torch.ones(4, 1))
    run = D.shared_slot(sel, 9, cols)
    for M in (1, 4, 5, 33):
        ids, w = run(torch.empty(M, 3))
        assert ids.shape == (M, 3) and bool((ids[:, 2] == 9).all()) and bool((w[:, 2] == 1).all()), M
        assert bool((ids[:, :2] == 0).all()) and bool((w[:, :2] == 0.5).all()), M
    assert calls == [1, 4, 5, 33] and run.__qualname__.endswith("+shared")
    p = D.Parts(cfg, loaded, "cpu", MAX_LEN, shared="bank")
    assert p.slot[0].shape == (D.SLOT_ROWS, 1) and int(p.slot[0][0, 0]) == cfg.num_experts
    assert not hasattr(D.Parts(cfg, loaded, "cpu", MAX_LEN, shared="dense"), "slot"), "'dense' makes no columns"
    return f"k + 1 slots; the columns a view up to SLOT_ROWS {D.SLOT_ROWS}, made past it"


# ------------------------------------------------------------------ 3
def test_the_bank_form_twins():
    cfg, loaded, _, bank = _models()
    rt = Runtime(bank, "cpu", MAX_LEN)
    r = self_check(rt, PROMPT, log=lambda *a: None)
    assert r["ok"], r
    st, rows = _decode(rt, PROMPT)
    pst = rt.new_state(MAX_LEN)
    assert torch.equal(rt.prompt(pst, PROMPT, head="all").float(), rows), "the prompt pass's rows are the decode steps'"
    toks = [11, 23, 5, 48, 30, 2]
    _, want = _decode(rt, PROMPT + toks + [19, 44])
    vst = rt.new_state(MAX_LEN)
    rt.prompt(vst, PROMPT)
    out = rt.verify(toks, list(range(-1, len(toks) - 1)), vst)["logits"][:len(toks)]
    assert torch.equal(out, want[len(PROMPT):len(PROMPT) + len(toks)]), "a chain block's rows are the decode steps'"
    rt.commit(vst, [0, 1, 2, 3])
    got = []
    for t in toks[4:] + [19, 44]:
        got.append(rt.decode(t, vst)["logits"][0].clone())
        vst.length += 1
    assert torch.equal(torch.stack(got), want[len(PROMPT) + 4:]), "commit then decode is plain decode"
    _, _, _, b6 = _models(gain=6.0)
    x = torch.randn(9, cfg.hidden_size).to(torch.bfloat16) * 4
    for moe in _moe(b6):
        step = moe.bind("block", None)[0]
        _one = torch.cat([step(None, x[i:i + 1]) for i in range(x.shape[0])])
        assert torch.equal(step(None, x), _one), "a block's rows are its one-row calls'"
    return f"self-check ok ({len(r['cases'])} cases); prompt = decode; chain, commit = decode; MoE block = rows"


# ------------------------------------------------------------------ 4
def test_the_bank_form_moves_bits_once():
    from engine.methods.ops.mlp_combine import Combine
    g = torch.Generator().manual_seed(5)
    M, S, H, E = 64, 8, 256, 32
    yd = torch.randn(M * (S + 1), H, generator=g) * 3
    ids = torch.stack([torch.randperm(E, generator=g)[:S] for _ in range(M)]).to(torch.int32)
    ids1 = torch.cat([ids, torch.full((M, 1), E, dtype=torch.int32)], 1)
    w = torch.rand(M, S, generator=g)
    w1 = torch.cat([w, torch.ones(M, 1)], 1)
    comb = Combine().bind("row")[0]
    one = comb(None, yd, ids1, w1)                                        # the bank's join: one rounding
    v = yd.view(M, S + 1, H)
    two = comb(None, v[:, :S].reshape(M * S, H).contiguous(), ids, w) + v[:, S].to(torch.bfloat16)  # the dense join
    diff = int((one.view(torch.int16) != two.view(torch.int16)).sum())
    assert one.dtype == two.dtype == torch.bfloat16 and diff > 0, diff
    assert _rel(one, two) < 1e-2
    cfg, _, dense, bank = _models()
    _, a = _decode(Runtime(dense, "cpu", MAX_LEN), PROMPT)
    _, b = _decode(Runtime(bank, "cpu", MAX_LEN), PROMPT)
    lb = int((a.view(torch.int32) != b.view(torch.int32)).sum())
    worst = max(_rel(b[i], a[i]) for i in range(len(PROMPT)))
    assert lb > 0 and worst < BF16_REL, (lb, worst)
    _, _, d32, b32 = _models(torch.float32)
    _, a32 = _decode(Runtime(d32, "cpu", MAX_LEN), PROMPT)
    _, b32_ = _decode(Runtime(b32, "cpu", MAX_LEN), PROMPT)
    w32 = max(_rel(b32_[i], a32[i]) for i in range(len(PROMPT)))
    assert w32 < FP32_REL, w32
    return (f"join alone: {diff} of {one.numel()} bf16 values differ; bf16 logits: {lb} of {a.numel()} differ, worst "
            f"rel {worst:.1e}; fp32: worst rel {w32:.1e}")


# ------------------------------------------------------------------ 5
def _exl3(kin, n, kb, seed):
    from tools import exl3_linear as X
    g = torch.Generator().manual_seed(seed)
    t = torch.randint(-32768, 32767, (kin // 16, n // 16, 16 * kb), generator=g, dtype=torch.int16)
    return X.EXL3Block(t.contiguous(), (torch.randn(kin, generator=g) * 0.1).half(), (torch.randn(n, generator=g) * 0.1).half())


#: TINY at 128-wide expert shapes (the bank's 128-column blocks)
WIDE = {**TINY, "hidden_size": 128, "moe_intermediate_size": 128, "moe_shared_expert_intermediate_size": 128,
        "intermediate_size": 256, "num_attention_heads": 2, "head_dim": 64, "kv_lora_rank": 128, "qk_nope_head_dim": 32,
        "qk_rope_head_dim": 32, "v_head_dim": 32, "rotary_dim": 32}


def test_the_device_binding():
    from tools import fn_kernels as FK
    cfg = config_from_dict(WIDE)
    loaded = D.host_loaded(cfg, release_tensors(cfg, 0, 1.0))
    hp = D.Parts(cfg, loaded, "cpu", MAX_LEN, shared="bank")
    H, I, E = cfg.hidden_size, cfg.moe_intermediate_size, cfg.num_experts
    lim = [li for li in range(cfg.num_hidden_layers) if not cfg.is_dense(li)]
    routed = {li: [(_exl3(H, I, 4, 10 * li + e), _exl3(H, I, 4, 10 * li + e + 500), _exl3(I, H, 4, 10 * li + e + 900))
                   for e in range(E)] for li in lim}
    W = dict(loaded.W)
    shared = {}
    for li in lim:
        s = f"layers.{li}.mlp.shared_experts."
        shared[li] = (_exl3(H, I, 6, 7000 + li), _exl3(H, I, 6, 7100 + li), _exl3(I, H, 6, 7200 + li))
        for w, b in zip(("gate_proj", "up_proj", "down_proj"), shared[li]):
            W[s + w + ".weight"] = b

    def device_parts(experts, w):
        p = object.__new__(D.Parts)
        p.__dict__.update(hp.__dict__)
        p.cuda, p.experts, p.W = True, experts, w
        return p
    holders = {li: types.SimpleNamespace(blocks=routed[li], bank=None) for li in lim}
    banks = {li: FK.MoEBank([tuple((b.t, b.suh[0], b.svh) for b in e) for e in routed[li]], "cpu") for li in lim}
    for form in (holders, banks):
        p = device_parts(form, W)
        for li in lim:
            m = p.moe(li)
            ex, bk = m.experts, m.experts.bank
            assert m.shared is None and isinstance(bk, FK.MoEBank) and bk.n == E + 1, li
            assert bk.ks == [4, 6], bk.ks
            got = bk.tr.view(-1, 3)[E].tolist()
            assert got == [b.t.data_ptr() for b in shared[li]], (li, got)
            assert bk.tr.view(-1, 3)[0].tolist() == [b.t.data_ptr() for b in routed[li][0]]
            Lr, Ls = cfg.expert_limits[li], cfg.shared_limits[li]
            if not Lr and not Ls:
                assert ex.rows is KM.pairs and ex.chunk is None and ex.clamp is None, li
                kind = "fn_prefill_kernels.moe_grouped"
            else:
                sh = ex.rows.__self__
                assert isinstance(sh, KM.Shared) and ex.chunk.__self__ is sh, li
                assert sh.shared == ((D.GATE_LIMITS[Ls], Ls) if Ls else (None, None)), (li, sh.shared)
                assert ex.clamp == ((D.GATE_LIMITS[Lr], Lr) if Lr else None), (li, ex.clamp)
                kind = "chunk" if Lr else "rows"
            assert ex.bind("chunk")[0].describe()["launches"] == [kind], (li, ex.bind("chunk")[0].describe())
            assert m.route.select.__qualname__.endswith("+shared")
    # every TINY MoE layer has a shared limit: a layer with neither limit from the same model with layer 1's dropped
    pf = device_parts(banks, W)
    pf.cfg = config_from_dict({**WIDE, "share_expert_swiglu_limit_list": [0, 0, 5, 7]})
    ex = pf.moe(1).experts
    assert ex.rows is KM.pairs and ex.chunk is None and ex.clamp is None
    assert ex.bind("chunk")[0].describe()["launches"] == ["fn_prefill_kernels.moe_grouped"]
    for bad, needle in ((loaded.W, "EXL3 blocks"), ({**W, "layers.1.mlp.shared_experts.down_proj.weight":
                                                       _exl3(H, 256, 6, 1)}, "shape")):
        try:
            device_parts(banks, bad).moe(1)
        except ValueError as e:
            assert needle in str(e), (needle, str(e))
        else:
            raise AssertionError(f"{needle}: not refused")
    return f"{len(lim)} layers: one MoEBank of {E} + 1 (K 4 and 6), the shared pointers last; groups by limit"


# ------------------------------------------------------------------ 6
def _record(fn, *a, **k):
    """test_k_moe_clamp's recorder with torch.empty's bytes filled with a known value (the scatter `dst` leaves rows
    no pair covers as they were), both settings restored after."""
    import test_k_moe_clamp as T
    det, fill = torch.are_deterministic_algorithms_enabled(), torch.utils.deterministic.fill_uninitialized_memory
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = True
    try:
        return T._record(fn, *a, **k)
    finally:
        torch.use_deterministic_algorithms(det)
        torch.utils.deterministic.fill_uninitialized_memory = fill


def test_the_shared_clamp_on_a_host():
    from test_k_moe_clamp import E0, _bank, _rows, _same, _same_calls
    allv = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    vals = allv[torch.isfinite(allv.float())]
    M, k, I = 5, 4, 16
    pick = torch.randperm(vals.numel(), generator=torch.Generator().manual_seed(3))[:M * k * 2 * I]
    base = vals[pick].reshape(M * k, 2, I).clone()
    for routed, shared in (((4.0625, 4.0), (5.03125, 5.0)), ((None, None), (7.0, 7.0)), ((4.0625, 4.0), (None, None)),
                           ((None, 4.0), (5.03125, None))):
        got = KM.clamp_slots(base.clone(), k, routed, shared)
        want = base.clone().view(M, k, 2, I)
        for sl, (gm, ul) in ((slice(0, k - 1), routed), (slice(k - 1, k), shared)):
            part = want[:, sl].reshape(-1, 2, I).clone()
            KM.clamp_gu(part, gm, ul)
            want[:, sl] = part.view(M, -1, 2, I)
        _same(got, want.view(M * k, 2, I), f"clamp_slots {routed} {shared}")
        R = M * k
        flat = base.view(R, 2 * I).clone()
        first = torch.tensor(13, dtype=torch.int32)
        gg = KM.clamp_grouped(flat.clone(), I, first, routed, shared)
        w2 = flat.clone().view(R, 2, I)
        a, b = w2[:13].clone(), w2[13:].clone()
        KM.clamp_gu(a, *routed)
        KM.clamp_gu(b, *shared)
        _same(gg, torch.cat([a, b]).view(R, 2 * I), f"clamp_grouped {routed} {shared}")
    E = 6
    bank = _bank("cpu", E=E)                                   # E + 1 experts: the last is the shared one
    x, ids0 = _rows("cpu", 40, 3, E - 1)
    ids = torch.cat([ids0, torch.full((40, 1), E, dtype=torch.int32)], 1)
    yd0, free = _record(KM.chunk, x, ids, bank)
    sh = KM.Shared(E0[5.0], 5.0)
    yd1, mine = _record(sh.chunk, x, ids, bank, 4.0625, 4.0)
    assert [n for n, _ in mine] == [n for n, _ in free]
    for kk in (0, 1, 3):
        _same_calls([free[kk]], [mine[kk]], f"launch {kk} is the unclamped run's")
    from tools import fn_prefill_kernels as PK
    g = PK.group_plan(ids.reshape(-1), bank.n, 64)
    first = int(g["pstart"][E])
    filled = free[2][1][0]
    want = filled.clone().view(-1, 2, bank.I)
    KM.clamp_gu(want[:first], 4.0625, 4.0)
    KM.clamp_gu(want[first:], *sh.shared)
    _same(mine[2][1][0], want.view(filled.shape), "the buffer the activation launch is handed")
    assert int((filled[:first, :bank.I] > 4.0625).sum()) and int((filled[first:, :bank.I] > sh.shared[0]).sum())
    _, viapairs = _record(sh.pairs, x, ids, bank, 4.0625, 4.0)
    _same_calls(mine, viapairs, "Shared.pairs past ROWS is Shared.chunk")
    try:
        sh.pairs(x[:3], ids[:3], bank)
    except ValueError as e:
        assert "inline" in str(e)
    else:
        raise AssertionError("the pair launches ran on a host")
    xs, ids_s = x[:4], ids[:4]
    ref = KM.pairs_reference(xs, ids_s, bank, 4.0625, 4.0, shared=sh.shared)
    S = ids_s.shape[1]
    for p in range(xs.shape[0] * S):
        lims = sh.shared if p % S == S - 1 else (4.0625, 4.0)
        one = KM.pairs_reference(xs[p // S:p // S + 1], ids_s[p // S:p // S + 1, p % S:p % S + 1], bank, *lims)
        _same(ref[p:p + 1], one, f"pair {p}")
    _same(KM.pairs_reference(xs, ids_s, bank, 4.0625, 4.0), KM.pairs_reference(xs, ids_s, bank, 4.0625, 4.0,
                                                                                shared=(4.0625, 4.0)), "same pair")
    return "clamp_slots, clamp_grouped by slot and row; Shared.chunk = moe_grouped's launches with its buffer"


# ------------------------------------------------------------------ 7
def test_on_the_device():
    from tools import fn_kernels as FK
    from tools import fn_prefill_kernels as PK
    from tools import gpu as _gpu
    from test_k_moe_clamp import E0, _same
    if not torch.cuda.is_available():
        raise unittest.SkipTest("no CUDA device (ENG-605 runs this on the box, window C)")
    dev = torch.device("cuda")
    if not (_gpu.profile(dev).inline("fn_kernels") and _gpu.profile(dev).inline("fn_prefill_kernels")):
        raise unittest.SkipTest("this device does not build fn_kernels and fn_prefill_kernels inline")
    H = I = 256
    E, k = 8, 4

    def trip(kb, seed):
        g = torch.Generator().manual_seed(seed)

        def proj(kin, n):
            t = torch.randint(-32768, 32767, (kin // 16, n // 16, 16 * kb), generator=g, dtype=torch.int16)
            return (t.contiguous().to(dev), (torch.randn(kin, generator=g) * 0.1).half().to(dev),
                    (torch.randn(n, generator=g) * 0.1).half().to(dev))
        return (proj(H, I), proj(H, I), proj(I, H))
    experts = [trip(4, e) for e in range(E)]
    routed = FK.MoEBank(experts, dev)
    full = FK.MoEBank(experts + [trip(6, 99)], dev)              # the shared expert at the pack's K, last
    g = torch.Generator().manual_seed(4)

    def rows(M):
        x = (torch.randn(M, H, generator=g) * 2.0).bfloat16().to(dev)
        r = torch.stack([torch.randperm(E, generator=g)[:k - 1] for _ in range(M)]).to(torch.int32).to(dev)
        return x, r, torch.cat([r, torch.full((M, 1), E, dtype=torch.int32, device=dev)], 1)
    out = []
    for routed_pair, shared in ((None, (None, None)), ((E0[4.0], 4.0), (E0[5.0], 5.0)), (None, (E0[7.0], 7.0)),
                                ((E0[4.0], 4.0), (None, None))):
        sh = KM.Shared(*shared)
        rp = routed_pair or (None, None)
        x, r, ids = rows(12)
        blk = sh.pairs(x, ids, full, *rp)
        solo = KM.pairs(x, r, routed, *rp)
        _same(blk.view(12, k, H)[:, :k - 1].reshape(-1, H), solo, f"{routed_pair} {shared}: routed slots unmoved")
        _same(blk, torch.cat([sh.pairs(x[i:i + 1], ids[i:i + 1], full, *rp) for i in range(12)]), "block = rows")
        ref = sh.reference(x, ids, full, *rp)
        err = ((blk - ref).abs().max() / ref.abs().max()).item()
        assert err <= TOL, err
        xc, rc, idc = rows(KM.ROWS + 300)
        ch = sh.chunk(xc, idc, full, *rp)
        _same(ch[:17 * k], torch.cat([sh.pairs(xc[i:i + 1], idc[i:i + 1], full, *rp) for i in range(17)]),
              f"{routed_pair} {shared}: a chunk's grouped launches = one-row calls")
        _same(ch, KM.pairs(xc, idc, full, *rp, shared=shared), "= the pair kernels' grouped launches")
        if routed_pair is None and shared == (None, None):
            _same(ch, PK.moe_grouped(xc, idc, full, rows=64), "no limit: moe_grouped with the shared expert")
        out.append(f"{err:.1e}")
    return f"routed slots unmoved, block = rows, chunk = pairs at 4 pair settings; ref {', '.join(out)}"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
