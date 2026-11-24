"""ENG-601 (WP9): tools/k_moe_clamp.py, the clamp pair between an EXL3 bank's two launches.

  1  the reference on a CPU bank (random trellis tiles, 4 bits): no limit is fn_prefill_kernels'
     `moe_grouped_reference` without a clamp, one limit for both is its clamp, to the bit; the gate limit alone and the
     up limit alone each move only their half
  2  the buffer clamp with E0's gate limits (tools/clamp_threshold.py): for every bf16 gate and up value, the down
     kernel's activation of the clamped buffer, bf16(bf16(silu(min(g, g*))) clamp(u, -L, L)), is the clamp after the
     activation, bf16(min(bf16(silu(g)), L) clamp(u, -L, L)), to the bit
  3  on a device that builds fn_kernels inline (CUDA only; ENG-605 runs it): no limit is `fn_kernels.moe_experts`'
     pair launches to the bit; a block of M rows is its M one-row calls, and a chunk past ROWS (the grouped launches)
     its pairs' rows, to the bit; against `pairs_reference` within the threshold below
  4  `chunk` on a host, the prefill module stood in for: fn_prefill_kernels.moe_grouped's launches argument for
     argument (no limit; one limit for both is its clamp), the pair clamping the gate|up buffer between the GEMMs;
     refused where fn_prefill_kernels does not build inline
  5  on a device that builds fn_prefill_kernels inline (round 4 P1, window B): `chunk` is moe_grouped's bits, and with
     E0's pairs the pair kernels' bits (`pairs` past ROWS and one-row calls), on a random bank

Run: python tests/test_k_moe_clamp.py
"""

from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from tools import k_moe_clamp as KM  # noqa: E402

#: E0 (tools/clamp_threshold.py): the bf16 gate limit whose rounded SiLU is the up limit
E0 = {4.0: 4.0625, 5.0: 5.03125, 7.0: 7.0}
#: device threshold against the reference, written before any device run: max |dev - ref| / max |ref|
TOL = 2e-2


def _bank(dev, H=128, I=128, E=4, kb=4, seed=0):
    from tools import fn_kernels as FK
    g = torch.Generator().manual_seed(seed)

    def proj(kin, n):
        t = torch.randint(-32768, 32767, (kin // 16, n // 16, 16 * kb), generator=g, dtype=torch.int16)
        return (t.contiguous().to(dev), (torch.randn(kin, generator=g) * 0.1).half().to(dev),
                (torch.randn(n, generator=g) * 0.1).half().to(dev))
    return FK.MoEBank([(proj(H, I), proj(H, I), proj(I, H)) for _ in range(E + 1)], dev)


def _same(a, b, what):
    assert a.dtype == b.dtype and a.shape == b.shape, (what, a.dtype, b.dtype, a.shape, b.shape)
    assert torch.equal(a, b), (what, (a.float() - b.float()).abs().max().item())


def _rows(dev, M, S, E, H=128, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(M, H, generator=g) * 2.0).bfloat16().to(dev)
    ids = torch.stack([torch.randperm(E + 1, generator=g)[:S] for _ in range(M)]).to(torch.int32).to(dev)
    return x, ids


# ------------------------------------------------------------------ 1
def test_the_reference_is_the_shared_one_with_its_limits():
    from tools import fn_prefill_kernels as PK
    bank = _bank("cpu")
    x, ids = _rows("cpu", 5, 3, 4)
    _same(KM.pairs_reference(x, ids, bank), PK.moe_grouped_reference(x, ids, bank), "no limit")
    for L in (0.05, 0.2):
        _same(KM.pairs_reference(x, ids, bank, L, L), PK.moe_grouped_reference(x, ids, bank, clamp=L), f"both {L}")
    free = KM.pairs_reference(x, ids, bank)
    gate = KM.pairs_reference(x, ids, bank, gate_max=0.05)
    up = KM.pairs_reference(x, ids, bank, up_lim=0.05)
    assert not torch.equal(gate, free) and not torch.equal(up, free) and not torch.equal(gate, up)
    return "no limit and one limit: the shared reference's bits; each half moves alone"


# ------------------------------------------------------------------ 2
def test_e0s_gate_limit_makes_the_buffer_clamp_the_clamp_after_the_activation():
    allv = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    vals = allv[torch.isfinite(allv.float())]
    for L, gs in E0.items():
        ygu = torch.stack([vals, vals.flip(0)], 1).unsqueeze(-1).contiguous()          # [P, 2, 1]: gate | up
        g0, u0 = ygu[:, 0, 0].float(), ygu[:, 1, 0].float()
        KM.clamp_gu(ygu, gs, L)
        g, u = ygu[:, 0, 0].float(), ygu[:, 1, 0].float()
        act = ((g / (1.0 + torch.exp(-g))).bfloat16().float() * u).bfloat16()
        silu = (g0 / (1.0 + torch.exp(-g0))).bfloat16().float()
        want = (silu.clamp(max=L) * u0.clamp(min=-L, max=L)).bfloat16()
        ok = (act == want) | (act.isnan() & want.isnan())
        assert bool(ok.all()), (L, int((~ok).sum()), vals[~ok][:4].tolist())
    return f"{vals.numel()} bf16 gate values x 3 limits: the buffer clamp is the clamp after the activation"


# ------------------------------------------------------------------ 3
def test_on_the_device():
    from tools import fn_kernels as FK
    from tools import gpu as _gpu
    if not torch.cuda.is_available():
        raise unittest.SkipTest("no CUDA device (ENG-605 runs this on the box)")
    dev = torch.device("cuda")
    if not _gpu.profile(dev).inline("fn_kernels"):
        raise unittest.SkipTest("this device does not build fn_kernels inline")
    bank = _bank(dev, H=256, I=256, E=8)
    x, ids = _rows(dev, 12, 4, 8, H=256)
    assert not FK.MOE_GROUP, "moe_experts' pair launches (MOE_GROUP off) are the comparison"
    _same(KM.pairs(x, ids, bank), FK.moe_experts(x, ids, bank), "no limit: moe_experts' launches")
    L, gs = 4.0, E0[4.0]
    blk = KM.pairs(x, ids, bank, gs, L)
    one = torch.cat([KM.pairs(x[i:i + 1], ids[i:i + 1], bank, gs, L) for i in range(x.shape[0])])
    _same(blk, one, "a block's pairs against one-row calls")
    xc, idc = _rows(dev, KM.ROWS + 7, 4, 8, H=256, seed=2)
    chunk = KM.pairs(xc, idc, bank, gs, L)
    rows = torch.cat([KM.pairs(xc[i:i + 1], idc[i:i + 1], bank, gs, L) for i in range(xc.shape[0])])
    _same(chunk, rows, "a chunk's grouped launches against one-row calls")
    ref = KM.pairs_reference(x, ids, bank, gs, L)
    err = ((blk - ref).abs().max() / ref.abs().max()).item()
    assert err <= TOL, err
    return f"moe_experts' bits without a limit; block, chunk and rows to the bit; {err:.1e} from the reference"


# ------------------------------------------------------------------ 4
class _Launches:
    """A stand-in for the prefill module (tools/fn_prefill_kernels._module()) on a host: each launch is recorded with
    its arguments as handed (tensors cloned at the call; the output buffer as its shape and dtype), and writes a fixed fill into its output; the fill a function
    of the call's place in the sequence, so two runs of the same launches see the same buffers."""

    OUT = {"pre_pair_rot": -1, "pre_group_gemm": 10, "pre_pair_silu_rot": -1}

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        if name not in self.OUT:
            raise AttributeError(name)

        def launch(*args):
            o = self.OUT[name] % len(args)
            # the output buffer as its shape and dtype (its bytes before the launch are torch.empty's)
            self.calls.append((name, tuple((tuple(a.shape), a.dtype) if i == o else
                                           a.clone() if isinstance(a, torch.Tensor) else a for i, a in enumerate(args))))
            out = args[o]
            g = torch.Generator().manual_seed(len(self.calls))
            out.copy_((torch.randn(out.shape, generator=g) * 8.0).to(out.dtype))
        return launch


def _record(fn, *a, **k):
    from tools import fn_prefill_kernels as PK
    from tools import gpu as _gpu
    import torch.utils.deterministic as _det
    fake, mod0, prof0 = _Launches(), PK._module, _gpu.profile
    det0, fill0 = torch.are_deterministic_algorithms_enabled(), _det.fill_uninitialized_memory
    PK._module = lambda: fake
    _gpu.profile = lambda dev: type("P", (), {"inline": lambda self, name: name == "fn_prefill_kernels"})()
    # torch.empty's bytes filled with a known value: the down launch's `dst` is written only at the pairs' padded
    # rows (prow), its other entries are torch.empty's and differ from run to run (window B, 2026-11-24)
    torch.use_deterministic_algorithms(True)
    _det.fill_uninitialized_memory = True
    try:
        return fn(*a, **k), fake.calls
    finally:
        PK._module, _gpu.profile = mod0, prof0
        torch.use_deterministic_algorithms(det0)
        _det.fill_uninitialized_memory = fill0


def _same_calls(a, b, what):
    assert [n for n, _ in a] == [n for n, _ in b], (what, [n for n, _ in a], [n for n, _ in b])
    for k, ((name, x), (_, y)) in enumerate(zip(a, b)):
        assert len(x) == len(y), (what, k, name)
        for j, (u, v) in enumerate(zip(x, y)):
            if isinstance(u, torch.Tensor):
                _same(u, v, f"{what}: launch {k} {name} argument {j}")
            else:
                assert u is v or u == v, (what, k, name, j, u, v)


def test_chunk_is_the_shared_prefill_launches_with_the_pair_between():
    """Host form: `chunk` hands the prefill module moe_grouped's launches, argument for argument, the gate|up buffer
    clamped by the pair between the two GEMMs (the buffer the activation launch is handed), and refuses where the
    module does not build inline."""
    from tools import fn_prefill_kernels as PK
    bank = _bank("cpu", E=6)
    x, ids = _rows("cpu", 40, 3, 6)
    yd0, free = _record(PK.moe_grouped, x, ids, bank, rows=64)
    yd1, mine = _record(KM.chunk, x, ids, bank)
    _same_calls(free, mine, "no limit")
    _same(yd0, yd1, "no limit: the output")
    assert [n for n, _ in mine] == ["pre_pair_rot", "pre_group_gemm", "pre_pair_silu_rot", "pre_group_gemm"]
    for L in (4.0, 0.5):
        _, one = _record(PK.moe_grouped, x, ids, bank, rows=64, clamp=L)
        _, both = _record(KM.chunk, x, ids, bank, L, L)
        _same_calls(one, both, f"one limit {L} for both: moe_grouped's clamp")
    I = bank.I
    filled = free[2][1][0]                                  # the gate|up buffer as the unclamped run hands it on
    for L, gs in E0.items():
        _, pair = _record(KM.chunk, x, ids, bank, gs, L)
        want = filled.clone()
        want[:, :I].clamp_(max=gs)
        want[:, I:].clamp_(min=-L, max=L)
        _same(pair[2][1][0], want, f"L={L}: the buffer the activation launch is handed")
        assert int((filled[:, :I] > gs).sum()) and int((filled[:, I:] < -L).sum()) and int((filled[:, I:] > L).sum()), \
            f"L={L}: the fill has no value past a limit: the case is not tested"
        for k in (0, 1, 3):
            _same_calls([free[k]], [pair[k]], f"L={L}: launch {k} is the unclamped run's")
    try:
        KM.chunk(x, ids, bank, 4.0625, 4.0)
    except ValueError as e:
        assert "inline" in str(e), str(e)
    else:
        raise AssertionError("chunk ran where fn_prefill_kernels does not build inline")
    return f"moe_grouped's 4 launches argument for argument; one limit its clamp; {len(E0)} pairs between; refusal"


# ------------------------------------------------------------------ 5
def test_chunk_on_the_device():
    """On a device that builds fn_prefill_kernels inline (ENG-605 window B): `chunk` without a limit and with one for
    both is moe_grouped to the bit; with E0's pair it is the pair kernels' bits (`pairs`, a chunk past ROWS and its
    one-row calls) -- the EQ claim of round 4's P1, on a random bank; the real banks are window B's experts-equal."""
    from tools import fn_prefill_kernels as PK
    from tools import gpu as _gpu
    if not torch.cuda.is_available():
        raise unittest.SkipTest("no CUDA device (ENG-605 runs this on the box)")
    dev = torch.device("cuda")
    if not (_gpu.profile(dev).inline("fn_prefill_kernels") and _gpu.profile(dev).inline("fn_kernels")):
        raise unittest.SkipTest("this device does not build fn_prefill_kernels and fn_kernels inline")
    bank = _bank(dev, H=256, I=256, E=8)
    x, ids = _rows(dev, KM.ROWS + 300, 4, 8, H=256, seed=3)
    _same(KM.chunk(x, ids, bank), PK.moe_grouped(x, ids, bank, rows=64), "no limit: moe_grouped")
    _same(KM.chunk(x, ids, bank, 4.0, 4.0), PK.moe_grouped(x, ids, bank, rows=64, clamp=4.0), "one limit: its clamp")
    for L, gs in E0.items():
        got = KM.chunk(x, ids, bank, gs, L)
        _same(got, KM.pairs(x, ids, bank, gs, L), f"L={L}: the pair kernels' grouped launches")
        _same(got[:4 * 17], torch.cat([KM.pairs(x[i:i + 1], ids[i:i + 1], bank, gs, L) for i in range(17)]),
              f"L={L}: one-row calls")
    return "moe_grouped's bits; the pair kernels' bits at 3 limits"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
