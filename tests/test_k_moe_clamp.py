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


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
