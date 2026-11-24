"""The clamp pair between an EXL3 expert bank's two launches (ENG-601).

    pairs(n [M, H] bf16, ids int32 [M, S], bank: fn_kernels.MoEBank, gate_max=None, up_lim=None) -> yd [M S, H] fp32

Every (row, slot) pair through its expert, unweighted, in the pairs' order (`mlp.experts`' contract, the
`rows(n, ids, bank, gate_max, up_lim)` its clamp pair is handed to): the gate|up launch, then the bf16 gate|up buffer
clamped in place, the gate to at most `gate_max` and the up to [-up_lim, up_lim], then the down launch, whose
activation is bf16(bf16(silu(gate)) up). A gate limit whose rounded SiLU is the up limit (tools/clamp_threshold.py)
makes it min(silu(gate), up_lim) clamp(up, -up_lim, up_lim) under those roundings. No limit: nothing clamped.

  up to ROWS rows (decode, a verify block)  fn_kernels' fn_moe_gu and fn_moe_down, a block's pairs in
                                            `expert_order` (one row: the empty order), a CTA a pair
  more rows (a prompt chunk)                the grouped launches (fn_moe_groups, fn_moe_gu_group, fn_moe_down_group):
                                            an expert's tiles decoded once for up to MOE_GR of its pairs, in slices
                                            of SUB rows; a pair's bits are its own either way

    chunk(n, ids, bank, gate_max=None, up_lim=None) -> yd [M S, H] fp32

A prompt chunk in one call on the shared prefill module's launches (fn_prefill_kernels.moe_grouped's body), the same
clamp pair between its gate|up and down GEMMs: `mlp.experts`' `chunk(n, ids, bank, gate_max, up_lim)` for a bank with
a clamp pair (ENG-605 round 4, P1). Without a limit it is moe_grouped's launches; with one limit for both, its clamp.

Never `moe_experts`' staged path: with FN_MOE_AS 2 it writes no gate|up buffer to clamp. The bank kernels run only
where fn_kernels builds inline; `pairs` refuses elsewhere, as `chunk` does where fn_prefill_kernels does not.

`pairs_reference`: the same contract in torch over the bank's dequantised matrices (fn_prefill_kernels'
`moe_grouped_reference` with the two limits), any device.
"""

from __future__ import annotations

import torch

#: a verify block's most rows: up to it, the pair launches; past it, the grouped ones
ROWS = 33
#: the rows of a prompt chunk's slice through the grouped launches
SUB = 256


def clamp_gu(ygu: torch.Tensor, gate_max=None, up_lim=None) -> torch.Tensor:
    """The gate|up buffer [P, 2, I] clamped in place: gate to at most gate_max, up to [-up_lim, up_lim]."""
    if gate_max is not None:
        ygu[:, 0].clamp_(max=gate_max)
    if up_lim is not None:
        ygu[:, 1].clamp_(min=-up_lim, max=up_lim)
    return ygu


def _pairs(mod, FK, z, ids, bank, gate_max, up_lim, grouped: bool):
    M, k = ids.shape
    flat = ids.reshape(-1).to(torch.int32).contiguous()
    order = FK.expert_order(ids.to(torch.int32)) if M > 1 else torch.empty(0, dtype=torch.int32, device=z.device)
    ygu = torch.empty(M * k, 2, bank.I, dtype=torch.bfloat16, device=z.device)
    yd = torch.empty(M * k, bank.H, dtype=torch.float32, device=z.device)
    if grouped:
        gt = torch.empty(M * k, 2 + FK.MOE_GR, dtype=torch.int32, device=z.device)
        ng = torch.empty(1, dtype=torch.int32, device=z.device)
        mod.fn_moe_groups(flat, order, gt, ng)
        xs = torch.empty(0, dtype=torch.float16, device=z.device)
        mod.fn_moe_gu_group(z, gt, ng, k, bank.tr, bank.kb, bank.su, bank.sv, ygu, bank.ks[-1], xs)
        clamp_gu(ygu, gate_max, up_lim)
        mod.fn_moe_down_group(ygu, gt, ng, bank.tr, bank.kb, bank.su, bank.sv, yd, bank.ks[-1])
        return yd
    mod.fn_moe_gu(z, flat, order, bank.tr, bank.kb, bank.su, bank.sv, ygu, bank.ks[-1])
    clamp_gu(ygu, gate_max, up_lim)
    mod.fn_moe_down(ygu, flat, order, bank.tr, bank.kb, bank.su, bank.sv, yd, bank.ks[-1])
    return yd


def pairs(n: torch.Tensor, ids: torch.Tensor, bank, gate_max=None, up_lim=None) -> torch.Tensor:
    """Every pair's down output yd [M S, H] fp32, unweighted, the gate|up buffer clamped between the launches."""
    from tools import fn_kernels as FK
    from tools import gpu as _gpu
    if not (n.is_cuda and _gpu.profile(n.device).inline("fn_kernels")):
        raise ValueError("the clamp pair runs on the bank's inline kernels (a device that builds fn_kernels inline); "
                         "the host takes pairs_reference")
    mod, z, M = FK._module(), n.contiguous(), ids.shape[0]
    if M <= ROWS:
        return _pairs(mod, FK, z, ids, bank, gate_max, up_lim, grouped=False)
    return torch.cat([_pairs(mod, FK, z[i:i + SUB], ids[i:i + SUB], bank, gate_max, up_lim, grouped=True)
                      for i in range(0, M, SUB)])


#: the rows an item of the prefill module's group GEMM takes in `chunk`: `mlp.experts`' group_rows default, the
#: rows its bank branch hands fn_prefill_kernels.moe_grouped
CHUNK_ITEM_ROWS = 64


def chunk(n: torch.Tensor, ids: torch.Tensor, bank, gate_max=None, up_lim=None, rows: int = CHUNK_ITEM_ROWS) -> torch.Tensor:
    """A prompt chunk's pairs on the shared prefill module's launches (fn_prefill_kernels.moe_grouped's body: the
    pairs grouped by expert on the device, `pre_pair_rot`, the gate|up group GEMM, `pre_pair_silu_rot`, the down group
    GEMM to each pair's own place), the bf16 gate|up buffer clamped in place between the two GEMMs by the pair: the
    gate to at most `gate_max`, the up to [-up_lim, up_lim] -> yd [M S, H] fp32, unweighted, in the pairs' order.
    No limit: moe_grouped's launches without a clamp; one limit for both: its `clamp`. Runs only where
    fn_prefill_kernels builds inline; elsewhere it refuses (the host takes pairs_reference), never a fallback."""
    from tools import fn_prefill_kernels as PK
    from tools import gpu as _gpu
    if not _gpu.profile(n.device).inline("fn_prefill_kernels"):
        raise ValueError("the clamp pair's chunk runs on the prefill module's inline kernels (a device that builds "
                         "fn_prefill_kernels inline); the host takes pairs_reference")
    x = n.contiguous()
    M, S = ids.shape
    P = M * S
    mod = PK._module()
    g = PK.group_plan(ids.reshape(-1), bank.n, rows)
    R, prow = g["R"], g["prow"]
    row = torch.div(g["order"], S, rounding_mode="floor").to(torch.int32)
    kbmax = bank.ks[-1]
    xh = torch.empty(2, R, bank.H, dtype=torch.float16, device=x.device)
    if PK.ROT_ROWS:
        prow_o = torch.empty_like(prow)
        prow_o.index_copy_(0, g["order"], prow)
        row_o = torch.arange(M, dtype=torch.int32, device=x.device).repeat_interleave(S)
        mod.pre_pair_rot(x, row_o, ids.reshape(-1).to(torch.int32).contiguous(), prow_o, bank.tr, bank.kb, bank.su,
                         bank.sv, 0, xh)
    else:
        mod.pre_pair_rot(x, row, g["eid"], prow, bank.tr, bank.kb, bank.su, bank.sv, 0, xh)
    ygu = torch.empty(R, 2 * bank.I, dtype=torch.bfloat16, device=x.device)
    mod.pre_group_gemm(xh, g["cnt"], g["pstart"], g["iend"], bank.tr, bank.kb, bank.su, bank.sv, 0, bank.I, ygu, None,
                       g["items"], rows // 16, kbmax)
    clamp_gu(ygu.view(R, 2, bank.I), gate_max, up_lim)
    del xh
    xd = torch.empty(1, R, bank.I, dtype=torch.float16, device=x.device)
    mod.pre_pair_silu_rot(ygu, g["eid"], prow, bank.tr, bank.kb, bank.su, bank.sv, xd)
    del ygu
    dst = torch.empty(R, dtype=torch.int32, device=x.device)
    dst.index_copy_(0, prow.long(), g["order"].to(torch.int32))
    yd = torch.empty(P, bank.H, dtype=torch.float32, device=x.device)
    mod.pre_group_gemm(xd, g["cnt"], g["pstart"], g["iend"], bank.tr, bank.kb, bank.su, bank.sv, 2, bank.H, yd, dst,
                       g["items"], rows // 16, kbmax)
    return yd


def pairs_reference(n: torch.Tensor, ids: torch.Tensor, bank, gate_max=None, up_lim=None) -> torch.Tensor:
    """`pairs` in torch, fp32 products: each pair through its expert's dequantised matrices with the kernels'
    roundings (gate and up to bf16, the clamp on them, the activation bf16(bf16(silu(g)) u))."""
    from tools import exl3_linear as X
    from tools.fn_prefill_kernels import _fp32
    M, S = ids.shape
    out = torch.zeros(M * S, bank.H, dtype=torch.float32, device=n.device)
    for p, e in enumerate(ids.reshape(-1).tolist()):
        xr = n[p // S:p // S + 1]
        g = X.reference_matmul(xr, bank.block(e, 0)).float()
        u = X.reference_matmul(xr, bank.block(e, 1)).float()
        if gate_max is not None:
            g = g.clamp(max=gate_max)
        if up_lim is not None:
            u = u.clamp(min=-up_lim, max=up_lim)
        a = (g / (1.0 + torch.exp(-g))).to(torch.bfloat16).float() * u
        out[p] = X.reference_matmul(a.to(torch.bfloat16), _fp32(bank.block(e, 2)))[0]
    return out
