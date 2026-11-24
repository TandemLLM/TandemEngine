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

    Shared(gate_max=None, up_lim=None)    .pairs and .chunk, the op's `rows` and `chunk` (ENG-605 round 4 D6)

A bank whose last expert (id bank.n - 1) is a shared expert that every row reads in its last slot (the router's ids
with one more slot: fn_kernels' MoEBank as Flash-Next fills it): the same launches, and between them the routed
slots clamped by the op's pair, the shared slot by its own (`shared=` of `pairs`, `chunk` and `pairs_reference`;
either limit None: that half unclamped). `Shared.pairs` past ROWS rows (a prompt chunk the op hands the row group,
in a layer whose routed experts take no pair) is `Shared.chunk`. Without `shared=` nothing changes.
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


def clamp_slots(ygu: torch.Tensor, k: int, routed=(None, None), shared=(None, None)) -> torch.Tensor:
    """The gate|up buffer [M k, 2, I] in the pairs' order, every row's last slot the shared expert's, clamped in
    place: the first k - 1 slots of a row by `routed`, the last by `shared` ((gate_max, up_lim), either None: that
    half unclamped)."""
    v = ygu.view(-1, k, 2, ygu.shape[-1])
    for sl, (gm, ul) in ((slice(0, k - 1), routed), (slice(k - 1, k), shared)):
        if gm is not None:
            v[:, sl, 0].clamp_(max=gm)
        if ul is not None:
            v[:, sl, 1].clamp_(min=-ul, max=ul)
    return ygu


def clamp_grouped(ygu: torch.Tensor, I: int, first: torch.Tensor, routed=(None, None),
                  shared=(None, None)) -> torch.Tensor:
    """The gate|up buffer [R, 2 I] of a chunk in the grouped layout (fn_prefill_kernels.group_plan: experts in
    ascending id, the shared expert the last), clamped in place: a row at or past `first` (the shared expert's first
    padded row, a device scalar: no host sync) by `shared`, the rows before it by `routed` (either limit None: that
    half of those rows unclamped). The bounds are bf16 values the limits hold exactly, so a row's clamp is the scalar
    clamp's."""
    shared_rows = (torch.arange(ygu.shape[0], device=ygu.device) >= first)[:, None]
    inf = float("inf")
    for half, cols in ((0, slice(0, I)), (1, slice(I, 2 * I))):
        r, s = routed[half], shared[half]
        if r is None and s is None:
            continue
        b = torch.where(shared_rows, inf if s is None else float(s), inf if r is None else float(r)).to(ygu.dtype)
        if half == 0:
            ygu[:, cols].clamp_(max=b)
        else:
            ygu[:, cols].clamp_(min=-b, max=b)
    return ygu


def _pairs(mod, FK, z, ids, bank, gate_max, up_lim, grouped: bool, shared=None):
    M, k = ids.shape

    def clamp(ygu):
        if shared is None:
            return clamp_gu(ygu, gate_max, up_lim)
        return clamp_slots(ygu, k, (gate_max, up_lim), shared)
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
        clamp(ygu)
        mod.fn_moe_down_group(ygu, gt, ng, bank.tr, bank.kb, bank.su, bank.sv, yd, bank.ks[-1])
        return yd
    mod.fn_moe_gu(z, flat, order, bank.tr, bank.kb, bank.su, bank.sv, ygu, bank.ks[-1])
    clamp(ygu)
    mod.fn_moe_down(ygu, flat, order, bank.tr, bank.kb, bank.su, bank.sv, yd, bank.ks[-1])
    return yd


def pairs(n: torch.Tensor, ids: torch.Tensor, bank, gate_max=None, up_lim=None, shared=None) -> torch.Tensor:
    """Every pair's down output yd [M S, H] fp32, unweighted, the gate|up buffer clamped between the launches
    (`shared`: the last slot's own pair, `clamp_slots`)."""
    from tools import fn_kernels as FK
    from tools import gpu as _gpu
    if not (n.is_cuda and _gpu.profile(n.device).inline("fn_kernels")):
        raise ValueError("the clamp pair runs on the bank's inline kernels (a device that builds fn_kernels inline); "
                         "the host takes pairs_reference")
    mod, z, M = FK._module(), n.contiguous(), ids.shape[0]
    if M <= ROWS:
        return _pairs(mod, FK, z, ids, bank, gate_max, up_lim, grouped=False, shared=shared)
    return torch.cat([_pairs(mod, FK, z[i:i + SUB], ids[i:i + SUB], bank, gate_max, up_lim, grouped=True,
                             shared=shared) for i in range(0, M, SUB)])


#: the rows an item of the prefill module's group GEMM takes in `chunk`: `mlp.experts`' group_rows default, the
#: rows its bank branch hands fn_prefill_kernels.moe_grouped
CHUNK_ITEM_ROWS = 64


def chunk(n: torch.Tensor, ids: torch.Tensor, bank, gate_max=None, up_lim=None, rows: int = CHUNK_ITEM_ROWS, *,
          shared=None) -> torch.Tensor:
    """A prompt chunk's pairs on the shared prefill module's launches (fn_prefill_kernels.moe_grouped's body: the
    pairs grouped by expert on the device, `pre_pair_rot`, the gate|up group GEMM, `pre_pair_silu_rot`, the down group
    GEMM to each pair's own place), the bf16 gate|up buffer clamped in place between the two GEMMs by the pair: the
    gate to at most `gate_max`, the up to [-up_lim, up_lim] -> yd [M S, H] fp32, unweighted, in the pairs' order.
    No limit: moe_grouped's launches without a clamp; one limit for both: its `clamp`. `shared`: the bank's last
    expert's rows clamped by their own pair (`clamp_grouped`). Runs only where fn_prefill_kernels builds inline;
    elsewhere it refuses (the host takes pairs_reference), never a fallback."""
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
    if shared is None:
        clamp_gu(ygu.view(R, 2, bank.I), gate_max, up_lim)
    else:
        clamp_grouped(ygu, bank.I, g["pstart"][bank.n - 1], (gate_max, up_lim), shared)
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


def pairs_reference(n: torch.Tensor, ids: torch.Tensor, bank, gate_max=None, up_lim=None, shared=None) -> torch.Tensor:
    """`pairs` in torch, fp32 products: each pair through its expert's dequantised matrices with the kernels'
    roundings (gate and up to bf16, the clamp on them, the activation bf16(bf16(silu(g)) u)); `shared`: a row's last
    slot takes that pair, as `clamp_slots`."""
    from tools import exl3_linear as X
    from tools.fn_prefill_kernels import _fp32
    M, S = ids.shape
    lims = (gate_max, up_lim)
    out = torch.zeros(M * S, bank.H, dtype=torch.float32, device=n.device)
    for p, e in enumerate(ids.reshape(-1).tolist()):
        xr = n[p // S:p // S + 1]
        g = X.reference_matmul(xr, bank.block(e, 0)).float()
        u = X.reference_matmul(xr, bank.block(e, 1)).float()
        gate_max, up_lim = (shared if shared is not None and p % S == S - 1 else lims)
        if gate_max is not None:
            g = g.clamp(max=gate_max)
        if up_lim is not None:
            u = u.clamp(min=-up_lim, max=up_lim)
        a = (g / (1.0 + torch.exp(-g))).to(torch.bfloat16).float() * u
        out[p] = X.reference_matmul(a.to(torch.bfloat16), _fp32(bank.block(e, 2)))[0]
    return out


class Shared:
    """The op's `rows` and `chunk` (`.pairs`, `.chunk`) for a bank whose last expert is a shared expert in every
    row's last slot (ENG-605 round 4 D6), with that slot's own clamp pair (either limit None: that half unclamped);
    the routed slots take the pair the op hands in, as `pairs` and `chunk` do."""

    def __init__(self, gate_max=None, up_lim=None):
        self.shared = (gate_max, up_lim)

    def __repr__(self) -> str:
        return f"k_moe_clamp.Shared{self.shared}"

    def pairs(self, n, ids, bank, gate_max=None, up_lim=None):
        """`pairs` with the shared slot's pair; past ROWS rows `chunk` (the op hands a layer whose routed experts
        take no pair its chunk through the row group)."""
        if ids.shape[0] > ROWS:
            return self.chunk(n, ids, bank, gate_max, up_lim)
        return pairs(n, ids, bank, gate_max, up_lim, shared=self.shared)

    def chunk(self, n, ids, bank, gate_max=None, up_lim=None, rows: int = CHUNK_ITEM_ROWS):
        return chunk(n, ids, bank, gate_max, up_lim, rows, shared=self.shared)

    def reference(self, n, ids, bank, gate_max=None, up_lim=None):
        return pairs_reference(n, ids, bank, gate_max, up_lim, shared=self.shared)
