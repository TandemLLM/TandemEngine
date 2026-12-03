"""Hy4-flash's own CUDA kernel: the attention's value half read packed.

`kv_b_proj` is one EXL3 projection [heads (nope + v), R]; the row path needs, for every head, the head's
weighted latent sum [R] through the head's v value rows. `vdense` reads those rows packed (K bits a weight
instead of a BF16 copy), each head with its own input. The kernel is built on the shared EXL3 row product of
tools/fn_kernels (its source is compiled in as a library; nothing of it is changed).
"""

from __future__ import annotations

import threading

import torch

from engine import native_build as nb
from engine.settings import SETTINGS as _S

_CUDA = nb.source(__file__, "vdense.cu")
_PREFILL_CUDA = nb.source(__file__, "hy4_moe_prefill.cu")
_ZMAT_CUDA = nb.source(__file__, "hy4_zmat.cu")
_OPS_CUDA = nb.source(__file__, "hy4_ops.cu")
_ATTN_V2_CUDA = nb.source(__file__, "hy4_attn_v2.cu")
_DFLY_CUDA = nb.source(__file__, "hy4_dfly.cu")
_CPP = nb.source(__file__, "vdense.cpp")
_MOD = None


def available(device) -> bool:
    """Whether this device builds the inline kernels (the row path keeps the BF16 value half where not)."""
    from tools import gpu as _gpu
    try:
        return torch.device(device).type == "cuda" and _gpu.profile(device).inline("fn_kernels")
    except Exception:  # noqa: BLE001 - no profile for this device: the plain path
        return False


def _module():
    global _MOD
    if _MOD is None:
        from tools import fn_kernels as FK
        from tools import gpu as _gpu
        src = "#define EXL3_ST 3\n" + FK._HELPERS + FK._CUDA + _CUDA + _PREFILL_CUDA + _ZMAT_CUDA + _OPS_CUDA + _ATTN_V2_CUDA + _DFLY_CUDA
        cpp = FK._CPP + _CPP
        _MOD = nb.load(f"hy4_native_{nb.tag(cpp, src)}", cpp_sources=[cpp], cuda_sources=[src],
                       functions=["hy4_vdense", "hy4_moe_gud_clamp", "hy4_pair_silu_rot_clamp", "hy4_prefill_gud",
                                  "hy4_group_plan", "hy4_pair_rot", "hy4_prefill_gud_35",
                                  "hy4_rot_in_multi", "hy4_mul_sigmoid_rot_in", "hy4_silu_mul_rot_in",
                                  "hy4_combine_rot_prefill",
                                  "hy4_zmat_score", "hy4_zmat_pv",
                                  "hy4_idx_logits_prefill", "hy4_idx_logits_decode",
                                  "hy4_dense_rows_wide", "hy4_dense_rows_wide_xh",
                                  "hy4_moe_groups_wide", "hy4_moe_sort_groups_wide", "hy4_moe_gu_stage_grouped",
                                  "hy4_moe_gud_clamp_wide", "hy4_moe_down_group_wide", "hy4_moe_m1_fused",
                                  "hy4_argmax_fp32",
                                  "hy4_idx_logits_decode_full", "hy4_commit_multi",
                                  "hy4_gemv_exact", "hy4_idx_tk_hw_gemv", "hy4_router_topk",
                                  "hy4_grp_key_fused", "hy4_idx_topk_select",
                                  "hy4_ckv_norm_rot_store", "hy4_add_rms_norm",
                                  "hy4_zmat_pv_xh", "hy4_zmat_win_fused", "hy4_vdense_xh", "hy4_heads_qa_bf16",
                                  "hy4_dfly_flash_mla", "hy4_dfly_hc_flash_mla",
                                  "fn_set_pdl", "fn_set_moe_warps", "fn_set_moe_gr", "fn_set_moe_st"],
                       extra_cuda_cflags=["-O3", "-lineinfo", *_gpu.arch_flags("fn_kernels")], verbose=False)
        gpu = _gpu.profile()
        _MOD.fn_set_pdl(int(_S.get("FN_PDL") == "1" and gpu.pdl()))
        stages, warps = gpu.moe_launch()
        _MOD.fn_set_moe_st(stages)
        _MOD.fn_set_moe_warps(warps)
        _MOD.fn_set_moe_gr(int(_S.get("FN_MOE_GR") or getattr(FK, "MOE_GR", 8)))
    return _MOD


def fits(w, heads: int, per: int, off: int, V: int) -> bool:
    """Whether the packed projection `w` can serve heads of `per` columns with V value columns from `off`."""
    return (hasattr(w, "t") and w.N == heads * per and w.K % 128 == 0 and w.N % 128 == 0 and per % 4 == 0
            and off % 4 == 0 and V % 4 == 0 and w.t.shape[2] % 16 == 0 and w.suh.numel() == w.K)


def fits_xh(w, heads: int, per: int, off: int, V: int) -> bool:
    """Whether `w` fits `hy4_vdense_xh` (whole rates 2..8 AND fractional half-rates 1.5/2.5/3.5)."""
    return (hasattr(w, "t") and w.N == heads * per and w.K % 128 == 0 and w.N % 128 == 0 and per % 4 == 0
            and off % 4 == 0 and V % 4 == 0 and w.t.shape[2] % 8 == 0
            and (w.t.shape[2] % 16 == 0 or (w.t.shape[2] // 16) in (1, 2, 3)) and w.suh.numel() == w.K)


def vdense(x: torch.Tensor, w, heads: int, per: int, off: int, V: int, out: torch.Tensor | None = None) -> torch.Tensor:
    """x [M heads, R] bf16 (row m's head h at m heads + h) -> [M heads, V] bf16: each head's input through the
    head's V columns of the packed projection `w` (an EXL3 block). Multi-row tiled for M > 1 (bit-equal to M=1)."""
    if out is None:
        out = torch.empty(x.shape[0], V, dtype=torch.bfloat16, device=x.device)
    _module().hy4_vdense(x, w.t, w.suh.reshape(-1), w.svh, out, heads, per, off)
    return out


# Ephemeral refcounted prefill workspace pool (shared across interleaved prefill threads; 0 B held at idle)
_PF_WS_LOCK = threading.Lock()
_PF_WS_DEPTH = 0
_PF_WS: dict = {}


class pf_workspace:
    """Context manager reusing prefill MoE buffers across all 41 MoE layers (zero allocator churn, 0 B held at idle)."""

    def __enter__(self):
        global _PF_WS_DEPTH
        with _PF_WS_LOCK:
            _PF_WS_DEPTH += 1
        return self

    def __exit__(self, *exc):
        global _PF_WS_DEPTH
        with _PF_WS_LOCK:
            _PF_WS_DEPTH = max(0, _PF_WS_DEPTH - 1)
            if _PF_WS_DEPTH == 0:
                _PF_WS.clear()


def _ws_get(key, shape, dtype, device):
    elem = torch.empty((), dtype=dtype).element_size()
    need_elems = 1
    for s in shape:
        need_elems *= s
    need_bytes = need_elems * elem
    with _PF_WS_LOCK:
        if _PF_WS_DEPTH <= 0:
            return torch.empty(shape, dtype=dtype, device=device)
        t = _PF_WS.get(key)
        if t is None or t.device != device or t.numel() < need_bytes:
            t = torch.empty(need_bytes, dtype=torch.uint8, device=device)
            _PF_WS[key] = t
        return t[:need_bytes].view(dtype).view(shape)


def _all_35(bank) -> bool:
    return len(bank.ks) == 1 and bank.ks[0] == 35


def moe_gud_clamp(gt: torch.Tensor, ng: torch.Tensor, bank, xs: torch.Tensor, xd: torch.Tensor, lim: float) -> None:
    """Fused gate + up + bf16 SwiGLU clamp + SiLU + down-stage rotation into `xd` (0-bit diff vs separate clamp)."""
    _module().hy4_moe_gud_clamp(gt, ng, bank.tr, bank.kb, bank.su, bank.sv, xs, xd, bank.ks[-1], float(lim))


def moe_grouped_hy4(x: torch.Tensor, ids: torch.Tensor, bank, clamp: float | None = None) -> torch.Tensor:
    """SM121a fused prefill MoE: ascending-sorted `hy4_group_plan` + SMEM-staged coalesced `hy4_pair_rot` +
    specialized kb=35 `hy4_prefill_gud_35` (zero YGU, coalesced XD) + `pre_group_gemm(down)` (0-bit diff)."""
    from tools import fn_prefill_kernels as PK
    pk_mod = PK._module()
    M, S = ids.shape
    P = M * S
    G = bank.n
    mod = _module()
    lim = float(clamp) if (clamp is not None and clamp > 0) else 0.0
    if _all_35(bank) and G <= 1024:
        R = ((P + 15 * G + 15) // 16) * 16
        items = P // 64 + G
        dev = x.device
        cnt = _ws_get("cnt", (G,), torch.int32, dev)
        pstart = _ws_get("pstart", (G,), torch.int32, dev)
        raw_start = _ws_get("raw_start", (G,), torch.int32, dev)
        iend16 = _ws_get("iend16", (G,), torch.int32, dev)
        iend64 = _ws_get("iend64", (G,), torch.int32, dev)
        dst = _ws_get("dst", (R,), torch.int32, dev)
        sorted_e, order = torch.sort(ids.reshape(-1).to(torch.int32), stable=True)
        mod.hy4_group_plan(sorted_e, order, G, cnt, pstart, raw_start, iend16, iend64, dst)
        # xh and yd are never live concurrently: alias one byte buffer to save 402 MB (4k) / 855 MB (8k)
        xh = _ws_get("xh_yd", (2, R, bank.H), torch.float16, dev)
        mod.hy4_pair_rot(x, S, cnt, pstart, iend16, dst, bank.tr, bank.kb, bank.su, bank.sv, xh)
        xd = _ws_get("xd", (1, R, bank.I), torch.float16, dev)
        mod.hy4_prefill_gud_35(xh, cnt, pstart, iend64, bank.tr, bank.kb, bank.su, bank.sv, xd, items, lim)
        del xh
        yd = _ws_get("xh_yd", (P, bank.H), torch.float32, dev)
        pk_mod.pre_group_gemm(xd, cnt, pstart, iend64, bank.tr, bank.kb, bank.su, bank.sv, 2, bank.H, yd, dst, items, 4, 35)
        return yd
    from tools import fn_prefill_kernels as PK
    pk_mod = PK._module()
    g = PK.group_plan(ids.reshape(-1), G, 64)
    R, prow, cnt, pstart, iend, items = g["R"], g["prow"], g["cnt"], g["pstart"], g["iend"], g["items"]
    row = torch.div(g["order"], S, rounding_mode="floor").to(torch.int32)
    kbmax = bank.ks[-1]
    xh = torch.empty(2, R, bank.H, dtype=torch.float16, device=x.device)
    pk_mod.pre_pair_rot(x, row, g["eid"], prow, bank.tr, bank.kb, bank.su, bank.sv, 0, xh)
    xd = torch.empty(1, R, bank.I, dtype=torch.float16, device=x.device)
    mod.hy4_prefill_gud(xh, cnt, pstart, iend, bank.tr, bank.kb, bank.su, bank.sv, xd, items, kbmax, lim)
    del xh
    dst = torch.empty(R, dtype=torch.int32, device=x.device)
    dst.index_copy_(0, prow.long(), g["order"].to(torch.int32))
    yd = torch.empty(P, bank.H, dtype=torch.float32, device=x.device)
    pk_mod.pre_group_gemm(xd, cnt, pstart, iend, bank.tr, bank.kb, bank.su, bank.sv, 2, bank.H, yd, dst, items, 4, kbmax)
    return yd


def moe_grouped_clamp(x: torch.Tensor, ids: torch.Tensor, bank, rows: int = 64, clamp: float | None = None) -> torch.Tensor:
    """`fn_prefill_kernels.moe_grouped` with bf16 SwiGLU clamp fused into `pair_silu_rot` (fallback path)."""
    from tools import fn_prefill_kernels as PK
    from tools import gpu as _gpu
    if clamp is None or clamp <= 0 or not _gpu.profile(x.device).inline("fn_prefill_kernels"):
        return PK.moe_grouped(x, ids, bank, rows=rows, clamp=clamp)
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
    del xh
    xd = torch.empty(1, R, bank.I, dtype=torch.float16, device=x.device)
    _module().hy4_pair_silu_rot_clamp(ygu, g["eid"], prow, bank.tr, bank.kb, bank.su, bank.sv, xd, float(clamp))
    del ygu
    dst = torch.empty(R, dtype=torch.int32, device=x.device)
    dst.index_copy_(0, prow.long(), g["order"].to(torch.int32))
    yd = torch.empty(P, bank.H, dtype=torch.float32, device=x.device)
    mod.pre_group_gemm(xd, g["cnt"], g["pstart"], g["iend"], bank.tr, bank.kb, bank.su, bank.sv, 2, bank.H, yd, dst,
                       g["items"], rows // 16, kbmax)
    return yd


def zmat_score(qa: torch.Tensor, qr: torch.Tensor, base_or_ptrs: torch.Tensor, scr: torch.Tensor,
               idx: torch.Tensor, aux1: torch.Tensor, aux2: torch.Tensor, lane: torch.Tensor,
               mode: int, layer_off: int, cap: int, block: int, scale: float, sep_part: bool = False) -> torch.Tensor:
    """Zero-materialization indirect-gather m16n8k16 attention scores -> fp32 [M, H, n] (0-bit diff vs K_.mm)."""
    qa_c = qa if qa.is_contiguous() else qa.contiguous()
    idx_c = idx if idx.is_contiguous() else idx.contiguous()
    s_out = torch.empty(qa_c.shape[0], qa_c.shape[1], idx_c.shape[1], dtype=torch.float32, device=qa_c.device)
    _module().hy4_zmat_score(qa_c, qr, base_or_ptrs, scr, idx_c, aux1, aux2, lane, s_out,
                             mode, layer_off, cap, block, float(scale), bool(sep_part))
    return s_out


def zmat_pv(p: torch.Tensor, base_or_ptrs: torch.Tensor, scr: torch.Tensor,
            idx: torch.Tensor, aux1: torch.Tensor, aux2: torch.Tensor, lane: torch.Tensor,
            mode: int, layer_off: int, cap: int, block: int, sep_part: bool = False) -> torch.Tensor:
    """Zero-materialization indirect-gather m16n8k16 P @ V_lat -> bf16 [M, H, 512] (0-bit diff vs K_.mm)."""
    p_c = p if p.is_contiguous() else p.contiguous()
    idx_c = idx if idx.is_contiguous() else idx.contiguous()
    mix_out = torch.empty(p_c.shape[0], p_c.shape[1], 512, dtype=torch.bfloat16, device=p_c.device)
    _module().hy4_zmat_pv(p_c, base_or_ptrs, scr, idx_c, aux1, aux2, lane, mix_out,
                          mode, layer_off, cap, block, bool(sep_part))
    return mix_out


def rot_in_multi(x: torch.Tensor, suhs: tuple) -> list[torch.Tensor]:
    """Read `x [M, K]` bf16 once and produce rotated `xh [1, M, K]` fp16 for 2 or 3 weights sharing `x` (0-bit diff)."""
    x2 = x if (x.stride(1) == 1 and x.stride(0) % 4 == 0 and x.data_ptr() % 8 == 0) else x.contiguous()
    M, K = x2.shape
    dev = x2.device
    n = len(suhs)
    assert n in (2, 3)
    xhs = [torch.empty(1, M, K, dtype=torch.float16, device=dev) for _ in range(n)]
    _module().hy4_rot_in_multi(x2, suhs[0], suhs[1], suhs[2] if n == 3 else None,
                               xhs[0], xhs[1], xhs[2] if n == 3 else None)
    return xhs


def mul_sigmoid_rot_in(x: torch.Tensor, g: torch.Tensor, suh: torch.Tensor) -> torch.Tensor:
    """Fused `K_.mul_sigmoid(x, g)` + EXL3 `rot_in` -> `xh [1, M, K]` fp16 (0-bit diff)."""
    x2 = x if (x.stride(1) == 1 and x.stride(0) % 4 == 0 and x.data_ptr() % 8 == 0) else x.contiguous()
    g2 = g if (g.stride(1) == 1 and g.stride(0) % 4 == 0 and g.data_ptr() % 8 == 0) else g.contiguous()
    M, K = x2.shape
    xh = torch.empty(1, M, K, dtype=torch.float16, device=x2.device)
    _module().hy4_mul_sigmoid_rot_in(x2, g2, suh, xh)
    return xh


def silu_mul_rot_in(g: torch.Tensor, u: torch.Tensor, suh: torch.Tensor) -> torch.Tensor:
    """Fused `F.silu(g) * u` + EXL3 `rot_in` -> `xh [1, M, K]` fp16 (0-bit diff)."""
    g2 = g if (g.stride(1) == 1 and g.stride(0) % 4 == 0 and g.data_ptr() % 8 == 0) else g.contiguous()
    u2 = u if (u.stride(1) == 1 and u.stride(0) % 4 == 0 and u.data_ptr() % 8 == 0) else u.contiguous()
    M, K = g2.shape
    xh = torch.empty(1, M, K, dtype=torch.float16, device=g2.device)
    _module().hy4_silu_mul_rot_in(g2, u2, suh, xh)
    return xh


def combine_rot_prefill(yd: torch.Tensor, ids: torch.Tensor, wts: torch.Tensor, suh: torch.Tensor) -> torch.Tensor:
    """Fused ascending-ID `moe_combine` + EXL3 `rot_in` -> `xh [1, M, K]` fp16 (0-bit diff)."""
    M, _ = ids.shape
    K = yd.shape[1]
    xh = torch.empty(1, M, K, dtype=torch.float16, device=yd.device)
    _module().hy4_combine_rot_prefill(yd.contiguous(), ids.to(torch.int32).contiguous(), wts.contiguous(), suh, xh)
    return xh


def idx_logits_prefill(qi: torch.Tensor, gk: torch.Tensor, wsc: torch.Tensor, qg: torch.Tensor) -> torch.Tensor:
    """Fused sparse indexer score GEMM + wsum_relu + causal/self mask -> fp32 [t, G+1] in pf_workspace (0-bit diff)."""
    t = qi.shape[0]
    G = gk.shape[0]
    z_out = _ws_get("sparse_z", (t, G + 1), torch.float32, qi.device)
    _module().hy4_idx_logits_prefill(qi.contiguous(), gk.contiguous(), wsc.contiguous(), qg.to(torch.int64).contiguous(), z_out)
    return z_out


def idx_logits_decode(qi: torch.Tensor, gk: torch.Tensor, wsc: torch.Tensor, logit_out: torch.Tensor, gcap: int) -> None:
    """Fused single-lane decode sparse indexer score GEMM + wsum_relu into `logit_out[:, :gcap]` (0-bit diff)."""
    empty_i64 = torch.empty(0, dtype=torch.int64, device=qi.device)
    _module().hy4_idx_logits_decode(qi.contiguous(), gk.contiguous(), empty_i64, 0, wsc.contiguous(), logit_out, int(gcap), False)


def idx_logits_decode_multi(qi: torch.Tensor, gptrs: torch.Tensor, lane: torch.Tensor, layer_off: int,
                            wsc: torch.Tensor, logit_out: torch.Tensor, gcap: int) -> None:
    """Fused multi-lane decode sparse indexer score GEMM + wsum_relu into `logit_out[:, :gcap]` (0-bit diff)."""
    _module().hy4_idx_logits_decode(qi.contiguous(), gptrs, lane.contiguous(), int(layer_off), wsc.contiguous(), logit_out, int(gcap), True)


def dense_rows_wide(x: torch.Tensor, w, out: torch.Tensor | None = None, max_mt: int = 3) -> torch.Tensor:
    """Multi-tile wide EXL3 row GEMM (`MT=1/2/3`, `WARPS=4/8`, `WN=4`, physical cluster folding `(S,4)->(S/2,8)`,
    and `M=1` fused `rot_in` + `dq8_frac35_fast`) with identical K-slices and reduction order as `FK.dense` (0-bit diff)."""
    from tools import fn_kernels as FK
    S, warps = FK.dense_split(w.tile_n, w.K, w.kb)
    M = x.shape[0]
    if out is None:
        out = torch.empty(M, w.N, dtype=torch.float32 if w.out_fp32 else torch.bfloat16, device=x.device)
    xh = (torch.empty(0, dtype=torch.float16, device=x.device) if M == 1
          else torch.empty(w.suh.shape[0], M, w.K, dtype=torch.float16, device=x.device))
    _module().hy4_dense_rows_wide(x, w.t, w.suh, w.svh, xh, out, w.bounds[0], w.bounds[1], S, warps, int(max_mt))
    return out


def dense_rows_wide_xh(xh: torch.Tensor, w, out: torch.Tensor | None = None, max_mt: int = 3) -> torch.Tensor:
    """`dense_rows_wide` taking already-rotated `xh [G, M, Kin]` fp16 (skips `dense_rot_kernel`, 0-bit diff)."""
    from tools import fn_kernels as FK
    S, warps = FK.dense_split(w.tile_n, w.K, w.kb)
    M = xh.shape[1]
    if out is None:
        out = torch.empty(M, w.N, dtype=torch.float32 if w.out_fp32 else torch.bfloat16, device=xh.device)
    _module().hy4_dense_rows_wide_xh(xh, w.t, w.svh, out, w.bounds[0], w.bounds[1], S, warps, int(max_mt))
    return out


def moe_wide_ok() -> bool:
    """Whether `hy4_moe_*_wide` (GR=8/16/32) & `hy4_moe_m1_fused` match active GPU MoE launch shape (warps=4, st=3)."""
    from tools import gpu as _gpu
    stages, warps = _gpu.profile().moe_launch()
    return stages == 3 and warps == 4


def moe_groups_wide(flat: torch.Tensor, order: torch.Tensor, gr: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """Build MoE expert groups up to `gr` (<=32) pairs/group -> `(gt [P, 34], ng [1])` int32."""
    P = flat.numel()
    gt = torch.empty(P, 34, dtype=torch.int32, device=flat.device)
    ng = torch.empty(1, dtype=torch.int32, device=flat.device)
    _module().hy4_moe_groups_wide(flat, order, gt, ng, int(gr))
    return gt, ng


def moe_sort_groups_wide(ids: torch.Tensor, E: int, gr: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch 64-bit counting sort + wide group builder for distinct per-row top-k `ids [M<=64, k]` (0-bit diff)."""
    P = ids.numel()
    gt = torch.empty(P, 34, dtype=torch.int32, device=ids.device)
    ng = torch.empty(1, dtype=torch.int32, device=ids.device)
    _module().hy4_moe_sort_groups_wide(ids, int(E), gt, ng, int(gr))
    return gt, ng


def moe_gu_stage_grouped(x: torch.Tensor, gt: torch.Tensor, ng: torch.Tensor, S: int, max_g: int,
                         bank, xs: torch.Tensor) -> None:
    """Grouped gate|up `rot_in` staging (1x `suh` load/group, 1x `x` load/row, accepts strided `x`, 0-bit diff)."""
    x2 = x if (x.stride(1) == 1 and x.stride(0) % 4 == 0 and x.data_ptr() % 8 == 0) else x.contiguous()
    _module().hy4_moe_gu_stage_grouped(x2, gt, ng, int(S), int(max_g), bank.tr, bank.kb, bank.su, bank.sv, xs)


def moe_gud_clamp_wide(gt: torch.Tensor, ng: torch.Tensor, bank, xs: torch.Tensor, xd: torch.Tensor,
                       lim: float, gr: int = 16, max_g: int = 0) -> None:
    """Fused wide gate|up + clamp + SiLU + down-stage (`GR=8/16/32`, sequential 8-row `red`, 4-CTA/SM kb35, 0-bit diff)."""
    gr_cap = 8 if gr <= 8 else (16 if gr <= 16 else 32)
    _module().hy4_moe_gud_clamp_wide(gt, ng, bank.tr, bank.kb, bank.su, bank.sv, xs, xd,
                                     bank.ks[-1], float(lim), gr_cap, int(max_g), _all_35(bank))


def moe_down_group_wide(gt: torch.Tensor, ng: torch.Tensor, bank, xd: torch.Tensor, yd: torch.Tensor,
                        gr: int = 16, max_g: int = 0) -> None:
    """Wide streamed MoE down projection (`GR=8/16/32`, sequential 8-row `red`, 4-CTA/SM kb35, 0-bit diff)."""
    gr_cap = 8 if gr <= 8 else (16 if gr <= 16 else 32)
    _module().hy4_moe_down_group_wide(gt, ng, bank.tr, bank.kb, bank.su, bank.sv, xd, yd,
                                      bank.ks[-1], gr_cap, int(max_g), _all_35(bank))


def moe_m1_fused(x: torch.Tensor, flat: torch.Tensor, bank, xs: torch.Tensor, xd: torch.Tensor,
                 yd: torch.Tensor, lim: float) -> None:
    """M=1 fused MoE (`gu_stage_m1` + `gud_clamp_m1` + `down_m1`, 10.9 KB SMEM, 4-CTA/SM kb35, 0-bit diff)."""
    x2 = x if (x.stride(1) == 1 and x.data_ptr() % 8 == 0) else x.contiguous()
    _module().hy4_moe_m1_fused(x2, flat, bank.tr, bank.kb, bank.su, bank.sv, xs, xd, yd,
                               bank.ks[-1], float(lim), _all_35(bank))


def argmax_fp32(x: torch.Tensor, out: torch.Tensor) -> None:
    """Single-launch coalesced float4 argmax over `[M, V]` fp32 -> `int64 [M]` (0-bit diff with `torch.argmax`)."""
    _module().hy4_argmax_fp32(x, out)


def idx_logits_decode_full(qi: torch.Tensor, gk: torch.Tensor, bgk: torch.Tensor, cidx: torch.Tensor,
                           gmax: torch.Tensor, bok: torch.Tensor, wsc: torch.Tensor,
                           gcap: int, bg: int) -> torch.Tensor:
    """Single-launch single-lane decode sparse indexer logits (committed + block + `-inf` masks, 0-bit diff)."""
    M = qi.shape[0]
    logit = torch.empty(M, gcap + bg, dtype=torch.float32, device=qi.device)
    empty_i64 = torch.empty(0, dtype=torch.int64, device=qi.device)
    _module().hy4_idx_logits_decode_full(qi.contiguous(), gk.contiguous(), bgk.contiguous(), cidx.contiguous(),
                                         gmax.contiguous(), bok.contiguous(), empty_i64, 0, wsc.contiguous(),
                                         logit, int(gcap), int(bg), False)
    return logit


def idx_logits_decode_full_multi(qi: torch.Tensor, gptrs: torch.Tensor, bgk: torch.Tensor, cidx: torch.Tensor,
                                 gmax: torch.Tensor, bok: torch.Tensor, lane: torch.Tensor, layer_off: int,
                                 wsc: torch.Tensor, gcap: int, bg: int) -> torch.Tensor:
    """Single-launch multi-lane decode sparse indexer logits (committed + block + `-inf` masks, 0-bit diff)."""
    M = qi.shape[0]
    logit = torch.empty(M, gcap + bg, dtype=torch.float32, device=qi.device)
    _module().hy4_idx_logits_decode_full(qi.contiguous(), gptrs, bgk.contiguous(), cidx.contiguous(),
                                         gmax.contiguous(), bok.contiguous(), lane.contiguous(), int(layer_off),
                                         wsc.contiguous(), logit, int(gcap), int(bg), True)
    return logit


def commit_multi(meta: torch.Tensor, max_block: int, blat: torch.Tensor, bik: torch.Tensor, bgk: torch.Tensor,
                 pick_q: torch.Tensor | None, pick_ok: torch.Tensor | None, sidx: torch.Tensor, widx: torch.Tensor,
                 rr: int, Wn: int) -> None:
    """Single-launch multi-lane joint commit across all sparse, window, pick, and hist buffers."""
    _module().hy4_commit_multi(meta, int(max_block), blat, bik, bgk, pick_q, pick_ok, sidx, widx, int(rr), int(Wn))


def gemv_exact(x: torch.Tensor, w: torch.Tensor, sigmoid: bool = False, bf16: bool = False) -> torch.Tensor:
    """Exact K_._gemv(KB=4096, num_warps=8) CUDA GEMV with TN=4 register reuse & batched reduction (0-bit diff)."""
    x2 = x if (x.stride(1) == 1 and (x.stride(0) % 8 == 0 or x.shape[0] == 1)) else x.contiguous()
    w2 = w if (w.stride(1) == 1 and w.stride(0) % 8 == 0) else w.contiguous()
    out = torch.empty(x2.shape[0], w2.shape[0], dtype=torch.bfloat16 if bf16 else torch.float32, device=x.device)
    _module().hy4_gemv_exact(x2, w2, out, bool(sigmoid))
    return out


def idx_tk_hw_gemv(x: torch.Tensor, w_tk: torch.Tensor, w_hw: torch.Tensor | None = None):
    """Fused 1-launch bf16 GEMV for sparse indexer token_key_projection (+ optional head_weight_projection, 0-bit diff)."""
    x2 = x if (x.stride(1) == 1 and (x.stride(0) % 8 == 0 or x.shape[0] == 1)) else x.contiguous()
    out1 = torch.empty(x2.shape[0], w_tk.shape[0], dtype=torch.bfloat16, device=x.device)
    if w_hw is not None:
        out2 = torch.empty(x2.shape[0], w_hw.shape[0], dtype=torch.bfloat16, device=x.device)
        _module().hy4_idx_tk_hw_gemv(x2, w_tk, out1, w_hw, out2)
        return out1, out2
    _module().hy4_idx_tk_hw_gemv(x2, w_tk, out1, None, None)
    return out1, None


def router_cuda(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, k: int, scale: float, renorm: bool) -> tuple:
    """Exact 0-bit diff CUDA sigmoid router (`hy4_gemv_exact` + register-resident `hy4_router_topk`)."""
    sc = gemv_exact(x, w, sigmoid=True, bf16=False)
    ids = torch.empty(x.shape[0], k, dtype=torch.int32, device=x.device)
    wts = torch.empty(x.shape[0], k, dtype=torch.float32, device=x.device)
    _module().hy4_router_topk(sc, bias.float().contiguous() if bias.dtype != torch.float32 else bias.contiguous(),
                              ids, wts, int(k), float(scale), bool(renorm))
    return ids, wts


def grp_key_fused(ik_or_ptrs: torch.Tensor, bik: torch.Tensor, gq: torch.Tensor, lt: torch.Tensor,
                  anc: torch.Tensor, lane: torch.Tensor | None, layer_off: int, cap: int, block: int,
                  wv: torch.Tensor, wg: torch.Tensor, ape: torch.Tensor, wn: torch.Tensor,
                  cos: torch.Tensor, sin: torch.Tensor, bgk_out: torch.Tensor,
                  eps: float, rd: int, multi: bool) -> None:
    """1-launch gather + KB=128 val/gat + APE + 4-row softmax pool + K_._norm(128) + grope rot -> bgk_out (0-bit diff)."""
    lane_t = lane.contiguous() if lane is not None else torch.empty(0, dtype=torch.int64, device=bik.device)
    _module().hy4_grp_key_fused(
        ik_or_ptrs, bik, gq.contiguous(), lt.contiguous(), anc.contiguous(), lane_t,
        int(layer_off), int(cap), int(block), wv, wg, ape, wn,
        cos.contiguous(), sin.contiguous(), bgk_out, float(eps), int(rd), bool(multi))


def idx_topk_select(logit: torch.Tensor, gcap: int, bg: int, group_topk: int, rr: int,
                    bgid: torch.Tensor, qg: torch.Tensor, p_pos: torch.Tensor,
                    pick_q: torch.Tensor | None = None, pick_ok: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """1-launch bitonic (N<=8192) / 4-pass radix (N>8192) topk_stable + bgid remap + sort + pq/valid/pick (0-bit diff)."""
    M = logit.shape[0]
    NS = int(group_topk) * int(rr)
    pq = torch.empty(M, NS, dtype=torch.int64, device=logit.device)
    val = torch.empty(M, NS, dtype=torch.bool, device=logit.device)
    _module().hy4_idx_topk_select(logit.contiguous(), int(gcap), int(bg), int(group_topk), int(rr),
                                  bgid.contiguous(), qg.contiguous(), p_pos.contiguous(), pq, val, pick_q, pick_ok)
    return pq, val


def ckv_norm_rot_store(ckv: torch.Tensor, wn: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                       out: torch.Tensor, R: int, rd: int, eps: float) -> None:
    """1-launch strided ckv[:, :R] K_._norm + ckv[:, R:] K_._rot -> blat_out (0-bit diff)."""
    _module().hy4_ckv_norm_rot_store(ckv, wn, cos.contiguous(), sin.contiguous(), out, int(R), int(rd), float(eps))


def add_rms_norm(a: torch.Tensor, b: torch.Tensor, wn: torch.Tensor, eps: float) -> torch.Tensor:
    """1-launch bf16 (a + b) + exact K_._norm(KB=4096) for K=3072 (0-bit diff)."""
    out = torch.empty_like(a)
    _module().hy4_add_rms_norm(a.contiguous(), b.contiguous(), wn.contiguous(), out, float(eps))
    return out


def zmat_pv_xh(p: torch.Tensor, base_or_ptrs: torch.Tensor, scr: torch.Tensor,
               idx: torch.Tensor, aux1: torch.Tensor, aux2: torch.Tensor, lane: torch.Tensor,
               suh: torch.Tensor | None, mode: int, layer_off: int, cap: int, block: int,
               sep_part: bool = False) -> torch.Tensor:
    """D=128 ldmatrix.x2.trans PV (+ optional fused suh WHT128 -> head-major [H, M, 512] fp16; 0-bit diff)."""
    p_c = p if p.is_contiguous() else p.contiguous()
    idx_c = idx if idx.is_contiguous() else idx.contiguous()
    M, H = p_c.shape[0], p_c.shape[1]
    if suh is not None:
        suh_1d = suh.reshape(-1).contiguous()
        out = torch.empty(H, M, 512, dtype=torch.float16, device=p_c.device)
        _module().hy4_zmat_pv_xh(p_c, base_or_ptrs, scr, idx_c, aux1, aux2, lane, suh_1d, out,
                                 int(mode), int(layer_off), int(cap), int(block), bool(sep_part))
        return out
    out = torch.empty(M, H, 512, dtype=torch.bfloat16, device=p_c.device)
    _module().hy4_zmat_pv_xh(p_c, base_or_ptrs, scr, idx_c, aux1, aux2, lane, None, out,
                             int(mode), int(layer_off), int(cap), int(block), bool(sep_part))
    return out


def zmat_win_fused(qa: torch.Tensor, qr: torch.Tensor, valid: torch.Tensor, sink: torch.Tensor,
                   base_or_ptrs: torch.Tensor, scr: torch.Tensor, idx: torch.Tensor,
                   aux1: torch.Tensor, aux2: torch.Tensor, lane: torch.Tensor,
                   suh: torch.Tensor | None, mode: int, layer_off: int, cap: int, block: int,
                   scale: float, sep_part: bool = False) -> torch.Tensor:
    """1-launch window (n=512, H=64) score + exact softmax_sink + ldmatrix PV (+ fused suh WHT128 -> [H, M, 512] fp16)."""
    qa_c = qa if qa.is_contiguous() else qa.contiguous()
    idx_c = idx if idx.is_contiguous() else idx.contiguous()
    val_c = valid if valid.is_contiguous() else valid.contiguous()
    sink_c = sink.reshape(-1).contiguous()
    M, H = qa_c.shape[0], qa_c.shape[1]
    if suh is not None:
        suh_1d = suh.reshape(-1).contiguous()
        out = torch.empty(H, M, 512, dtype=torch.float16, device=qa_c.device)
        _module().hy4_zmat_win_fused(qa_c, qr, val_c, sink_c, base_or_ptrs, scr, idx_c, aux1, aux2, lane,
                                     suh_1d, out, int(mode), int(layer_off), int(cap), int(block),
                                     float(scale), bool(sep_part))
        return out
    out = torch.empty(M, H, 512, dtype=torch.bfloat16, device=qa_c.device)
    _module().hy4_zmat_win_fused(qa_c, qr, val_c, sink_c, base_or_ptrs, scr, idx_c, aux1, aux2, lane,
                                 None, out, int(mode), int(layer_off), int(cap), int(block),
                                 float(scale), bool(sep_part))
    return out


def vdense_xh(xh: torch.Tensor, w, heads: int, per: int, off: int, V: int,
              out: torch.Tensor | None = None) -> torch.Tensor:
    """Pre-rotated head-major `xh [H, M, R]` fp16 -> `[M * H, V]` bf16 (WN=2xWK=8, 32 KB SMEM, zero dead CTAs, 0-bit diff)."""
    M = xh.shape[1]
    if out is None:
        out = torch.empty(M * heads, V, dtype=torch.bfloat16, device=xh.device)
    _module().hy4_vdense_xh(xh, w.t, w.svh, out, int(heads), int(per), int(off))
    return out


def heads_qa_bf16(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Exact MT=1/2/3 BK=64 ldmatrix.x2.trans `[M, H, K]` @ `[H, K, J]` -> `[M, H, J]` bf16 (zero BI=64 pad, 0-bit diff)."""
    M, H, _ = a.shape
    J = w.shape[2]
    out = torch.empty(M, H, J, dtype=torch.bfloat16, device=a.device)
    _module().hy4_heads_qa_bf16(a, w, out)
    return out


def dfly_flash_mla(qa: torch.Tensor, qr: torch.Tensor, own: torch.Tensor,
                   lat_ptrs: torch.Tensor, pq_ptrs: torch.Tensor, pok_ptrs: torch.Tensor,
                   lt: torch.Tensor, caps: torch.Tensor, sink: torch.Tensor,
                   suh: torch.Tensor | None, B: int, Q: int, n_ctx: int, scale: float) -> torch.Tensor:
    """Zero-materialization indirect-gather split-K Flash-MLA for DFly2 3L (+ optional suh WHT128 -> [H, B*Q, 512] fp16)."""
    H = qa.shape[1]
    sink_1d = sink.reshape(-1).contiguous()
    if suh is not None:
        suh_1d = suh.reshape(-1).contiguous()
        out = torch.empty(H, B * Q, 512, dtype=torch.float16, device=qa.device)
        _module().hy4_dfly_flash_mla(qa, qr, own, lat_ptrs, pq_ptrs, pok_ptrs, lt, caps, sink_1d, suh_1d, out,
                                     int(B), int(Q), int(n_ctx), float(scale))
        return out
    out = torch.empty(B * Q, H, 512, dtype=torch.bfloat16, device=qa.device)
    _module().hy4_dfly_flash_mla(qa, qr, own, lat_ptrs, pq_ptrs, pok_ptrs, lt, caps, sink_1d, None, out,
                                 int(B), int(Q), int(n_ctx), float(scale))
    return out


def dfly_hc_flash_mla(qa: torch.Tensor, qr: torch.Tensor,
                      lat_ptrs: torch.Tensor, pq_ptrs: torch.Tensor, pok_ptrs: torch.Tensor,
                      lt: torch.Tensor, caps: torch.Tensor, sink_ctx: torch.Tensor,
                      blk: torch.Tensor, rel: torch.Tensor, sink_blk: torch.Tensor,
                      glin: torch.Tensor, gbias: torch.Tensor,
                      suh: torch.Tensor | None, B: int, n_ctx: int, slot: int, depth: int,
                      scale: float) -> torch.Tensor:
    """Zero-materialization split-K Flash-MLA + fused HC block-mix + tanh gate (+ optional suh WHT128 -> [H, B, 512] fp16)."""
    H = qa.shape[1]
    sc_1d = sink_ctx.reshape(-1).contiguous()
    sb_1d = sink_blk.reshape(-1).contiguous()
    if suh is not None:
        suh_1d = suh.reshape(-1).contiguous()
        out = torch.empty(H, B, 512, dtype=torch.float16, device=qa.device)
        _module().hy4_dfly_hc_flash_mla(qa, qr, lat_ptrs, pq_ptrs, pok_ptrs, lt, caps, sc_1d,
                                        blk, rel, sb_1d, glin, gbias, suh_1d, out,
                                        int(B), int(n_ctx), int(slot), int(depth), float(scale))
        return out
    out = torch.empty(B, H, 512, dtype=torch.bfloat16, device=qa.device)
    _module().hy4_dfly_hc_flash_mla(qa, qr, lat_ptrs, pq_ptrs, pok_ptrs, lt, caps, sc_1d,
                                    blk, rel, sb_1d, glin, gbias, None, out,
                                    int(B), int(n_ctx), int(slot), int(depth), float(scale))
    return out
