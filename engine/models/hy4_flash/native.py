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
        src = "#define EXL3_ST 3\n" + FK._HELPERS + FK._CUDA + _CUDA + _PREFILL_CUDA + _ZMAT_CUDA
        cpp = FK._CPP + _CPP
        _MOD = nb.load(f"hy4_native_{nb.tag(cpp, src)}", cpp_sources=[cpp], cuda_sources=[src],
                       functions=["hy4_vdense", "hy4_moe_gud_clamp", "hy4_pair_silu_rot_clamp", "hy4_prefill_gud",
                                  "hy4_group_plan", "hy4_pair_rot", "hy4_prefill_gud_35",
                                  "hy4_rot_in_multi", "hy4_mul_sigmoid_rot_in", "hy4_silu_mul_rot_in",
                                  "hy4_combine_rot_prefill",
                                  "hy4_zmat_score", "hy4_zmat_pv",
                                  "hy4_idx_logits_prefill", "hy4_idx_logits_decode",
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
