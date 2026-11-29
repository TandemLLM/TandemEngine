"""Model-neutral NVFP4 MoE (`[1, 16]` e4m3 micro-scales, softcapped SwiGLU) host reference & sm_121a CUDA/Triton dispatch."""

from __future__ import annotations

import functools
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from engine.methods.formats.nvfp4 import dequant_nvfp4_block16

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:  # noqa: BLE001
    HAVE_TRITON = False

_DEQUANT_SCRATCH: dict[tuple[object, int, int], torch.Tensor] = {}
_MOE_DECODE_WS: dict[tuple[object, int], tuple[torch.Tensor, ...]] = {}
_MOE_PREFILL_WS: dict[tuple[object, int, int], tuple[torch.Tensor, ...]] = {}


def softcapped_swiglu(gate: torch.Tensor, up: torch.Tensor, gate_cap: float = 4.0, up_cap: float = 25.0) -> torch.Tensor:
    dt = gate.dtype
    gf, uf = gate.float(), up.float()
    g_part = (torch.tanh(gf / gate_cap) * gate_cap) if gate_cap > 0 else gf
    u_part = (torch.tanh(uf / up_cap) * up_cap) if up_cap > 0 else uf
    return (g_part * torch.sigmoid(gf) * u_part).to(dt)


def nvfp4_moe_reference(x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, bank,
                        gate_cap: float = 4.0, up_cap: float = 25.0) -> torch.Tensor:
    """Fixed-order reference implementation: exact block-16 NVFP4 dequant + softcapped SwiGLU + fp32 accumulate."""
    E = bank.E
    interleaved = bool(getattr(bank, "interleaved", False))
    out = torch.zeros_like(x, dtype=torch.float32)
    expert_mask = F.one_hot(top_k_index.long(), num_classes=E + 1).permute(2, 1, 0)
    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
    for ex_t in expert_hit:
        ex = int(ex_t[0].item())
        if ex >= E:
            continue
        pos_k, tok_idx = torch.where(expert_mask[ex])
        w13, w2 = bank.dequant_expert(ex, dtype=x.dtype)
        gu = F.linear(x[tok_idx], w13.to(x.dtype))
        if interleaved:
            g, u = gu.unflatten(-1, (-1, 2)).unbind(-1)
        else:
            g, u = gu.chunk(2, dim=-1)
        act = softcapped_swiglu(g, u, gate_cap=gate_cap, up_cap=up_cap)
        down = F.linear(act, w2.to(x.dtype))
        out.index_add_(0, tok_idx, (down * top_k_weights[tok_idx, pos_k, None]).float())
    return out.to(x.dtype)


@functools.lru_cache(maxsize=1)
def _load_sm121a_ext():
    from engine import native_build as nb
    from tools.gpu import arch_flags

    src = nb.source(__file__, "nvfp4_moe.cu")
    cpp = nb.source(__file__, "nvfp4_moe.cpp")
    for _d in (os.path.dirname(os.path.realpath(sys.executable)), os.path.dirname(sys.executable), "/usr/local/cuda/bin"):
        if _d and _d not in os.environ.get("PATH", "").split(os.pathsep) and os.path.isdir(_d):
            os.environ["PATH"] = f"{_d}{os.pathsep}{os.environ.get('PATH', '')}"
    return nb.load(
        name="k_nvfp4_moe_sm121a_v9",
        cpp_sources=cpp,
        cuda_sources=src,
        functions=[
            "build_expert_map_cuda",
            "nvfp4_moe_cuda",
            "nvfp4_moe_grouped_cuda",
            "moe_weighted_reduce_cuda",
            "nvfp4_dequant_into",
            "nvfp4_swiglu_bf16",
            "cs_prune_top1_cuda",
            "bf16_linear_rows_cuda",
            "attn_res_blocks_cuda",
            "msg_mix_rms_cuda",
            "residual_add_cuda",
            "gate_mul_bf16_cuda",
            "moe_prefill_gather_reduce_cuda",
        ],
        extra_cuda_cflags=list(arch_flags("fn_seq_kernels")) + ["-O3", "--use_fast_math"],
    )


def _decode_ws(dev: torch.device, E: int, max_pairs: int, I: int, H: int) -> tuple[torch.Tensor, ...]:
    key = (dev, E)
    ws = _MOE_DECODE_WS.get(key)
    cap = 96
    if ws is None or ws[3].shape[0] < max_pairs or ws[3].shape[1] < I or ws[4].shape[1] < H:
        ws = _MOE_DECODE_WS[key] = (
            torch.empty((E,), dtype=torch.int32, device=dev),
            torch.empty((E, cap), dtype=torch.int32, device=dev),
            torch.empty((E, cap), dtype=torch.int32, device=dev),
            torch.empty((max(max_pairs, 96 * 8), I), dtype=torch.bfloat16, device=dev),
            torch.empty((max(max_pairs, 96 * 8), H), dtype=torch.float32, device=dev),
        )
    return ws


if HAVE_TRITON:
    _FP4_DECODE_ASM = tl.constexpr("""
    {
    .reg .b8 b0, b1, b2, b3;
    .reg .b32 t0, t1, t2, t3;
    mov.b32 {b0, b1, b2, b3}, $4;
    cvt.rn.f16x2.e2m1x2 t0, b0;
    cvt.rn.f16x2.e2m1x2 t1, b1;
    cvt.rn.f16x2.e2m1x2 t2, b2;
    cvt.rn.f16x2.e2m1x2 t3, b3;
    prmt.b32 $0, t0, t1, 0x5410;
    prmt.b32 $1, t2, t3, 0x5410;
    prmt.b32 $2, t0, t1, 0x7632;
    prmt.b32 $3, t2, t3, 0x7632;
    }
    """)

    @triton.jit
    def _split4(t, BN: tl.constexpr, W: tl.constexpr):
        t = tl.reshape(t, [BN, 2, 2, W])
        t = tl.permute(t, [0, 3, 2, 1])
        a, b = tl.split(t)
        c0, c1 = tl.split(a)
        c2, c3 = tl.split(b)
        return c0, c1, c2, c3

    @triton.jit
    def _split8(s, BN: tl.constexpr):
        t = tl.permute(tl.reshape(s, [BN, 2, 2, 2]), [0, 3, 2, 1])
        a, b = tl.split(t)
        aa, ab = tl.split(a)
        ba, bb = tl.split(b)
        s0, s1 = tl.split(aa)
        s2, s3 = tl.split(ab)
        s4, s5 = tl.split(ba)
        s6, s7 = tl.split(bb)
        return s0, s1, s2, s3, s4, s5, s6, s7

    @triton.jit
    def _fill_moe_tiles_kernel(
        COUNTS, OFFS, TILE_EX, TILE_M0, TILE_M1,
        E: tl.constexpr, BM: tl.constexpr, MAX_TILES: tl.constexpr, E_POW2: tl.constexpr,
    ):
        ex = tl.program_id(0)
        e_offs = tl.arange(0, E_POW2)
        e_mask = e_offs < E
        cnts = tl.load(COUNTS + e_offs, mask=e_mask, other=0)
        nt = (cnts + BM - 1) // BM
        end_t = tl.cumsum(nt, axis=0)
        if ex == 0:
            total = tl.sum(nt, axis=0)
            for k in range(total, MAX_TILES, 128):
                ko = k + tl.arange(0, 128)
                tl.store(TILE_EX + ko, -1, mask=ko < MAX_TILES)
        ex_cnt = tl.load(COUNTS + ex)
        if ex_cnt <= 0:
            return
        ex_off = tl.load(OFFS + ex)
        n_my = (ex_cnt + BM - 1) // BM
        end_my = tl.sum(tl.where(e_offs == ex, end_t, 0), axis=0)
        t_start = end_my - n_my
        for i in range(0, n_my):
            t_idx = t_start + i
            m0 = ex_off + i * BM
            m1 = tl.minimum(ex_off + ex_cnt, m0 + BM)
            tl.store(TILE_EX + t_idx, ex)
            tl.store(TILE_M0 + t_idx, m0)
            tl.store(TILE_M1 + t_idx, m1)

    @triton.jit
    def _nvfp4_chunk_dot_bf16(x32, packed, s_lo, s_hi, half, BN: tl.constexpr):
        we, wo = tl.inline_asm_elementwise(
            _FP4_DECODE_ASM, "=r,=r,=r,=r,r", [packed], dtype=(tl.float16, tl.float16),
            is_pure=True, pack=4,
        )
        sc = tl.where(half, s_lo[:, None], s_hi[:, None]).to(tl.float16)
        we_b = (we * sc).to(tl.bfloat16)
        wo_b = (wo * sc).to(tl.bfloat16)
        w32 = tl.reshape(tl.join(we_b, wo_b), [BN, 32])
        return tl.dot(x32, tl.trans(w32))

    @triton.jit
    def _nvfp4_moe_w13_prefill_kernel(
        X_S, W13, S13, S13_O, TILE_EX, TILE_M0, TILE_M1, ACT_S,
        I, K, KQ, stride_xs, stride_acts,
        s13_outer_stride, gate_cap, up_cap,
        INTERLEAVED: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        ex = tl.load(TILE_EX + pid_t).to(tl.int64)
        if ex < 0:
            return
        m0 = tl.load(TILE_M0 + pid_t).to(tl.int64)
        m1 = tl.load(TILE_M1 + pid_t).to(tl.int64)
        rm = m0 + tl.arange(0, BM).to(tl.int64)
        m_mask = (rm < m1)[:, None]
        rm_safe = tl.where(rm < m1, rm, m0)

        rn = pid_n * BN + tl.arange(0, BN).to(tl.int64)
        row_g = (2 * rn) if INTERLEAVED else rn
        row_u = (2 * rn + 1) if INTERLEAVED else (I + rn)

        stride_we = (2 * I) * (K // 2)
        stride_se = (2 * I) * (K // 16)
        w_row = K // 2
        s_row = K // 16

        x_base = X_S + rm_safe[:, None] * stride_xs
        xk32 = tl.arange(0, 32)[None, :]
        half = (tl.arange(0, 16) < 8)[None, :]
        wg_base = W13 + ex * stride_we + row_g[:, None] * w_row + tl.arange(0, 64)[None, :]
        wu_base = W13 + ex * stride_we + row_u[:, None] * w_row + tl.arange(0, 64)[None, :]
        sg_base = S13 + ex * stride_se + row_g[:, None] * s_row + tl.arange(0, 8)[None, :]
        su_base = S13 + ex * stride_se + row_u[:, None] * s_row + tl.arange(0, 8)[None, :]

        acc_g = tl.zeros((BM, BN), dtype=tl.float32)
        acc_u = tl.zeros((BM, BN), dtype=tl.float32)
        for q in range(0, KQ):
            pg = tl.load(wg_base + q * 64)
            cg0, cg1, cg2, cg3 = _split4(pg, BN, 16)
            sg = tl.load(sg_base + q * 8).to(tl.float16)
            sg0, sg1, sg2, sg3, sg4, sg5, sg6, sg7 = _split8(sg, BN)

            pu = tl.load(wu_base + q * 64)
            cu0, cu1, cu2, cu3 = _split4(pu, BN, 16)
            su = tl.load(su_base + q * 8).to(tl.float16)
            su0, su1, su2, su3, su4, su5, su6, su7 = _split8(su, BN)

            xb = x_base + q * 128
            x32 = tl.load(xb + xk32, mask=m_mask, other=0.0)
            weg, wog = tl.inline_asm_elementwise(_FP4_DECODE_ASM, "=r,=r,=r,=r,r", [cg0], dtype=(tl.float16, tl.float16), is_pure=True, pack=4)
            scg = tl.where(half, sg0[:, None], sg1[:, None]).to(tl.float16)
            wg32 = tl.reshape(tl.join((weg * scg).to(tl.bfloat16), (wog * scg).to(tl.bfloat16)), [BN, 32])
            acc_g = tl.dot(x32, tl.trans(wg32), acc=acc_g)
            weu, wou = tl.inline_asm_elementwise(_FP4_DECODE_ASM, "=r,=r,=r,=r,r", [cu0], dtype=(tl.float16, tl.float16), is_pure=True, pack=4)
            scu = tl.where(half, su0[:, None], su1[:, None]).to(tl.float16)
            wu32 = tl.reshape(tl.join((weu * scu).to(tl.bfloat16), (wou * scu).to(tl.bfloat16)), [BN, 32])
            acc_u = tl.dot(x32, tl.trans(wu32), acc=acc_u)

            x32 = tl.load(xb + 32 + xk32, mask=m_mask, other=0.0)
            weg, wog = tl.inline_asm_elementwise(_FP4_DECODE_ASM, "=r,=r,=r,=r,r", [cg1], dtype=(tl.float16, tl.float16), is_pure=True, pack=4)
            scg = tl.where(half, sg2[:, None], sg3[:, None]).to(tl.float16)
            wg32 = tl.reshape(tl.join((weg * scg).to(tl.bfloat16), (wog * scg).to(tl.bfloat16)), [BN, 32])
            acc_g = tl.dot(x32, tl.trans(wg32), acc=acc_g)
            weu, wou = tl.inline_asm_elementwise(_FP4_DECODE_ASM, "=r,=r,=r,=r,r", [cu1], dtype=(tl.float16, tl.float16), is_pure=True, pack=4)
            scu = tl.where(half, su2[:, None], su3[:, None]).to(tl.float16)
            wu32 = tl.reshape(tl.join((weu * scu).to(tl.bfloat16), (wou * scu).to(tl.bfloat16)), [BN, 32])
            acc_u = tl.dot(x32, tl.trans(wu32), acc=acc_u)

            x32 = tl.load(xb + 64 + xk32, mask=m_mask, other=0.0)
            weg, wog = tl.inline_asm_elementwise(_FP4_DECODE_ASM, "=r,=r,=r,=r,r", [cg2], dtype=(tl.float16, tl.float16), is_pure=True, pack=4)
            scg = tl.where(half, sg4[:, None], sg5[:, None]).to(tl.float16)
            wg32 = tl.reshape(tl.join((weg * scg).to(tl.bfloat16), (wog * scg).to(tl.bfloat16)), [BN, 32])
            acc_g = tl.dot(x32, tl.trans(wg32), acc=acc_g)
            weu, wou = tl.inline_asm_elementwise(_FP4_DECODE_ASM, "=r,=r,=r,=r,r", [cu2], dtype=(tl.float16, tl.float16), is_pure=True, pack=4)
            scu = tl.where(half, su4[:, None], su5[:, None]).to(tl.float16)
            wu32 = tl.reshape(tl.join((weu * scu).to(tl.bfloat16), (wou * scu).to(tl.bfloat16)), [BN, 32])
            acc_u = tl.dot(x32, tl.trans(wu32), acc=acc_u)

            x32 = tl.load(xb + 96 + xk32, mask=m_mask, other=0.0)
            weg, wog = tl.inline_asm_elementwise(_FP4_DECODE_ASM, "=r,=r,=r,=r,r", [cg3], dtype=(tl.float16, tl.float16), is_pure=True, pack=4)
            scg = tl.where(half, sg6[:, None], sg7[:, None]).to(tl.float16)
            wg32 = tl.reshape(tl.join((weg * scg).to(tl.bfloat16), (wog * scg).to(tl.bfloat16)), [BN, 32])
            acc_g = tl.dot(x32, tl.trans(wg32), acc=acc_g)
            weu, wou = tl.inline_asm_elementwise(_FP4_DECODE_ASM, "=r,=r,=r,=r,r", [cu3], dtype=(tl.float16, tl.float16), is_pure=True, pack=4)
            scu = tl.where(half, su6[:, None], su7[:, None]).to(tl.float16)
            wu32 = tl.reshape(tl.join((weu * scu).to(tl.bfloat16), (wou * scu).to(tl.bfloat16)), [BN, 32])
            acc_u = tl.dot(x32, tl.trans(wu32), acc=acc_u)

        outer = tl.load(S13_O + ex * s13_outer_stride)
        gf = acc_g * outer
        uf = acc_u * outer
        gp = (2.0 * tl.sigmoid(2.0 * (gf / gate_cap)) - 1.0) * gate_cap if gate_cap > 0.0 else gf
        sig = tl.sigmoid(gf)
        up = (2.0 * tl.sigmoid(2.0 * (uf / up_cap)) - 1.0) * up_cap if up_cap > 0.0 else uf
        act = (gp * sig * up).to(tl.bfloat16)
        tl.store(ACT_S + rm[:, None] * stride_acts + rn[None, :], act, mask=m_mask & (rn[None, :] < I))

    @triton.jit
    def _nvfp4_moe_w2_prefill_kernel(
        ACT_S, WT_S, W2, S2, S2_O, TILE_EX, TILE_M0, TILE_M1, DOWN_S,
        H, I, KQ, stride_acts, stride_downs, s2_outer_stride,
        BM: tl.constexpr, BN: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_t = tl.program_id(1).to(tl.int64)
        ex = tl.load(TILE_EX + pid_t).to(tl.int64)
        if ex < 0:
            return
        m0 = tl.load(TILE_M0 + pid_t).to(tl.int64)
        m1 = tl.load(TILE_M1 + pid_t).to(tl.int64)
        rm = m0 + tl.arange(0, BM).to(tl.int64)
        m_mask = (rm < m1)[:, None]
        rm_safe = tl.where(rm < m1, rm, m0)

        rn = pid_n * BN + tl.arange(0, BN).to(tl.int64)
        stride_we = H * (I // 2)
        stride_se = H * (I // 16)
        w_row = I // 2
        s_row = I // 16

        x_base = ACT_S + rm_safe[:, None] * stride_acts
        xk32 = tl.arange(0, 32)[None, :]
        half = (tl.arange(0, 16) < 8)[None, :]
        w_base = W2 + ex * stride_we + rn[:, None] * w_row + tl.arange(0, 64)[None, :]
        s_base = S2 + ex * stride_se + rn[:, None] * s_row + tl.arange(0, 8)[None, :]

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for q in range(0, KQ):
            packed = tl.load(w_base + q * 64)
            c0, c1, c2, c3 = _split4(packed, BN, 16)
            s = tl.load(s_base + q * 8).to(tl.float16)
            s0, s1, s2_, s3, s4, s5, s6, s7 = _split8(s, BN)
            xb = x_base + q * 128
            x0 = tl.load(xb + xk32, mask=m_mask, other=0.0)
            acc += _nvfp4_chunk_dot_bf16(x0, c0, s0, s1, half, BN)
            x1 = tl.load(xb + 32 + xk32, mask=m_mask, other=0.0)
            acc += _nvfp4_chunk_dot_bf16(x1, c1, s2_, s3, half, BN)
            x2 = tl.load(xb + 64 + xk32, mask=m_mask, other=0.0)
            acc += _nvfp4_chunk_dot_bf16(x2, c2, s4, s5, half, BN)
            x3 = tl.load(xb + 96 + xk32, mask=m_mask, other=0.0)
            acc += _nvfp4_chunk_dot_bf16(x3, c3, s6, s7, half, BN)

        outer = tl.load(S2_O + ex * s2_outer_stride)
        wts = tl.load(WT_S + rm, mask=(rm < m1), other=0.0)
        out_v = acc * outer * wts[:, None]
        tl.store(DOWN_S + rm[:, None] * stride_downs + rn[None, :], out_v, mask=m_mask & (rn[None, :] < H))


def _scratch_bf16(dev: torch.device, rows: int, cols: int) -> torch.Tensor:
    key = (dev, rows, cols)
    t = _DEQUANT_SCRATCH.get(key)
    if t is None:
        t = _DEQUANT_SCRATCH[key] = torch.empty((rows, cols), dtype=torch.bfloat16, device=dev)
    return t


def _nvfp4_moe_prefill_triton(x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, bank,
                              gate_cap: float, up_cap: float) -> torch.Tensor:
    E = bank.E
    M, H = x.shape
    K_top = top_k_index.shape[1]
    I = bank.w13.shape[1] // 2
    dev = x.device
    BM = 64
    N_pairs = M * K_top
    MAX_TILES = N_pairs // BM + E + 4
    E_POW2 = max(16, triton.next_power_of_2(E))
    interleaved = bool(getattr(bank, "interleaved", False))

    flat_ex = top_k_index.reshape(-1)
    valid = (flat_ex >= 0) & (flat_ex < E)
    flat_idx = torch.where(valid, flat_ex.to(torch.int32), torch.full_like(flat_ex, E, dtype=torch.int32))
    order = flat_idx.argsort(stable=True)
    counts = torch.bincount(flat_idx.to(torch.int64), minlength=E + 1)[:E].to(torch.int32)
    offs = torch.cumsum(counts, 0, dtype=torch.int32) - counts

    flat_tok = torch.arange(M, device=dev, dtype=torch.int64).repeat_interleave(K_top)[order]
    x_sorted = x.index_select(0, flat_tok)
    wt_sorted = top_k_weights.reshape(-1).float()[order]

    tile_ex = torch.empty((MAX_TILES,), dtype=torch.int32, device=dev)
    tile_m0 = torch.empty((MAX_TILES,), dtype=torch.int32, device=dev)
    tile_m1 = torch.empty((MAX_TILES,), dtype=torch.int32, device=dev)
    _fill_moe_tiles_kernel[(E,)](
        counts, offs, tile_ex, tile_m0, tile_m1,
        E=E, BM=BM, MAX_TILES=MAX_TILES, E_POW2=E_POW2, num_warps=4,
    )

    o13 = bank.w13_scale_2.float().reshape(-1)
    o2 = bank.w2_scale_2.float().reshape(-1)
    act_s = torch.empty((N_pairs, I), dtype=torch.bfloat16, device=dev)
    BN1 = 32
    _nvfp4_moe_w13_prefill_kernel[(I // BN1, MAX_TILES)](
        x_sorted, bank.w13, bank.w13_scale, o13, tile_ex, tile_m0, tile_m1, act_s,
        I, H, H // 128, x_sorted.stride(0), act_s.stride(0),
        1 if o13.numel() > 1 else 0, float(gate_cap), float(up_cap),
        INTERLEAVED=interleaved, BM=BM, BN=BN1, num_warps=4, num_stages=2,
    )

    down_s = torch.empty((N_pairs, H), dtype=torch.float32, device=dev)
    BN2 = 64
    _nvfp4_moe_w2_prefill_kernel[(H // BN2, MAX_TILES)](
        act_s, wt_sorted, bank.w2, bank.w2_scale, o2, tile_ex, tile_m0, tile_m1, down_s,
        H, I, I // 128, act_s.stride(0), down_s.stride(0),
        1 if o2.numel() > 1 else 0, BM=BM, BN=BN2, num_warps=4, num_stages=2,
    )
    inv_order = torch.empty((N_pairs,), dtype=torch.int32, device=dev)
    inv_order.scatter_(0, order, torch.arange(N_pairs, dtype=torch.int32, device=dev))
    return moe_prefill_gather_reduce_cuda(down_s, inv_order, flat_ex, M, E, K_top)


def _nvfp4_moe_prefill(x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, bank,
                       gate_cap: float, up_cap: float) -> torch.Tensor:
    M, H = x.shape
    I = bank.w13.shape[1] // 2
    if HAVE_TRITON and M > 64 and (H % 128) == 0 and (I % 128) == 0:
        from tools.k_sm121_mma import is_sm12x_cuda, nvfp4_moe_sm121_prefill
        if is_sm12x_cuda(x.device):
            return nvfp4_moe_sm121_prefill(x, top_k_index, top_k_weights, bank, gate_cap, up_cap)
        return _nvfp4_moe_prefill_triton(x, top_k_index, top_k_weights, bank, gate_cap, up_cap)
    E = bank.E
    K_top = top_k_index.shape[1]
    interleaved = bool(getattr(bank, "interleaved", False))
    flat_ex = top_k_index.reshape(-1)
    valid = (flat_ex >= 0) & (flat_ex < E)
    flat_idx = torch.where(valid, flat_ex.to(torch.int64), torch.full_like(flat_ex, E, dtype=torch.int64))
    counts = torch.bincount(flat_idx, minlength=E + 1)[:E].tolist()
    order = flat_idx.argsort(stable=True)
    flat_tok = torch.arange(M, device=x.device).repeat_interleave(K_top)[order]
    flat_wt = top_k_weights.reshape(-1).float()[order]

    ext = _load_sm121a_ext()
    w13_buf = _scratch_bf16(x.device, 2 * I, H)
    w2_buf = _scratch_bf16(x.device, H, I)
    out = torch.zeros((M, H), dtype=torch.float32, device=x.device)
    off = 0
    for ex, cnt in enumerate(counts):
        if cnt == 0:
            continue
        tok_ex = flat_tok[off:off + cnt]
        wt_ex = flat_wt[off:off + cnt]
        off += cnt
        ext.nvfp4_dequant_into(bank.w13[ex], bank.w13_scale[ex], bank.w13_scale_2, ex, w13_buf)
        ext.nvfp4_dequant_into(bank.w2[ex], bank.w2_scale[ex], bank.w2_scale_2, ex, w2_buf)
        gu = F.linear(x[tok_ex], w13_buf)
        act = ext.nvfp4_swiglu_bf16(gu, float(gate_cap), float(up_cap), interleaved)
        down = F.linear(act, w2_buf)
        out.index_add_(0, tok_ex, down.float() * wt_ex[:, None])
    return out.to(x.dtype)


def nvfp4_moe_forward(x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, bank,
                      gate_cap: float = 4.0, up_cap: float = 25.0) -> torch.Tensor:
    """Graph-safe, row-invariant NVFP4 MoE (M=1 direct PTX, M=2..64 expert-grouped PTX, M>64 SM121a/Triton Tensor-Core)."""
    if not x.is_cuda or x.dtype != torch.bfloat16 or (x.shape[1] % 16) != 0 or ((bank.w13.shape[1] // 2) % 16) != 0:
        return nvfp4_moe_reference(x, top_k_index, top_k_weights, bank, gate_cap=gate_cap, up_cap=up_cap)
    if x.shape[0] > 96:
        return _nvfp4_moe_prefill(x, top_k_index, top_k_weights, bank, gate_cap=gate_cap, up_cap=up_cap)
    M, H = x.shape
    I = bank.w13.shape[1] // 2
    K_top = top_k_index.shape[1]
    if bank.E > 512 or M * K_top == 0:
        return nvfp4_moe_reference(x, top_k_index, top_k_weights, bank, gate_cap=gate_cap, up_cap=up_cap)
    ext = _load_sm121a_ext()
    ex_cnt, ex_tok, ex_ms, act_buf, down_buf = _decode_ws(x.device, bank.E, M * K_top, I, H)
    if (H % 128) == 0 and (I % 128) == 0:
        from tools.k_sm121_mma import is_sm12x_cuda, nvfp4_moe_sm121_decode
        if is_sm12x_cuda(x.device):
            return nvfp4_moe_sm121_decode(
                x, top_k_index, top_k_weights, bank,
                ex_cnt, ex_tok, ex_ms, act_buf, down_buf, gate_cap, up_cap,
            )
    if M == 1:
        return ext.nvfp4_moe_cuda(
            x,
            top_k_index,
            top_k_weights,
            bank.w13,
            bank.w13_scale,
            bank.w13_scale_2,
            bank.w2,
            bank.w2_scale,
            bank.w2_scale_2,
            act_buf,
            float(gate_cap),
            float(up_cap),
            bool(getattr(bank, "interleaved", False)),
        )
    return ext.nvfp4_moe_grouped_cuda(
        x,
        top_k_index,
        top_k_weights,
        bank.w13,
        bank.w13_scale,
        bank.w13_scale_2,
        bank.w2,
        bank.w2_scale,
        bank.w2_scale_2,
        ex_cnt,
        ex_tok,
        ex_ms,
        act_buf,
        down_buf,
        float(gate_cap),
        float(up_cap),
        bool(getattr(bank, "interleaved", False)),
    )


_CS_CUDA_WS: dict[tuple[object, int], tuple[torch.Tensor, torch.Tensor]] = {}


def cs_prune_top1_fast(s0: torch.Tensor, fold_w: torch.Tensor, row_norm: torch.Tensor,
                       u: torch.Tensor, seed_id: torch.Tensor, seed_val: torch.Tensor,
                       u_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """2-launch zero-sync CUDA exact Cauchy-Schwarz top-1 refinement."""
    V = fold_w.shape[0]
    n_blk = (V + 255) // 256
    key = (s0.device, n_blk)
    ws = _CS_CUDA_WS.get(key)
    if ws is None:
        ws = _CS_CUDA_WS[key] = (
            torch.empty(n_blk, dtype=torch.float32, device=s0.device),
            torch.empty(n_blk, dtype=torch.int64, device=s0.device),
        )
    ext = _load_sm121a_ext()
    out_id, out_val = ext.cs_prune_top1_cuda(s0, fold_w, row_norm, u, seed_id, seed_val, u_norm, ws[0], ws[1])
    return out_id, out_val


def bf16_linear_rows_cuda(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None,
                          f32: bool = False) -> torch.Tensor:
    """Row-invariant CUDA BF16 linear `x @ w.T` for small M (`M=1 == M=2..64` bit-exact)."""
    M, N = x.shape[0], w.shape[0]
    dt = torch.float32 if f32 else x.dtype
    y = torch.empty((M, N), dtype=dt, device=x.device) if out is None else out
    if M == 0 or N == 0:
        return y
    if M <= 96 and (x.shape[1] % 64) == 0:
        from tools.k_sm121_mma import bf16_linear_mma_rows_cuda, is_sm12x_cuda
        if is_sm12x_cuda(x.device):
            return bf16_linear_mma_rows_cuda(x, w, out=y, f32=f32)
    return _load_sm121a_ext().bf16_linear_rows_cuda(x, w, y, bool(f32))


def attn_res_blocks_cuda(states: list[torch.Tensor], query: torch.Tensor, normalize_values: bool = True,
                         eps: float = 1e-6, norms: list[torch.Tensor] | None = None,
                         out_bf16: bool = False) -> tuple[torch.Tensor, ...]:
    """Zero-stack fused Block AttnRes over `states` (`Q in (1, 3)`), with optional trailing RMSNorm."""
    ns = [] if norms is None else list(norms)
    res = _load_sm121a_ext().attn_res_blocks_cuda(
        list(states), query, bool(normalize_values), float(eps), ns, bool(out_bf16),
    )
    return tuple(res)


def msg_mix_rms_cuda(h: torch.Tensor, msg: torch.Tensor, fg: torch.Tensor,
                     norm_w: torch.Tensor | None = None, eps: float = 1e-6,
                     out_bf16: bool = True) -> torch.Tensor:
    """Fused `(1 - tanh(f)) * h + tanh(g) * msg` + optional RMSNorm into BF16/FP32."""
    if (h.shape[1] % 8) == 0 and h.shape[1] <= 4096:
        from tools.k_sm121_mma import is_sm12x_cuda, msg_mix_rms_fast_cuda
        if is_sm12x_cuda(h.device):
            return msg_mix_rms_fast_cuda(h, msg, fg, norm_w=norm_w, eps=eps, out_bf16=out_bf16)
    return _load_sm121a_ext().msg_mix_rms_cuda(h, msg, fg, norm_w, float(eps), bool(out_bf16))


def residual_add_cuda(carry: torch.Tensor | None, y: torch.Tensor, out_bf16: bool = False) -> torch.Tensor:
    """Fused residual addition `carry + y` (BF16/FP32 -> BF16/FP32)."""
    return _load_sm121a_ext().residual_add_cuda(carry, y, bool(out_bf16))


def gate_mul_bf16_cuda(o: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Fused `(o.float() * sigmoid(g.float())).to(bf16)`."""
    return _load_sm121a_ext().gate_mul_bf16_cuda(o, g)


def moe_prefill_gather_reduce_cuda(down_s: torch.Tensor, inv_order: torch.Tensor,
                                   topk_idx: torch.Tensor, M: int, E: int, K_top: int) -> torch.Tensor:
    """Deterministic fixed-k gather-reduce of sorted prefill MoE outputs into BF16 [M, H]."""
    return _load_sm121a_ext().moe_prefill_gather_reduce_cuda(down_s, inv_order, topk_idx, int(M), int(E), int(K_top))


__all__ = [
    "attn_res_blocks_cuda",
    "bf16_linear_rows_cuda",
    "cs_prune_top1_fast",
    "dequant_nvfp4_block16",
    "gate_mul_bf16_cuda",
    "moe_prefill_gather_reduce_cuda",
    "msg_mix_rms_cuda",
    "nvfp4_moe_forward",
    "nvfp4_moe_reference",
    "residual_add_cuda",
    "softcapped_swiglu",
]
