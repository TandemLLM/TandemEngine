"""Model-neutral MXFP8 (`[1, 32]` / `[32, 32]` e4m3fn + ue8m0 exponent scales) reference & sm_121a CUDA dispatch."""

from __future__ import annotations

import functools
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from engine.methods.formats.mxfp8 import dequant_mxfp8_block32
from tools.k_nvfp4_moe import _load_sm121a_ext, _scratch_bf16, softcapped_swiglu


def mxfp8_linear(x: torch.Tensor, weight: torch.Tensor, scale_inv: torch.Tensor,
                 bias: torch.Tensor | None = None, out: torch.Tensor | None = None, f32: bool = False) -> torch.Tensor:
    """Linear over [1, 32] or [32, 32] ue8m0 MXFP8 weight."""
    w = dequant_mxfp8_block32(weight, scale_inv, out_dtype=torch.float32 if f32 else x.dtype)
    xi = x.float() if f32 else x
    bi = None if bias is None else bias.to(w.dtype)
    y = F.linear(xi, w, bi)
    if f32:
        y = y.float()
    return y if out is None else out.copy_(y)


def mxfp8_moe_reference(x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, bank,
                        gate_cap: float = 4.0, up_cap: float = 25.0) -> torch.Tensor:
    """Exact block-32 MXFP8 MoE reference with softcapped SwiGLU and fp32 accumulation."""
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
def _load_mxfp8_ext():
    from torch.utils.cpp_extension import load_inline
    from tools.gpu import arch_flags

    src = r"""
    #include <torch/extension.h>
    #include <cuda_runtime.h>
    #include <cuda_bf16.h>
    #include <cuda_fp8.h>
    #include <c10/cuda/CUDAStream.h>

    __device__ __forceinline__ float ue8m0_decode(uint8_t u) {
        if (u == 255) return 0.0f;
        uint32_t bits = static_cast<uint32_t>(u) << 23;
        return (u == 0) ? exp2f(-127.0f) : __uint_as_float(bits);
    }

    __device__ __forceinline__ float warp_sum32(float v) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
        }
        return v;
    }

    template <bool INTERLEAVED>
    __global__ void mxfp8_up_act_kernel(
        const __nv_bfloat16* __restrict__ x,          // [M, K]
        const int32_t* __restrict__ topk_idx,          // [M, K_top]
        const uint8_t* __restrict__ w13,               // [E, 2*I, K] (fp8 e4m3fn)
        const uint8_t* __restrict__ w13_scale,         // [E, sn, K/32] (uint8 ue8m0)
        int s_rows_per_ex, int s_row_div,
        __nv_bfloat16* __restrict__ act_out,           // [M * K_top, I]
        int I, int K, int K_top, float gate_cap, float up_cap
    ) {
        int warp_id = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        int i = (blockIdx.x * 4) + warp_id;
        int ms = blockIdx.y;
        if (i >= I) return;
        int m = ms / K_top;
        int ex = topk_idx[ms];
        if (ex < 0) {
            if (lane == 0) act_out[(size_t)ms * I + i] = __float2bfloat16(0.0f);
            return;
        }
        int row_g = INTERLEAVED ? (2 * i) : i;
        int row_u = INTERLEAVED ? (2 * i + 1) : (I + i);
        size_t w_stride = (size_t)2 * I * K;
        size_t s_stride = (size_t)s_rows_per_ex * (K / 32);
        const uint8_t* wg = w13 + (size_t)ex * w_stride + (size_t)row_g * K;
        const uint8_t* wu = w13 + (size_t)ex * w_stride + (size_t)row_u * K;
        const uint8_t* sg = w13_scale + (size_t)ex * s_stride + (size_t)(row_g / s_row_div) * (K / 32);
        const uint8_t* su = w13_scale + (size_t)ex * s_stride + (size_t)(row_u / s_row_div) * (K / 32);
        const __nv_bfloat16* xm = x + (size_t)m * K;

        float acc_g = 0.0f;
        float acc_u = 0.0f;
        int nb = K / 32;
        for (int b = lane; b < nb; b += 32) {
            float sc_g = ue8m0_decode(sg[b]);
            float sc_u = ue8m0_decode(su[b]);
            const uint4* pg = reinterpret_cast<const uint4*>(wg + b * 32);
            const uint4* pu = reinterpret_cast<const uint4*>(wu + b * 32);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(xm + b * 32);
            float gacc = 0.0f;
            float uacc = 0.0f;
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                uint4 vg = pg[c];
                uint4 vu = pu[c];
                const __nv_fp8_storage_t* bg = reinterpret_cast<const __nv_fp8_storage_t*>(&vg);
                const __nv_fp8_storage_t* bu = reinterpret_cast<const __nv_fp8_storage_t*>(&vu);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float2 xv = __bfloat1622float2(x2[c * 8 + j]);
                    float wg0 = __half2float(__nv_cvt_fp8_to_halfraw(bg[2 * j], __NV_E4M3));
                    float wg1 = __half2float(__nv_cvt_fp8_to_halfraw(bg[2 * j + 1], __NV_E4M3));
                    float wu0 = __half2float(__nv_cvt_fp8_to_halfraw(bu[2 * j], __NV_E4M3));
                    float wu1 = __half2float(__nv_cvt_fp8_to_halfraw(bu[2 * j + 1], __NV_E4M3));
                    gacc = fmaf(xv.x, wg0, gacc);
                    gacc = fmaf(xv.y, wg1, gacc);
                    uacc = fmaf(xv.x, wu0, uacc);
                    uacc = fmaf(xv.y, wu1, uacc);
                }
            }
            acc_g = fmaf(gacc, sc_g, acc_g);
            acc_u = fmaf(uacc, sc_u, acc_u);
        }
        acc_g = warp_sum32(acc_g);
        acc_u = warp_sum32(acc_u);
        if (lane == 0) {
            float gp = (gate_cap > 0.0f) ? (tanhf(acc_g / gate_cap) * gate_cap) : acc_g;
            float sig = 1.0f / (1.0f + expf(-acc_g));
            float up = (up_cap > 0.0f) ? (tanhf(acc_u / up_cap) * up_cap) : acc_u;
            act_out[(size_t)ms * I + i] = __float2bfloat16(gp * sig * up);
        }
    }

    __global__ void mxfp8_down_reduce_kernel(
        const __nv_bfloat16* __restrict__ act_in,     // [M * K_top, I]
        const int32_t* __restrict__ topk_idx,          // [M, K_top]
        const float* __restrict__ topk_w,              // [M, K_top]
        const uint8_t* __restrict__ w2,                // [E, H, I] (fp8 e4m3fn)
        const uint8_t* __restrict__ w2_scale,          // [E, sn, I/32] (uint8 ue8m0)
        int s_rows_per_ex, int s_row_div,
        __nv_bfloat16* __restrict__ out,               // [M, H]
        int H, int I, int K_top
    ) {
        int warp_id = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        int h = (blockIdx.x * 4) + warp_id;
        int m = blockIdx.y;
        if (h >= H) return;

        float sum_h = 0.0f;
        int nb = I / 32;
        for (int k = 0; k < K_top; ++k) {
            int ms = m * K_top + k;
            int ex = topk_idx[ms];
            if (ex < 0) continue;
            const uint8_t* wp = w2 + ((size_t)ex * H + h) * I;
            const uint8_t* sp = w2_scale + ((size_t)ex * s_rows_per_ex + (h / s_row_div)) * nb;
            const __nv_bfloat16* am = act_in + (size_t)ms * I;

            float acc = 0.0f;
            for (int b = lane; b < nb; b += 32) {
                float sc = ue8m0_decode(sp[b]);
                const uint4* pw = reinterpret_cast<const uint4*>(wp + b * 32);
                const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(am + b * 32);
                float bacc = 0.0f;
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    uint4 vw = pw[c];
                    const __nv_fp8_storage_t* bw = reinterpret_cast<const __nv_fp8_storage_t*>(&vw);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float2 av = __bfloat1622float2(a2[c * 8 + j]);
                        float w0 = __half2float(__nv_cvt_fp8_to_halfraw(bw[2 * j], __NV_E4M3));
                        float w1 = __half2float(__nv_cvt_fp8_to_halfraw(bw[2 * j + 1], __NV_E4M3));
                        bacc = fmaf(av.x, w0, bacc);
                        bacc = fmaf(av.y, w1, bacc);
                    }
                }
                acc = fmaf(bacc, sc, acc);
            }
            acc = warp_sum32(acc);
            if (lane == 0) {
                sum_h = fmaf(acc, topk_w[ms], sum_h);
            }
        }
        if (lane == 0) {
            out[(size_t)m * H + h] = __float2bfloat16(sum_h);
        }
    }

    __global__ void mxfp8_dequant_expert_kernel(
        const uint8_t* __restrict__ w,       // [N, K]
        const uint8_t* __restrict__ scale,   // [sn, K/32]
        __nv_bfloat16* __restrict__ out,     // [N, K]
        int N, int nb, int s_row_div
    ) {
        size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        size_t total = (size_t)N * nb;
        if (idx >= total) return;
        int n = (int)(idx / nb);
        int b = (int)(idx - (size_t)n * nb);
        float sc = ue8m0_decode(scale[(size_t)(n / s_row_div) * nb + b]);
        const uint4* pw = reinterpret_cast<const uint4*>(w + idx * 32);
        __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(out + idx * 32);
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            uint4 vw = pw[c];
            const __nv_fp8_storage_t* bw = reinterpret_cast<const __nv_fp8_storage_t*>(&vw);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float w0 = __half2float(__nv_cvt_fp8_to_halfraw(bw[2 * j], __NV_E4M3)) * sc;
                float w1 = __half2float(__nv_cvt_fp8_to_halfraw(bw[2 * j + 1], __NV_E4M3)) * sc;
                dst[c * 8 + j] = __float22bfloat162_rn(make_float2(w0, w1));
            }
        }
    }

    torch::Tensor mxfp8_moe_cuda(
        torch::Tensor x,
        torch::Tensor topk_idx,
        torch::Tensor topk_w,
        torch::Tensor w13,
        torch::Tensor w13_scale,
        torch::Tensor w2,
        torch::Tensor w2_scale,
        double gate_cap,
        double up_cap,
        bool interleaved
    ) {
        int M = x.size(0);
        int H = x.size(1);
        int K_top = topk_idx.size(1);
        int I = w13.size(1) / 2;
        if (M == 0) return torch::empty({0, H}, x.options());

        auto idx32 = (topk_idx.dtype() == torch::kInt32) ? topk_idx.contiguous() : topk_idx.to(torch::kInt32).contiguous();
        auto tw32 = (topk_w.dtype() == torch::kFloat32) ? topk_w.contiguous() : topk_w.to(torch::kFloat32).contiguous();
        auto x_bf = x.contiguous();
        int s13_rows = w13_scale.size(1);
        int s13_div = (s13_rows == 2 * I) ? 1 : 32;
        int s2_rows = w2_scale.size(1);
        int s2_div = (s2_rows == H) ? 1 : 32;

        auto act = torch::empty({M * K_top, I}, x.options());
        auto out = torch::empty({M, H}, x.options());

        auto stream = c10::cuda::getCurrentCUDAStream();
        dim3 g1((I + 3) / 4, M * K_top);
        if (interleaved) {
            mxfp8_up_act_kernel<true><<<g1, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf.data_ptr()),
                idx32.data_ptr<int32_t>(),
                reinterpret_cast<const uint8_t*>(w13.data_ptr()),
                reinterpret_cast<const uint8_t*>(w13_scale.data_ptr()),
                s13_rows, s13_div,
                reinterpret_cast<__nv_bfloat16*>(act.data_ptr()),
                I, H, K_top, static_cast<float>(gate_cap), static_cast<float>(up_cap)
            );
        } else {
            mxfp8_up_act_kernel<false><<<g1, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf.data_ptr()),
                idx32.data_ptr<int32_t>(),
                reinterpret_cast<const uint8_t*>(w13.data_ptr()),
                reinterpret_cast<const uint8_t*>(w13_scale.data_ptr()),
                s13_rows, s13_div,
                reinterpret_cast<__nv_bfloat16*>(act.data_ptr()),
                I, H, K_top, static_cast<float>(gate_cap), static_cast<float>(up_cap)
            );
        }

        dim3 g2((H + 3) / 4, M);
        mxfp8_down_reduce_kernel<<<g2, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(act.data_ptr()),
            idx32.data_ptr<int32_t>(),
            tw32.data_ptr<float>(),
            reinterpret_cast<const uint8_t*>(w2.data_ptr()),
            reinterpret_cast<const uint8_t*>(w2_scale.data_ptr()),
            s2_rows, s2_div,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            H, I, K_top
        );
        return out;
    }

    void mxfp8_dequant_into(
        torch::Tensor w_ex,
        torch::Tensor scale_ex,
        torch::Tensor out_bf16
    ) {
        int N = w_ex.size(0);
        int K = out_bf16.size(1);
        int nb = K / 32;
        int s_rows = scale_ex.size(0);
        int s_div = (s_rows == N) ? 1 : 32;
        size_t total = (size_t)N * nb;
        int th = 256;
        int bl = (int)((total + th - 1) / th);
        auto stream = c10::cuda::getCurrentCUDAStream();
        mxfp8_dequant_expert_kernel<<<bl, th, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(w_ex.data_ptr()),
            reinterpret_cast<const uint8_t*>(scale_ex.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr()),
            N, nb, s_div
        );
    }
    """
    import os as _os, sys as _sys
    for _d in (_os.path.dirname(_os.path.realpath(_sys.executable)), _os.path.dirname(_sys.executable), "/usr/local/cuda/bin"):
        if _d and _d not in _os.environ.get("PATH", "").split(_os.pathsep) and _os.path.isdir(_d):
            _os.environ["PATH"] = f"{_d}{_os.pathsep}{_os.environ.get('PATH', '')}"
    return load_inline(
        name="k_mxfp8_moe_sm121a_v4",
        cpp_sources=(
            "torch::Tensor mxfp8_moe_cuda(torch::Tensor x, torch::Tensor topk_idx, torch::Tensor topk_w, "
            "torch::Tensor w13, torch::Tensor w13_scale, torch::Tensor w2, torch::Tensor w2_scale, "
            "double gate_cap, double up_cap, bool interleaved);"
            "void mxfp8_dequant_into(torch::Tensor w_ex, torch::Tensor scale_ex, torch::Tensor out_bf16);"
        ),
        cuda_sources=src,
        functions=["mxfp8_moe_cuda", "mxfp8_dequant_into"],
        extra_cuda_cflags=list(arch_flags("fn_seq_kernels")) + ["-O3", "--use_fast_math"],
    )


def _mxfp8_moe_prefill(x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, bank,
                       gate_cap: float, up_cap: float) -> torch.Tensor:
    E = bank.E
    M, H = x.shape
    K_top = top_k_index.shape[1]
    I = bank.w13.shape[1] // 2
    interleaved = bool(getattr(bank, "interleaved", False))
    flat_ex = top_k_index.reshape(-1)
    valid = (flat_ex >= 0) & (flat_ex < E)
    flat_idx = torch.where(valid, flat_ex.to(torch.int64), torch.full_like(flat_ex, E, dtype=torch.int64))
    counts = torch.bincount(flat_idx, minlength=E + 1)[:E].tolist()
    order = flat_idx.argsort(stable=True)
    flat_tok = torch.arange(M, device=x.device).repeat_interleave(K_top)[order]
    flat_wt = top_k_weights.reshape(-1).float()[order]

    ext = _load_mxfp8_ext()
    ext4 = _load_sm121a_ext()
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
        ext.mxfp8_dequant_into(bank.w13[ex], bank.w13_scale[ex], w13_buf)
        ext.mxfp8_dequant_into(bank.w2[ex], bank.w2_scale[ex], w2_buf)
        gu = F.linear(x[tok_ex], w13_buf)
        act = ext4.nvfp4_swiglu_bf16(gu, float(gate_cap), float(up_cap), interleaved)
        down = F.linear(act, w2_buf)
        out.index_add_(0, tok_ex, down.float() * wt_ex[:, None])
    return out.to(x.dtype)


def mxfp8_moe_forward(x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, bank,
                      gate_cap: float = 4.0, up_cap: float = 25.0) -> torch.Tensor:
    """Graph-safe, row-invariant MXFP8 MoE for M<=32; grouped Tensor-Core prefill for M>32."""
    if not x.is_cuda or x.dtype != torch.bfloat16 or (x.shape[1] % 32) != 0 or ((bank.w13.shape[1] // 2) % 32) != 0:
        return mxfp8_moe_reference(x, top_k_index, top_k_weights, bank, gate_cap=gate_cap, up_cap=up_cap)
    if x.shape[0] > 32:
        return _mxfp8_moe_prefill(x, top_k_index, top_k_weights, bank, gate_cap=gate_cap, up_cap=up_cap)
    ext = _load_mxfp8_ext()
    return ext.mxfp8_moe_cuda(
        x,
        top_k_index,
        top_k_weights,
        bank.w13,
        bank.w13_scale,
        bank.w2,
        bank.w2_scale,
        float(gate_cap),
        float(up_cap),
        bool(getattr(bank, "interleaved", False)),
    )


__all__ = ["dequant_mxfp8_block32", "mxfp8_linear", "mxfp8_moe_forward", "mxfp8_moe_reference"]
