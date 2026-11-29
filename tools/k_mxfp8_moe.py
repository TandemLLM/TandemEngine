"""Model-neutral MXFP8 (`[1, 32]` / `[32, 32]` e4m3fn + ue8m0 exponent scales) reference & sm_121a CUDA/Triton dispatch."""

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
from tools.k_nvfp4_moe import (
    HAVE_TRITON,
    _decode_ws,
    _load_sm121a_ext,
    _scratch_bf16,
    softcapped_swiglu,
)

if HAVE_TRITON:
    import triton
    import triton.language as tl
    from tools.k_nvfp4_moe import _fill_moe_tiles_kernel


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
    #include <cuda_fp16.h>
    #include <cuda_bf16.h>
    #include <cuda_fp8.h>
    #include <c10/cuda/CUDAStream.h>

    __device__ __forceinline__ float ue8m0_decode(uint8_t u) {
        if (u == 255) return 0.0f;
        uint32_t bits = static_cast<uint32_t>(u) << 23;
        return (u == 0) ? exp2f(-127.0f) : __uint_as_float(bits);
    }

    __device__ __forceinline__ void decode_2fp8(uint16_t h, float2& out) {
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        uint32_t r;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(h));
        out = __half22float2(*reinterpret_cast<const __half2*>(&r));
    #else
        const __nv_fp8_storage_t* b = reinterpret_cast<const __nv_fp8_storage_t*>(&h);
        out.x = __half2float(__nv_cvt_fp8_to_halfraw(b[0], __NV_E4M3));
        out.y = __half2float(__nv_cvt_fp8_to_halfraw(b[1], __NV_E4M3));
    #endif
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
        const uint8_t* __restrict__ w13,               // [E, 2*I, K]
        const uint8_t* __restrict__ w13_scale,         // [E, sn, K/32]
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
            uint4 vg0 = __ldg(pg), vg1 = __ldg(pg + 1);
            uint4 vu0 = __ldg(pu), vu1 = __ldg(pu + 1);
            const uint16_t* hg0 = reinterpret_cast<const uint16_t*>(&vg0);
            const uint16_t* hg1 = reinterpret_cast<const uint16_t*>(&vg1);
            const uint16_t* hu0 = reinterpret_cast<const uint16_t*>(&vu0);
            const uint16_t* hu1 = reinterpret_cast<const uint16_t*>(&vu1);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(xm + b * 32);
            float gacc = 0.0f;
            float uacc = 0.0f;
            float2 dg[16], du[16];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                decode_2fp8(hg0[j], dg[j]);
                decode_2fp8(hg1[j], dg[8 + j]);
                decode_2fp8(hu0[j], du[j]);
                decode_2fp8(hu1[j], du[8 + j]);
            }
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float2 xv = __bfloat1622float2(x2[j]);
                gacc = fmaf(xv.x, dg[j].x, gacc);
                gacc = fmaf(xv.y, dg[j].y, gacc);
                uacc = fmaf(xv.x, du[j].x, uacc);
                uacc = fmaf(xv.y, du[j].y, uacc);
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
        const uint8_t* __restrict__ w2,                // [E, H, I]
        const uint8_t* __restrict__ w2_scale,          // [E, sn, I/32]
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
                uint4 vw0 = __ldg(pw), vw1 = __ldg(pw + 1);
                const uint16_t* hw0 = reinterpret_cast<const uint16_t*>(&vw0);
                const uint16_t* hw1 = reinterpret_cast<const uint16_t*>(&vw1);
                const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(am + b * 32);
                float bacc = 0.0f;
                float2 dw[16];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    decode_2fp8(hw0[j], dw[j]);
                    decode_2fp8(hw1[j], dw[8 + j]);
                }
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    float2 av = __bfloat1622float2(a2[j]);
                    bacc = fmaf(av.x, dw[j].x, bacc);
                    bacc = fmaf(av.y, dw[j].y, bacc);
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

    template <bool INTERLEAVED>
    __global__ void mxfp8_up_act_grouped_kernel(
        const __nv_bfloat16* __restrict__ x,          // [M, K]
        const int32_t* __restrict__ ex_cnt,            // [E]
        const int32_t* __restrict__ ex_tok,            // [E, CAP]
        const int32_t* __restrict__ ex_ms,             // [E, CAP]
        const uint8_t* __restrict__ w13,               // [E, 2*I, K]
        const uint8_t* __restrict__ w13_scale,         // [E, sn, K/32]
        int s_rows_per_ex, int s_row_div,
        __nv_bfloat16* __restrict__ act_out,           // [M * K_top, I]
        int I, int K, int CAP, float gate_cap, float up_cap
    ) {
        int ex = blockIdx.y;
        int cnt = ex_cnt[ex];
        if (cnt == 0) return;
        int warp_id = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        int i = (blockIdx.x * 4) + warp_id;
        if (i >= I) return;

        int row_g = INTERLEAVED ? (2 * i) : i;
        int row_u = INTERLEAVED ? (2 * i + 1) : (I + i);
        size_t w_stride = (size_t)2 * I * K;
        size_t s_stride = (size_t)s_rows_per_ex * (K / 32);
        const uint8_t* wg = w13 + (size_t)ex * w_stride + (size_t)row_g * K;
        const uint8_t* wu = w13 + (size_t)ex * w_stride + (size_t)row_u * K;
        const uint8_t* sg = w13_scale + (size_t)ex * s_stride + (size_t)(row_g / s_row_div) * (K / 32);
        const uint8_t* su = w13_scale + (size_t)ex * s_stride + (size_t)(row_u / s_row_div) * (K / 32);

        int nb = K / 32;
        for (int base = 0; base < cnt; base += 8) {
            int n_c = cnt - base;
            if (n_c > 8) n_c = 8;
            const __nv_bfloat16* xm[8];
            int ms_v[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                if (c < n_c) {
                    size_t idx = (size_t)ex * CAP + (base + c);
                    xm[c] = x + (size_t)ex_tok[idx] * K;
                    ms_v[c] = ex_ms[idx];
                } else {
                    xm[c] = x;
                    ms_v[c] = 0;
                }
            }

            float acc_g[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float acc_u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

            for (int b = lane; b < nb; b += 32) {
                float sc_g = ue8m0_decode(sg[b]);
                float sc_u = ue8m0_decode(su[b]);
                const uint4* pg = reinterpret_cast<const uint4*>(wg + b * 32);
                const uint4* pu = reinterpret_cast<const uint4*>(wu + b * 32);
                uint4 vg0 = __ldg(pg);
                uint4 vg1 = __ldg(pg + 1);
                uint4 vu0 = __ldg(pu);
                uint4 vu1 = __ldg(pu + 1);
                const uint16_t* hg0 = reinterpret_cast<const uint16_t*>(&vg0);
                const uint16_t* hg1 = reinterpret_cast<const uint16_t*>(&vg1);
                const uint16_t* hu0 = reinterpret_cast<const uint16_t*>(&vu0);
                const uint16_t* hu1 = reinterpret_cast<const uint16_t*>(&vu1);
                float2 dg[16], du[16];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    decode_2fp8(hg0[j], dg[j]);
                    decode_2fp8(hg1[j], dg[8 + j]);
                    decode_2fp8(hu0[j], du[j]);
                    decode_2fp8(hu1[j], du[8 + j]);
                }

                for (int c = 0; c < n_c; ++c) {
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(xm[c] + b * 32);
                    float gacc = 0.0f;
                    float uacc = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        float2 xv = __bfloat1622float2(x2[j]);
                        gacc = fmaf(xv.x, dg[j].x, gacc);
                        gacc = fmaf(xv.y, dg[j].y, gacc);
                        uacc = fmaf(xv.x, du[j].x, uacc);
                        uacc = fmaf(xv.y, du[j].y, uacc);
                    }
                    acc_g[c] = fmaf(gacc, sc_g, acc_g[c]);
                    acc_u[c] = fmaf(uacc, sc_u, acc_u[c]);
                }
            }

            for (int c = 0; c < n_c; ++c) {
                float rg = warp_sum32(acc_g[c]);
                float ru = warp_sum32(acc_u[c]);
                if (lane == 0) {
                    float gp = (gate_cap > 0.0f) ? (tanhf(rg / gate_cap) * gate_cap) : rg;
                    float sig = 1.0f / (1.0f + expf(-rg));
                    float up = (up_cap > 0.0f) ? (tanhf(ru / up_cap) * up_cap) : ru;
                    act_out[(size_t)ms_v[c] * I + i] = __float2bfloat16(gp * sig * up);
                }
            }
        }
    }

    __global__ void mxfp8_down_grouped_kernel(
        const __nv_bfloat16* __restrict__ act_in,     // [M * K_top, I]
        const int32_t* __restrict__ ex_cnt,            // [E]
        const int32_t* __restrict__ ex_ms,             // [E, CAP]
        const uint8_t* __restrict__ w2,                // [E, H, I]
        const uint8_t* __restrict__ w2_scale,          // [E, sn, I/32]
        int s_rows_per_ex, int s_row_div,
        float* __restrict__ down_buf,                  // [M * K_top, H]
        int H, int I, int CAP
    ) {
        int ex = blockIdx.y;
        int cnt = ex_cnt[ex];
        if (cnt == 0) return;
        int warp_id = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        int h = (blockIdx.x * 4) + warp_id;
        if (h >= H) return;

        int nb = I / 32;
        const uint8_t* wp = w2 + ((size_t)ex * H + h) * I;
        const uint8_t* sp = w2_scale + ((size_t)ex * s_rows_per_ex + (h / s_row_div)) * nb;

        for (int base = 0; base < cnt; base += 8) {
            int n_c = cnt - base;
            if (n_c > 8) n_c = 8;
            const __nv_bfloat16* am[8];
            int ms_v[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                if (c < n_c) {
                    int ms = ex_ms[(size_t)ex * CAP + (base + c)];
                    am[c] = act_in + (size_t)ms * I;
                    ms_v[c] = ms;
                } else {
                    am[c] = act_in;
                    ms_v[c] = 0;
                }
            }

            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int b = lane; b < nb; b += 32) {
                float sc = ue8m0_decode(sp[b]);
                const uint4* pw = reinterpret_cast<const uint4*>(wp + b * 32);
                uint4 vw0 = __ldg(pw);
                uint4 vw1 = __ldg(pw + 1);
                const uint16_t* hw0 = reinterpret_cast<const uint16_t*>(&vw0);
                const uint16_t* hw1 = reinterpret_cast<const uint16_t*>(&vw1);
                float2 dw[16];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    decode_2fp8(hw0[j], dw[j]);
                    decode_2fp8(hw1[j], dw[8 + j]);
                }
                for (int c = 0; c < n_c; ++c) {
                    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(am[c] + b * 32);
                    float bacc = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        float2 av = __bfloat1622float2(a2[j]);
                        bacc = fmaf(av.x, dw[j].x, bacc);
                        bacc = fmaf(av.y, dw[j].y, bacc);
                    }
                    acc[c] = fmaf(bacc, sc, acc[c]);
                }
            }

            for (int c = 0; c < n_c; ++c) {
                float r = warp_sum32(acc[c]);
                if (lane == 0) {
                    down_buf[(size_t)ms_v[c] * H + h] = r;
                }
            }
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
            const uint16_t* hw = reinterpret_cast<const uint16_t*>(&vw);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 fw;
                decode_2fp8(hw[j], fw);
                dst[c * 8 + j] = __float22bfloat162_rn(make_float2(fw.x * sc, fw.y * sc));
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
        torch::Tensor act_buf,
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
                reinterpret_cast<__nv_bfloat16*>(act_buf.data_ptr()),
                I, H, K_top, static_cast<float>(gate_cap), static_cast<float>(up_cap)
            );
        } else {
            mxfp8_up_act_kernel<false><<<g1, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf.data_ptr()),
                idx32.data_ptr<int32_t>(),
                reinterpret_cast<const uint8_t*>(w13.data_ptr()),
                reinterpret_cast<const uint8_t*>(w13_scale.data_ptr()),
                s13_rows, s13_div,
                reinterpret_cast<__nv_bfloat16*>(act_buf.data_ptr()),
                I, H, K_top, static_cast<float>(gate_cap), static_cast<float>(up_cap)
            );
        }
        dim3 g2((H + 3) / 4, M);
        mxfp8_down_reduce_kernel<<<g2, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(act_buf.data_ptr()),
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

    void mxfp8_moe_grouped_body(
        torch::Tensor x,
        torch::Tensor w13,
        torch::Tensor w13_scale,
        torch::Tensor w2,
        torch::Tensor w2_scale,
        torch::Tensor ex_cnt,
        torch::Tensor ex_tok,
        torch::Tensor ex_ms,
        torch::Tensor act_buf,
        torch::Tensor down_buf,
        double gate_cap,
        double up_cap,
        bool interleaved
    ) {
        int H = x.size(1);
        int E = w13.size(0);
        int I = w13.size(1) / 2;
        int CAP = ex_tok.size(1);
        auto x_bf = x.contiguous();
        int s13_rows = w13_scale.size(1);
        int s13_div = (s13_rows == 2 * I) ? 1 : 32;
        int s2_rows = w2_scale.size(1);
        int s2_div = (s2_rows == H) ? 1 : 32;
        auto stream = c10::cuda::getCurrentCUDAStream();

        dim3 g1((I + 3) / 4, E);
        if (interleaved) {
            mxfp8_up_act_grouped_kernel<true><<<g1, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf.data_ptr()),
                ex_cnt.data_ptr<int32_t>(), ex_tok.data_ptr<int32_t>(), ex_ms.data_ptr<int32_t>(),
                reinterpret_cast<const uint8_t*>(w13.data_ptr()),
                reinterpret_cast<const uint8_t*>(w13_scale.data_ptr()),
                s13_rows, s13_div,
                reinterpret_cast<__nv_bfloat16*>(act_buf.data_ptr()),
                I, H, CAP, static_cast<float>(gate_cap), static_cast<float>(up_cap)
            );
        } else {
            mxfp8_up_act_grouped_kernel<false><<<g1, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf.data_ptr()),
                ex_cnt.data_ptr<int32_t>(), ex_tok.data_ptr<int32_t>(), ex_ms.data_ptr<int32_t>(),
                reinterpret_cast<const uint8_t*>(w13.data_ptr()),
                reinterpret_cast<const uint8_t*>(w13_scale.data_ptr()),
                s13_rows, s13_div,
                reinterpret_cast<__nv_bfloat16*>(act_buf.data_ptr()),
                I, H, CAP, static_cast<float>(gate_cap), static_cast<float>(up_cap)
            );
        }

        dim3 g2((H + 3) / 4, E);
        mxfp8_down_grouped_kernel<<<g2, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(act_buf.data_ptr()),
            ex_cnt.data_ptr<int32_t>(), ex_ms.data_ptr<int32_t>(),
            reinterpret_cast<const uint8_t*>(w2.data_ptr()),
            reinterpret_cast<const uint8_t*>(w2_scale.data_ptr()),
            s2_rows, s2_div,
            down_buf.data_ptr<float>(),
            H, I, CAP
        );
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
        name="k_mxfp8_moe_sm121a_v7",
        cpp_sources=(
            "torch::Tensor mxfp8_moe_cuda(torch::Tensor x, torch::Tensor topk_idx, torch::Tensor topk_w, "
            "torch::Tensor w13, torch::Tensor w13_scale, torch::Tensor w2, torch::Tensor w2_scale, "
            "torch::Tensor act_buf, double gate_cap, double up_cap, bool interleaved);"
            "void mxfp8_moe_grouped_body(torch::Tensor x, torch::Tensor w13, torch::Tensor w13_scale, "
            "torch::Tensor w2, torch::Tensor w2_scale, torch::Tensor ex_cnt, torch::Tensor ex_tok, "
            "torch::Tensor ex_ms, torch::Tensor act_buf, torch::Tensor down_buf, "
            "double gate_cap, double up_cap, bool interleaved);"
            "void mxfp8_dequant_into(torch::Tensor w_ex, torch::Tensor scale_ex, torch::Tensor out_bf16);"
        ),
        cuda_sources=src,
        functions=["mxfp8_moe_cuda", "mxfp8_moe_grouped_body", "mxfp8_dequant_into"],
        extra_cuda_cflags=list(arch_flags("fn_seq_kernels")) + ["-O3", "--use_fast_math"],
    )


if HAVE_TRITON:

    @triton.jit
    def _ue8m0_to_bf16(sc_u8):
        bits = (sc_u8.to(tl.int32) << 23).to(tl.float32, bitcast=True)
        sc = tl.where(sc_u8 == 255, 0.0, tl.where(sc_u8 == 0, 5.877471754111438e-39, bits))
        return sc.to(tl.bfloat16)

    @triton.jit
    def _mxfp8_moe_w13_prefill_kernel(
        X_S, W13, S13, TILE_EX, TILE_M0, TILE_M1, ACT_S,
        I, K, s13_rows, stride_xs, stride_acts,
        S_ROW_DIV: tl.constexpr, gate_cap, up_cap,
        INTERLEAVED: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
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

        stride_we = (2 * I) * K
        stride_se = s13_rows * (K // 32)
        s_row = K // 32
        wg_base = W13 + ex * stride_we + row_g[:, None] * K
        wu_base = W13 + ex * stride_we + row_u[:, None] * K
        sg_base = S13 + ex * stride_se + (row_g // S_ROW_DIV)[:, None] * s_row
        su_base = S13 + ex * stride_se + (row_u // S_ROW_DIV)[:, None] * s_row
        x_base = X_S + rm_safe[:, None] * stride_xs

        acc_g = tl.zeros((BM, BN), dtype=tl.float32)
        acc_u = tl.zeros((BM, BN), dtype=tl.float32)
        k_offs = tl.arange(0, BK)
        s_offs = k_offs // 32
        for k0 in range(0, K, BK):
            x_tile = tl.load(x_base + k0 + k_offs[None, :], mask=m_mask, other=0.0)
            wg_tile = tl.load(wg_base + k0 + k_offs[None, :]).to(tl.bfloat16)
            sg_tile = _ue8m0_to_bf16(tl.load(sg_base + (k0 // 32) + s_offs[None, :]))
            acc_g = tl.dot(x_tile, tl.trans(wg_tile * sg_tile), acc=acc_g)

            wu_tile = tl.load(wu_base + k0 + k_offs[None, :]).to(tl.bfloat16)
            su_tile = _ue8m0_to_bf16(tl.load(su_base + (k0 // 32) + s_offs[None, :]))
            acc_u = tl.dot(x_tile, tl.trans(wu_tile * su_tile), acc=acc_u)

        gp = (2.0 * tl.sigmoid(2.0 * (acc_g / gate_cap)) - 1.0) * gate_cap if gate_cap > 0.0 else acc_g
        sig = tl.sigmoid(acc_g)
        up = (2.0 * tl.sigmoid(2.0 * (acc_u / up_cap)) - 1.0) * up_cap if up_cap > 0.0 else acc_u
        act = (gp * sig * up).to(tl.bfloat16)
        tl.store(ACT_S + rm[:, None] * stride_acts + rn[None, :], act, mask=m_mask & (rn[None, :] < I))

    @triton.jit
    def _mxfp8_moe_w2_prefill_kernel(
        ACT_S, WT_S, W2, S2, TILE_EX, TILE_M0, TILE_M1, DOWN_S,
        H, I, s2_rows, stride_acts, stride_downs,
        S_ROW_DIV: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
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
        stride_we = H * I
        stride_se = s2_rows * (I // 32)
        s_row = I // 32
        w_base = W2 + ex * stride_we + rn[:, None] * I
        s_base = S2 + ex * stride_se + (rn // S_ROW_DIV)[:, None] * s_row
        x_base = ACT_S + rm_safe[:, None] * stride_acts

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        k_offs = tl.arange(0, BK)
        s_offs = k_offs // 32
        for k0 in range(0, I, BK):
            x_tile = tl.load(x_base + k0 + k_offs[None, :], mask=m_mask, other=0.0)
            w_tile = tl.load(w_base + k0 + k_offs[None, :]).to(tl.bfloat16)
            s_tile = _ue8m0_to_bf16(tl.load(s_base + (k0 // 32) + s_offs[None, :]))
            acc = tl.dot(x_tile, tl.trans(w_tile * s_tile), acc=acc)

        wts = tl.load(WT_S + rm, mask=(rm < m1), other=0.0)
        tl.store(DOWN_S + rm[:, None] * stride_downs + rn[None, :], acc * wts[:, None], mask=m_mask & (rn[None, :] < H))


def _mxfp8_moe_prefill_triton(x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, bank,
                              gate_cap: float, up_cap: float) -> torch.Tensor:
    E = bank.E
    M, H = x.shape
    K_top = top_k_index.shape[1]
    I = bank.w13.shape[1] // 2
    dev = x.device
    BM = 64
    BK = 64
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

    s13_rows = int(bank.w13_scale.shape[1])
    s13_div = 1 if s13_rows == 2 * I else 32
    s2_rows = int(bank.w2_scale.shape[1])
    s2_div = 1 if s2_rows == H else 32

    act_s = torch.empty((N_pairs, I), dtype=torch.bfloat16, device=dev)
    BN1 = 32
    _mxfp8_moe_w13_prefill_kernel[(I // BN1, MAX_TILES)](
        x_sorted, bank.w13, bank.w13_scale, tile_ex, tile_m0, tile_m1, act_s,
        I, H, s13_rows, x_sorted.stride(0), act_s.stride(0),
        S_ROW_DIV=s13_div, gate_cap=float(gate_cap), up_cap=float(up_cap),
        INTERLEAVED=interleaved, BM=BM, BN=BN1, BK=BK, num_warps=4, num_stages=2,
    )

    down_s = torch.empty((N_pairs, H), dtype=torch.float32, device=dev)
    BN2 = 64
    _mxfp8_moe_w2_prefill_kernel[(H // BN2, MAX_TILES)](
        act_s, wt_sorted, bank.w2, bank.w2_scale, tile_ex, tile_m0, tile_m1, down_s,
        H, I, s2_rows, act_s.stride(0), down_s.stride(0),
        S_ROW_DIV=s2_div, BM=BM, BN=BN2, BK=BK, num_warps=4, num_stages=2,
    )
    from tools.k_nvfp4_moe import moe_prefill_gather_reduce_cuda
    inv_order = torch.empty((N_pairs,), dtype=torch.int32, device=dev)
    inv_order.scatter_(0, order, torch.arange(N_pairs, dtype=torch.int32, device=dev))
    return moe_prefill_gather_reduce_cuda(down_s, inv_order, flat_ex, M, E, K_top)


def _mxfp8_moe_prefill(x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, bank,
                       gate_cap: float, up_cap: float) -> torch.Tensor:
    M, H = x.shape
    I = bank.w13.shape[1] // 2
    if HAVE_TRITON and M > 64 and (H % 64) == 0 and (I % 64) == 0 and (I % 32) == 0 and (H % 64) == 0:
        from tools.k_sm121_mma import is_sm12x_cuda, mxfp8_moe_sm121_prefill
        if is_sm12x_cuda(x.device):
            return mxfp8_moe_sm121_prefill(x, top_k_index, top_k_weights, bank, gate_cap, up_cap)
        return _mxfp8_moe_prefill_triton(x, top_k_index, top_k_weights, bank, gate_cap, up_cap)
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
    """Graph-safe, row-invariant expert-grouped MXFP8 MoE for M<=64; fused SM121a/Triton Tensor-Core prefill for M>64."""
    if not x.is_cuda or x.dtype != torch.bfloat16 or (x.shape[1] % 32) != 0 or ((bank.w13.shape[1] // 2) % 32) != 0:
        return mxfp8_moe_reference(x, top_k_index, top_k_weights, bank, gate_cap=gate_cap, up_cap=up_cap)
    if x.shape[0] > 96:
        return _mxfp8_moe_prefill(x, top_k_index, top_k_weights, bank, gate_cap=gate_cap, up_cap=up_cap)
    M, H = x.shape
    I = bank.w13.shape[1] // 2
    K_top = top_k_index.shape[1]
    if bank.E > 512 or M * K_top == 0:
        return mxfp8_moe_reference(x, top_k_index, top_k_weights, bank, gate_cap=gate_cap, up_cap=up_cap)
    ext4 = _load_sm121a_ext()
    ext8 = _load_mxfp8_ext()
    ex_cnt, ex_tok, ex_ms, act_buf, down_buf = _decode_ws(x.device, bank.E, M * K_top, I, H)
    if (H % 128) == 0 and (I % 128) == 0:
        from tools.k_sm121_mma import is_sm12x_cuda, mxfp8_moe_sm121_decode
        if is_sm12x_cuda(x.device):
            return mxfp8_moe_sm121_decode(
                x, top_k_index, top_k_weights, bank,
                ex_cnt, ex_tok, ex_ms, act_buf, down_buf, gate_cap, up_cap,
            )
    if M == 1:
        return ext8.mxfp8_moe_cuda(
            x, top_k_index, top_k_weights,
            bank.w13, bank.w13_scale, bank.w2, bank.w2_scale, act_buf,
            float(gate_cap), float(up_cap), bool(getattr(bank, "interleaved", False)),
        )
    idx32 = top_k_index.contiguous() if top_k_index.dtype == torch.int32 else top_k_index.to(torch.int32).contiguous()
    tw32 = top_k_weights.contiguous() if top_k_weights.dtype == torch.float32 else top_k_weights.to(torch.float32).contiguous()
    out = torch.empty((M, H), dtype=x.dtype, device=x.device)
    ext4.build_expert_map_cuda(idx32, ex_cnt, ex_tok, ex_ms, bank.E, K_top, ex_tok.size(1))
    ext8.mxfp8_moe_grouped_body(
        x, bank.w13, bank.w13_scale, bank.w2, bank.w2_scale,
        ex_cnt, ex_tok, ex_ms, act_buf, down_buf,
        float(gate_cap), float(up_cap), bool(getattr(bank, "interleaved", False)),
    )
    ext4.moe_weighted_reduce_cuda(down_buf, idx32, tw32, out, bank.E)
    return out


__all__ = ["dequant_mxfp8_block32", "mxfp8_linear", "mxfp8_moe_forward", "mxfp8_moe_reference"]
