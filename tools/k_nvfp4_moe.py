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
    from torch.utils.cpp_extension import load_inline
    from tools.gpu import arch_flags

    src = r"""
    #include <torch/extension.h>
    #include <cuda_runtime.h>
    #include <cuda_fp16.h>
    #include <cuda_bf16.h>
    #include <cuda_fp8.h>
    #include <c10/cuda/CUDAStream.h>

    __device__ __forceinline__ float e2m1_decode(uint8_t code) {
        static const float lut[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        return lut[code & 0x0F];
    }

    __device__ __forceinline__ void decode_4bytes_e2m1(uint32_t word, float2* out4) {
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        uint32_t r0, r1, r2, r3;
        asm("{\n .reg .b8 b0, b1, b2, b3;\n mov.b32 {b0, b1, b2, b3}, %4;\n"
            " cvt.rn.f16x2.e2m1x2 %0, b0;\n cvt.rn.f16x2.e2m1x2 %1, b1;\n"
            " cvt.rn.f16x2.e2m1x2 %2, b2;\n cvt.rn.f16x2.e2m1x2 %3, b3;\n}"
            : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(word));
        out4[0] = __half22float2(*reinterpret_cast<const __half2*>(&r0));
        out4[1] = __half22float2(*reinterpret_cast<const __half2*>(&r1));
        out4[2] = __half22float2(*reinterpret_cast<const __half2*>(&r2));
        out4[3] = __half22float2(*reinterpret_cast<const __half2*>(&r3));
    #else
        const uint8_t* b = reinterpret_cast<const uint8_t*>(&word);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out4[j] = make_float2(e2m1_decode(b[j] & 0x0F), e2m1_decode((b[j] >> 4) & 0x0F));
        }
    #endif
    }

    __device__ __forceinline__ float decode_e4m3(uint8_t s) {
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        uint32_t r;
        unsigned short h = (unsigned short)s;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(h));
        return __half2float(*reinterpret_cast<const __half*>(&r));
    #else
        return __half2float(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)s, __NV_E4M3));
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
    __global__ void nvfp4_up_act_kernel(
        const __nv_bfloat16* __restrict__ x,          // [M, K]
        const int32_t* __restrict__ topk_idx,          // [M, K_top]
        const uint8_t* __restrict__ w13,               // [E, 2*I, K/2]
        const uint8_t* __restrict__ w13_scale,         // [E, 2*I, K/16]
        const float* __restrict__ w13_outer,           // [E] or [1]
        int w13_outer_stride,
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
        float outer = w13_outer[ex * w13_outer_stride];
        int row_g = INTERLEAVED ? (2 * i) : i;
        int row_u = INTERLEAVED ? (2 * i + 1) : (I + i);
        size_t w_stride = (size_t)2 * I * (K / 2);
        size_t s_stride = (size_t)2 * I * (K / 16);
        const uint8_t* wg = w13 + (size_t)ex * w_stride + (size_t)row_g * (K / 2);
        const uint8_t* wu = w13 + (size_t)ex * w_stride + (size_t)row_u * (K / 2);
        const uint8_t* sg = w13_scale + (size_t)ex * s_stride + (size_t)row_g * (K / 16);
        const uint8_t* su = w13_scale + (size_t)ex * s_stride + (size_t)row_u * (K / 16);
        const __nv_bfloat16* xm = x + (size_t)m * K;

        float acc_g = 0.0f;
        float acc_u = 0.0f;
        int ng = K / 16;
        for (int g = lane; g < ng; g += 32) {
            float gs_g = decode_e4m3(sg[g]);
            float gs_u = decode_e4m3(su[g]);
            uint2 pg = __ldg(reinterpret_cast<const uint2*>(wg + g * 8));
            uint2 pu = __ldg(reinterpret_cast<const uint2*>(wu + g * 8));
            float2 dg[8], du[8];
            decode_4bytes_e2m1(pg.x, dg);
            decode_4bytes_e2m1(pg.y, dg + 4);
            decode_4bytes_e2m1(pu.x, du);
            decode_4bytes_e2m1(pu.y, du + 4);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(xm + g * 16);
            float gacc = 0.0f;
            float uacc = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 xv = __bfloat1622float2(x2[j]);
                gacc = fmaf(xv.x, dg[j].x, gacc);
                gacc = fmaf(xv.y, dg[j].y, gacc);
                uacc = fmaf(xv.x, du[j].x, uacc);
                uacc = fmaf(xv.y, du[j].y, uacc);
            }
            acc_g = fmaf(gacc, gs_g, acc_g);
            acc_u = fmaf(uacc, gs_u, acc_u);
        }
        acc_g = warp_sum32(acc_g) * outer;
        acc_u = warp_sum32(acc_u) * outer;
        if (lane == 0) {
            float gp = (gate_cap > 0.0f) ? (tanhf(acc_g / gate_cap) * gate_cap) : acc_g;
            float sig = 1.0f / (1.0f + expf(-acc_g));
            float up = (up_cap > 0.0f) ? (tanhf(acc_u / up_cap) * up_cap) : acc_u;
            act_out[(size_t)ms * I + i] = __float2bfloat16(gp * sig * up);
        }
    }

    __global__ void nvfp4_down_reduce_kernel(
        const __nv_bfloat16* __restrict__ act_in,     // [M * K_top, I]
        const int32_t* __restrict__ topk_idx,          // [M, K_top]
        const float* __restrict__ topk_w,              // [M, K_top]
        const uint8_t* __restrict__ w2,                // [E, H, I/2]
        const uint8_t* __restrict__ w2_scale,          // [E, H, I/16]
        const float* __restrict__ w2_outer,            // [E] or [1]
        int w2_outer_stride,
        __nv_bfloat16* __restrict__ out,               // [M, H]
        int H, int I, int K_top
    ) {
        int warp_id = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        int h = (blockIdx.x * 4) + warp_id;
        int m = blockIdx.y;
        if (h >= H) return;

        float sum_h = 0.0f;
        int ng = I / 16;
        for (int k = 0; k < K_top; ++k) {
            int ms = m * K_top + k;
            int ex = topk_idx[ms];
            if (ex < 0) continue;
            float outer = w2_outer[ex * w2_outer_stride];
            const uint8_t* wp = w2 + ((size_t)ex * H + h) * (I / 2);
            const uint8_t* sp = w2_scale + ((size_t)ex * H + h) * (I / 16);
            const __nv_bfloat16* am = act_in + (size_t)ms * I;

            float acc = 0.0f;
            for (int g = lane; g < ng; g += 32) {
                float gs = decode_e4m3(sp[g]);
                uint2 pw = __ldg(reinterpret_cast<const uint2*>(wp + g * 8));
                float2 dw[8];
                decode_4bytes_e2m1(pw.x, dw);
                decode_4bytes_e2m1(pw.y, dw + 4);
                const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(am + g * 16);
                float gacc = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float2 av = __bfloat1622float2(a2[j]);
                    gacc = fmaf(av.x, dw[j].x, gacc);
                    gacc = fmaf(av.y, dw[j].y, gacc);
                }
                acc = fmaf(gacc, gs, acc);
            }
            acc = warp_sum32(acc) * outer;
            if (lane == 0) {
                sum_h = fmaf(acc, topk_w[ms], sum_h);
            }
        }
        if (lane == 0) {
            out[(size_t)m * H + h] = __float2bfloat16(sum_h);
        }
    }

    __global__ void build_expert_map_kernel(
        const int32_t* __restrict__ topk_idx,   // [M * K_top]
        int32_t* __restrict__ ex_cnt,           // [E]
        int32_t* __restrict__ ex_tok,           // [E * CAP]
        int32_t* __restrict__ ex_ms,            // [E * CAP]
        int E, int M_Ktop, int K_top, int CAP
    ) {
        __shared__ int32_t sh_cnt[512];
        int tid = threadIdx.x;
        for (int e = tid; e < E; e += blockDim.x) {
            sh_cnt[e] = 0;
        }
        __syncthreads();
        for (int ms = tid; ms < M_Ktop; ms += blockDim.x) {
            int ex = topk_idx[ms];
            if (ex >= 0 && ex < E) {
                int pos = atomicAdd(&sh_cnt[ex], 1);
                if (pos < CAP) {
                    size_t dst = (size_t)ex * CAP + pos;
                    ex_tok[dst] = ms / K_top;
                    ex_ms[dst] = ms;
                }
            }
        }
        __syncthreads();
        for (int e = tid; e < E; e += blockDim.x) {
            int c = sh_cnt[e];
            ex_cnt[e] = (c < CAP) ? c : CAP;
        }
    }

    template <bool INTERLEAVED>
    __global__ void nvfp4_up_act_grouped_kernel(
        const __nv_bfloat16* __restrict__ x,          // [M, K]
        const int32_t* __restrict__ ex_cnt,            // [E]
        const int32_t* __restrict__ ex_tok,            // [E, CAP]
        const int32_t* __restrict__ ex_ms,             // [E, CAP]
        const uint8_t* __restrict__ w13,               // [E, 2*I, K/2]
        const uint8_t* __restrict__ w13_scale,         // [E, 2*I, K/16]
        const float* __restrict__ w13_outer,           // [E] or [1]
        int w13_outer_stride,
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

        float outer = w13_outer[ex * w13_outer_stride];
        int row_g = INTERLEAVED ? (2 * i) : i;
        int row_u = INTERLEAVED ? (2 * i + 1) : (I + i);
        size_t w_stride = (size_t)2 * I * (K / 2);
        size_t s_stride = (size_t)2 * I * (K / 16);
        const uint8_t* wg = w13 + (size_t)ex * w_stride + (size_t)row_g * (K / 2);
        const uint8_t* wu = w13 + (size_t)ex * w_stride + (size_t)row_u * (K / 2);
        const uint8_t* sg = w13_scale + (size_t)ex * s_stride + (size_t)row_g * (K / 16);
        const uint8_t* su = w13_scale + (size_t)ex * s_stride + (size_t)row_u * (K / 16);

        int ng = K / 16;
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

            for (int g = lane; g < ng; g += 32) {
                float gs_g = decode_e4m3(sg[g]);
                float gs_u = decode_e4m3(su[g]);
                uint2 pg = __ldg(reinterpret_cast<const uint2*>(wg + g * 8));
                uint2 pu = __ldg(reinterpret_cast<const uint2*>(wu + g * 8));
                float2 dg[8], du[8];
                decode_4bytes_e2m1(pg.x, dg);
                decode_4bytes_e2m1(pg.y, dg + 4);
                decode_4bytes_e2m1(pu.x, du);
                decode_4bytes_e2m1(pu.y, du + 4);

                for (int c = 0; c < n_c; ++c) {
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(xm[c] + g * 16);
                    float gacc = 0.0f;
                    float uacc = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float2 xv = __bfloat1622float2(x2[j]);
                        gacc = fmaf(xv.x, dg[j].x, gacc);
                        gacc = fmaf(xv.y, dg[j].y, gacc);
                        uacc = fmaf(xv.x, du[j].x, uacc);
                        uacc = fmaf(xv.y, du[j].y, uacc);
                    }
                    acc_g[c] = fmaf(gacc, gs_g, acc_g[c]);
                    acc_u[c] = fmaf(uacc, gs_u, acc_u[c]);
                }
            }

            for (int c = 0; c < n_c; ++c) {
                float rg = warp_sum32(acc_g[c]) * outer;
                float ru = warp_sum32(acc_u[c]) * outer;
                if (lane == 0) {
                    float gp = (gate_cap > 0.0f) ? (tanhf(rg / gate_cap) * gate_cap) : rg;
                    float sig = 1.0f / (1.0f + expf(-rg));
                    float up = (up_cap > 0.0f) ? (tanhf(ru / up_cap) * up_cap) : ru;
                    act_out[(size_t)ms_v[c] * I + i] = __float2bfloat16(gp * sig * up);
                }
            }
        }
    }

    __global__ void nvfp4_down_grouped_kernel(
        const __nv_bfloat16* __restrict__ act_in,     // [M * K_top, I]
        const int32_t* __restrict__ ex_cnt,            // [E]
        const int32_t* __restrict__ ex_ms,             // [E, CAP]
        const uint8_t* __restrict__ w2,                // [E, H, I/2]
        const uint8_t* __restrict__ w2_scale,          // [E, H, I/16]
        const float* __restrict__ w2_outer,            // [E] or [1]
        int w2_outer_stride,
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

        float outer = w2_outer[ex * w2_outer_stride];
        const uint8_t* wp = w2 + ((size_t)ex * H + h) * (I / 2);
        const uint8_t* sp = w2_scale + ((size_t)ex * H + h) * (I / 16);
        int ng = I / 16;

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
            for (int g = lane; g < ng; g += 32) {
                float gs = decode_e4m3(sp[g]);
                uint2 pw = __ldg(reinterpret_cast<const uint2*>(wp + g * 8));
                float2 dw[8];
                decode_4bytes_e2m1(pw.x, dw);
                decode_4bytes_e2m1(pw.y, dw + 4);

                for (int c = 0; c < n_c; ++c) {
                    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(am[c] + g * 16);
                    float gacc = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float2 av = __bfloat1622float2(a2[j]);
                        gacc = fmaf(av.x, dw[j].x, gacc);
                        gacc = fmaf(av.y, dw[j].y, gacc);
                    }
                    acc[c] = fmaf(gacc, gs, acc[c]);
                }
            }

            for (int c = 0; c < n_c; ++c) {
                float r = warp_sum32(acc[c]) * outer;
                if (lane == 0) {
                    down_buf[(size_t)ms_v[c] * H + h] = r;
                }
            }
        }
    }

    __global__ void moe_weighted_reduce_kernel(
        const float* __restrict__ down_buf,      // [M * K_top, H]
        const int32_t* __restrict__ topk_idx,    // [M, K_top]
        const float* __restrict__ topk_w,        // [M, K_top]
        __nv_bfloat16* __restrict__ out,         // [M, H]
        int H, int E, int K_top
    ) {
        int h = blockIdx.x * blockDim.x + threadIdx.x;
        int m = blockIdx.y;
        if (h >= H) return;
        float sum_h = 0.0f;
        for (int k = 0; k < K_top; ++k) {
            int ms = m * K_top + k;
            int ex = topk_idx[ms];
            if (ex >= 0 && ex < E) {
                sum_h = fmaf(down_buf[(size_t)ms * H + h], topk_w[ms], sum_h);
            }
        }
        out[(size_t)m * H + h] = __float2bfloat16(sum_h);
    }

    __global__ void nvfp4_dequant_expert_kernel(
        const uint8_t* __restrict__ w,         // [N, K/2]
        const uint8_t* __restrict__ scale,     // [N, K/16]
        const float* __restrict__ outer_ptr,   // [E] or [1]
        int outer_idx,
        __nv_bfloat16* __restrict__ out,       // [N, K]
        int N, int ng
    ) {
        size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        size_t total = (size_t)N * ng;
        if (idx >= total) return;
        float sc = decode_e4m3(scale[idx]) * outer_ptr[outer_idx];
        uint2 pv = *reinterpret_cast<const uint2*>(w + idx * 8);
        float2 dv[8];
        decode_4bytes_e2m1(pv.x, dv);
        decode_4bytes_e2m1(pv.y, dv + 4);
        __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(out + idx * 16);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dst[j] = __float22bfloat162_rn(make_float2(dv[j].x * sc, dv[j].y * sc));
        }
    }

    template <bool INTERLEAVED>
    __global__ void softcapped_swiglu_kernel(
        const __nv_bfloat16* __restrict__ gu,  // [M, 2*I]
        __nv_bfloat16* __restrict__ act,       // [M, I]
        int M, int I, float gate_cap, float up_cap
    ) {
        size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        size_t total = (size_t)M * I;
        if (idx >= total) return;
        int m = (int)(idx / I);
        int i = (int)(idx - (size_t)m * I);
        const __nv_bfloat16* row = gu + (size_t)m * (2 * I);
        float gf = __bfloat162float(INTERLEAVED ? row[2 * i] : row[i]);
        float uf = __bfloat162float(INTERLEAVED ? row[2 * i + 1] : row[I + i]);
        float gp = (gate_cap > 0.0f) ? (tanhf(gf / gate_cap) * gate_cap) : gf;
        float sig = 1.0f / (1.0f + expf(-gf));
        float up = (up_cap > 0.0f) ? (tanhf(uf / up_cap) * up_cap) : uf;
        act[idx] = __float2bfloat16(gp * sig * up);
    }

    void build_expert_map_cuda(
        torch::Tensor topk_idx,
        torch::Tensor ex_cnt,
        torch::Tensor ex_tok,
        torch::Tensor ex_ms,
        int64_t E,
        int64_t K_top,
        int64_t CAP
    ) {
        int M_Ktop = topk_idx.numel();
        auto stream = c10::cuda::getCurrentCUDAStream();
        build_expert_map_kernel<<<1, 128, 0, stream>>>(
            topk_idx.data_ptr<int32_t>(),
            ex_cnt.data_ptr<int32_t>(),
            ex_tok.data_ptr<int32_t>(),
            ex_ms.data_ptr<int32_t>(),
            (int)E, M_Ktop, (int)K_top, (int)CAP
        );
    }

    torch::Tensor nvfp4_moe_cuda(
        torch::Tensor x,
        torch::Tensor topk_idx,
        torch::Tensor topk_w,
        torch::Tensor w13,
        torch::Tensor w13_scale,
        torch::Tensor w13_outer,
        torch::Tensor w2,
        torch::Tensor w2_scale,
        torch::Tensor w2_outer,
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
        auto o13 = (w13_outer.dtype() == torch::kFloat32) ? w13_outer.contiguous().view({-1}) : w13_outer.to(torch::kFloat32).contiguous().view({-1});
        auto o2 = (w2_outer.dtype() == torch::kFloat32) ? w2_outer.contiguous().view({-1}) : w2_outer.to(torch::kFloat32).contiguous().view({-1});
        int o13_stride = (o13.numel() > 1) ? 1 : 0;
        int o2_stride = (o2.numel() > 1) ? 1 : 0;
        auto out = torch::empty({M, H}, x.options());
        auto stream = c10::cuda::getCurrentCUDAStream();

        dim3 g1((I + 3) / 4, M * K_top);
        if (interleaved) {
            nvfp4_up_act_kernel<true><<<g1, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf.data_ptr()),
                idx32.data_ptr<int32_t>(),
                w13.data_ptr<uint8_t>(),
                reinterpret_cast<const uint8_t*>(w13_scale.data_ptr()),
                o13.data_ptr<float>(), o13_stride,
                reinterpret_cast<__nv_bfloat16*>(act_buf.data_ptr()),
                I, H, K_top, static_cast<float>(gate_cap), static_cast<float>(up_cap)
            );
        } else {
            nvfp4_up_act_kernel<false><<<g1, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf.data_ptr()),
                idx32.data_ptr<int32_t>(),
                w13.data_ptr<uint8_t>(),
                reinterpret_cast<const uint8_t*>(w13_scale.data_ptr()),
                o13.data_ptr<float>(), o13_stride,
                reinterpret_cast<__nv_bfloat16*>(act_buf.data_ptr()),
                I, H, K_top, static_cast<float>(gate_cap), static_cast<float>(up_cap)
            );
        }
        dim3 g2((H + 3) / 4, M);
        nvfp4_down_reduce_kernel<<<g2, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(act_buf.data_ptr()),
            idx32.data_ptr<int32_t>(),
            tw32.data_ptr<float>(),
            w2.data_ptr<uint8_t>(),
            reinterpret_cast<const uint8_t*>(w2_scale.data_ptr()),
            o2.data_ptr<float>(), o2_stride,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            H, I, K_top
        );
        return out;
    }

    torch::Tensor nvfp4_moe_grouped_cuda(
        torch::Tensor x,
        torch::Tensor topk_idx,
        torch::Tensor topk_w,
        torch::Tensor w13,
        torch::Tensor w13_scale,
        torch::Tensor w13_outer,
        torch::Tensor w2,
        torch::Tensor w2_scale,
        torch::Tensor w2_outer,
        torch::Tensor ex_cnt,
        torch::Tensor ex_tok,
        torch::Tensor ex_ms,
        torch::Tensor act_buf,
        torch::Tensor down_buf,
        double gate_cap,
        double up_cap,
        bool interleaved
    ) {
        int M = x.size(0);
        int H = x.size(1);
        int E = w13.size(0);
        int K_top = topk_idx.size(1);
        int I = w13.size(1) / 2;
        int CAP = ex_tok.size(1);
        if (M == 0) return torch::empty({0, H}, x.options());

        auto idx32 = (topk_idx.dtype() == torch::kInt32) ? topk_idx.contiguous() : topk_idx.to(torch::kInt32).contiguous();
        auto tw32 = (topk_w.dtype() == torch::kFloat32) ? topk_w.contiguous() : topk_w.to(torch::kFloat32).contiguous();
        auto x_bf = x.contiguous();
        auto o13 = (w13_outer.dtype() == torch::kFloat32) ? w13_outer.contiguous().view({-1}) : w13_outer.to(torch::kFloat32).contiguous().view({-1});
        auto o2 = (w2_outer.dtype() == torch::kFloat32) ? w2_outer.contiguous().view({-1}) : w2_outer.to(torch::kFloat32).contiguous().view({-1});
        int o13_stride = (o13.numel() > 1) ? 1 : 0;
        int o2_stride = (o2.numel() > 1) ? 1 : 0;

        auto out = torch::empty({M, H}, x.options());
        auto stream = c10::cuda::getCurrentCUDAStream();

        build_expert_map_kernel<<<1, 128, 0, stream>>>(
            idx32.data_ptr<int32_t>(),
            ex_cnt.data_ptr<int32_t>(),
            ex_tok.data_ptr<int32_t>(),
            ex_ms.data_ptr<int32_t>(),
            E, M * K_top, K_top, CAP
        );

        dim3 g1((I + 3) / 4, E);
        if (interleaved) {
            nvfp4_up_act_grouped_kernel<true><<<g1, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf.data_ptr()),
                ex_cnt.data_ptr<int32_t>(), ex_tok.data_ptr<int32_t>(), ex_ms.data_ptr<int32_t>(),
                w13.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(w13_scale.data_ptr()),
                o13.data_ptr<float>(), o13_stride,
                reinterpret_cast<__nv_bfloat16*>(act_buf.data_ptr()),
                I, H, CAP, static_cast<float>(gate_cap), static_cast<float>(up_cap)
            );
        } else {
            nvfp4_up_act_grouped_kernel<false><<<g1, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf.data_ptr()),
                ex_cnt.data_ptr<int32_t>(), ex_tok.data_ptr<int32_t>(), ex_ms.data_ptr<int32_t>(),
                w13.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(w13_scale.data_ptr()),
                o13.data_ptr<float>(), o13_stride,
                reinterpret_cast<__nv_bfloat16*>(act_buf.data_ptr()),
                I, H, CAP, static_cast<float>(gate_cap), static_cast<float>(up_cap)
            );
        }

        dim3 g2((H + 3) / 4, E);
        nvfp4_down_grouped_kernel<<<g2, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(act_buf.data_ptr()),
            ex_cnt.data_ptr<int32_t>(), ex_ms.data_ptr<int32_t>(),
            w2.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(w2_scale.data_ptr()),
            o2.data_ptr<float>(), o2_stride,
            down_buf.data_ptr<float>(),
            H, I, CAP
        );

        dim3 g3((H + 255) / 256, M);
        moe_weighted_reduce_kernel<<<g3, 256, 0, stream>>>(
            down_buf.data_ptr<float>(),
            idx32.data_ptr<int32_t>(),
            tw32.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            H, E, K_top
        );
        return out;
    }

    void moe_weighted_reduce_cuda(
        torch::Tensor down_buf,
        torch::Tensor topk_idx,
        torch::Tensor topk_w,
        torch::Tensor out,
        int64_t E
    ) {
        int M = out.size(0);
        int H = out.size(1);
        int K_top = topk_idx.size(1);
        auto stream = c10::cuda::getCurrentCUDAStream();
        dim3 g3((H + 255) / 256, M);
        moe_weighted_reduce_kernel<<<g3, 256, 0, stream>>>(
            down_buf.data_ptr<float>(),
            topk_idx.data_ptr<int32_t>(),
            topk_w.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            H, (int)E, K_top
        );
    }

    void nvfp4_dequant_into(
        torch::Tensor w_ex,
        torch::Tensor scale_ex,
        torch::Tensor outer_vec,
        int64_t ex,
        torch::Tensor out_bf16
    ) {
        int N = w_ex.size(0);
        int K = out_bf16.size(1);
        int ng = K / 16;
        auto o32 = (outer_vec.dtype() == torch::kFloat32) ? outer_vec.contiguous().view({-1}) : outer_vec.to(torch::kFloat32).contiguous().view({-1});
        int outer_idx = (o32.numel() > 1) ? (int)ex : 0;
        size_t total = (size_t)N * ng;
        int th = 256;
        int bl = (int)((total + th - 1) / th);
        auto stream = c10::cuda::getCurrentCUDAStream();
        nvfp4_dequant_expert_kernel<<<bl, th, 0, stream>>>(
            w_ex.data_ptr<uint8_t>(),
            reinterpret_cast<const uint8_t*>(scale_ex.data_ptr()),
            o32.data_ptr<float>(),
            outer_idx,
            reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr()),
            N, ng
        );
    }

    torch::Tensor nvfp4_swiglu_bf16(
        torch::Tensor gu,
        double gate_cap,
        double up_cap,
        bool interleaved
    ) {
        int M = gu.size(0);
        int I = gu.size(1) / 2;
        auto act = torch::empty({M, I}, gu.options());
        if (M == 0) return act;
        auto gc = gu.contiguous();
        size_t total = (size_t)M * I;
        int th = 256;
        int bl = (int)((total + th - 1) / th);
        auto stream = c10::cuda::getCurrentCUDAStream();
        if (interleaved) {
            softcapped_swiglu_kernel<true><<<bl, th, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gc.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(act.data_ptr()),
                M, I, static_cast<float>(gate_cap), static_cast<float>(up_cap)
            );
        } else {
            softcapped_swiglu_kernel<false><<<bl, th, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gc.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(act.data_ptr()),
                M, I, static_cast<float>(gate_cap), static_cast<float>(up_cap)
            );
        }
        return act;
    }

    __global__ void cs_prune_pass1_kernel(
        const float* __restrict__ s0,
        const float* __restrict__ fold_w,
        const float* __restrict__ row_norm,
        const float* __restrict__ u,
        const float* __restrict__ seed_val,
        const float* __restrict__ u_norm,
        float* __restrict__ blk_val,
        int64_t* __restrict__ blk_id,
        int V, int R, int s_fw
    ) {
        int v = blockIdx.x * blockDim.x + threadIdx.x;
        float sv = seed_val[0] - 1e-4f;
        float un = u_norm[0];
        float my_val = -1e38f;
        int64_t my_id = 0;
        if (v < V) {
            float s0v = s0[v];
            if (s0v + row_norm[v] * un >= sv) {
                const float* fw = fold_w + (size_t)v * s_fw;
                float dot = 0.0f;
                for (int r = 0; r < R; ++r) {
                    dot = fmaf(fw[r], u[r], dot);
                }
                my_val = s0v + dot;
                my_id = (int64_t)v;
            }
        }
        int lane = threadIdx.x & 31;
        int warp = threadIdx.x >> 5;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, my_val, off);
            int64_t oi = __shfl_xor_sync(0xFFFFFFFFu, my_id, off);
            if (ov > my_val) { my_val = ov; my_id = oi; }
        }
        __shared__ float sh_v[8];
        __shared__ int64_t sh_i[8];
        if (lane == 0) { sh_v[warp] = my_val; sh_i[warp] = my_id; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float bv = sh_v[0];
            int64_t bi = sh_i[0];
            for (int w = 1; w < 8; ++w) {
                if (sh_v[w] > bv) { bv = sh_v[w]; bi = sh_i[w]; }
            }
            blk_val[blockIdx.x] = bv;
            blk_id[blockIdx.x] = bi;
        }
    }

    __global__ void cs_prune_pass2_kernel(
        const float* __restrict__ blk_val,
        const int64_t* __restrict__ blk_id,
        const int64_t* __restrict__ seed_id,
        const float* __restrict__ seed_val,
        int n_blk,
        int64_t* __restrict__ out_id,
        float* __restrict__ out_val
    ) {
        float bv = (threadIdx.x == 0) ? seed_val[0] : -1e38f;
        int64_t bi = (threadIdx.x == 0) ? seed_id[0] : 0;
        for (int k = threadIdx.x; k < n_blk; k += blockDim.x) {
            float v = blk_val[k];
            if (v > bv) { bv = v; bi = blk_id[k]; }
        }
        int lane = threadIdx.x & 31;
        int warp = threadIdx.x >> 5;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int64_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv) { bv = ov; bi = oi; }
        }
        __shared__ float sh_v[8];
        __shared__ int64_t sh_i[8];
        if (lane == 0) { sh_v[warp] = bv; sh_i[warp] = bi; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float best_v = sh_v[0];
            int64_t best_i = sh_i[0];
            for (int w = 1; w < 8; ++w) {
                if (sh_v[w] > best_v) { best_v = sh_v[w]; best_i = sh_i[w]; }
            }
            out_val[0] = best_v;
            out_id[0] = best_i;
        }
    }

    std::vector<torch::Tensor> cs_prune_top1_cuda(
        torch::Tensor s0,
        torch::Tensor fold_w,
        torch::Tensor row_norm,
        torch::Tensor u,
        torch::Tensor seed_id,
        torch::Tensor seed_val,
        torch::Tensor u_norm,
        torch::Tensor blk_val,
        torch::Tensor blk_id
    ) {
        int V = fold_w.size(0);
        int R = fold_w.size(1);
        int n_blk = (V + 255) / 256;
        auto out_id = torch::empty({}, seed_id.options());
        auto out_val = torch::empty({}, seed_val.options());
        auto stream = c10::cuda::getCurrentCUDAStream();
        cs_prune_pass1_kernel<<<n_blk, 256, 0, stream>>>(
            s0.data_ptr<float>(), fold_w.data_ptr<float>(), row_norm.data_ptr<float>(),
            u.data_ptr<float>(), seed_val.data_ptr<float>(), u_norm.data_ptr<float>(),
            blk_val.data_ptr<float>(), blk_id.data_ptr<int64_t>(),
            V, R, (int)fold_w.stride(0)
        );
        cs_prune_pass2_kernel<<<1, 256, 0, stream>>>(
            blk_val.data_ptr<float>(), blk_id.data_ptr<int64_t>(),
            seed_id.data_ptr<int64_t>(), seed_val.data_ptr<float>(),
            n_blk, out_id.data_ptr<int64_t>(), out_val.data_ptr<float>()
        );
        return {out_id, out_val};
    }

    // -------------------------------------------------------------------------
    // Row-invariant BF16 small-M GEMV/GEMM (M <= 32, M=1 == M=2..32 bitwise)
    // -------------------------------------------------------------------------
    template <int MR_T, bool OUT_F32>
    __global__ void bf16_linear_rows_kernel(
        const __nv_bfloat16* __restrict__ x,   // [M, K]
        const __nv_bfloat16* __restrict__ w,   // [N, K]
        void* __restrict__ out,                // [M, N]
        int M, int N, int K
    ) {
        int warps = blockDim.x >> 5;
        int warp_id = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        int n = blockIdx.x * warps + warp_id;
        if (n >= N) return;

        int m0 = blockIdx.y * MR_T;
        int m_cnt = M - m0;
        if (m_cnt > MR_T) m_cnt = MR_T;
        if (m_cnt <= 0) return;

        const __nv_bfloat16* wn = w + (size_t)n * K;
        const __nv_bfloat16* xp[MR_T];
        #pragma unroll
        for (int r = 0; r < MR_T; ++r) {
            xp[r] = (r < m_cnt) ? (x + (size_t)(m0 + r) * K) : nullptr;
        }
        float acc[MR_T];
        #pragma unroll
        for (int r = 0; r < MR_T; ++r) acc[r] = 0.0f;

        int k_vecs = K >> 3;
        const uint4* wv_ptr = reinterpret_cast<const uint4*>(wn);
        for (int kv = lane; kv < k_vecs; kv += 32) {
            uint4 wv = __ldg(wv_ptr + kv);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 wf[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(w2[j]);

            #pragma unroll
            for (int r = 0; r < MR_T; ++r) {
                if (r < m_cnt) {
                    uint4 xv = reinterpret_cast<const uint4*>(xp[r])[kv];
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 xf = __bfloat1622float2(x2[j]);
                        acc[r] = fmaf(xf.x, wf[j].x, acc[r]);
                        acc[r] = fmaf(xf.y, wf[j].y, acc[r]);
                    }
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < MR_T; ++r) {
            if (r < m_cnt) {
                float s = warp_sum32(acc[r]);
                if (lane == 0) {
                    size_t idx = (size_t)(m0 + r) * N + n;
                    if (OUT_F32) {
                        reinterpret_cast<float*>(out)[idx] = s;
                    } else {
                        reinterpret_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16(s);
                    }
                }
            }
        }
    }

    torch::Tensor bf16_linear_rows_cuda(
        torch::Tensor x,
        torch::Tensor w,
        torch::Tensor out,
        bool out_f32
    ) {
        int M = x.size(0);
        int K = x.size(1);
        int N = w.size(0);
        if (M == 0 || N == 0) return out;
        auto xc = x.is_contiguous() ? x : x.contiguous();
        auto wc = w.is_contiguous() ? w : w.contiguous();
        int warps = (N <= 128) ? 1 : ((N <= 1024) ? 2 : ((N <= 4096) ? 4 : 8));
        int mr = (M == 1) ? 1 : ((M <= 4) ? 4 : 8);
        dim3 grid((N + warps - 1) / warps, (M + mr - 1) / mr);
        int threads = warps * 32;
        auto stream = c10::cuda::getCurrentCUDAStream();
        const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr());
        const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr());
        void* op = out.data_ptr();
        if (mr == 1) {
            if (out_f32) bf16_linear_rows_kernel<1, true><<<grid, threads, 0, stream>>>(xp, wp, op, M, N, K);
            else         bf16_linear_rows_kernel<1, false><<<grid, threads, 0, stream>>>(xp, wp, op, M, N, K);
        } else if (mr == 4) {
            if (out_f32) bf16_linear_rows_kernel<4, true><<<grid, threads, 0, stream>>>(xp, wp, op, M, N, K);
            else         bf16_linear_rows_kernel<4, false><<<grid, threads, 0, stream>>>(xp, wp, op, M, N, K);
        } else {
            if (out_f32) bf16_linear_rows_kernel<8, true><<<grid, threads, 0, stream>>>(xp, wp, op, M, N, K);
            else         bf16_linear_rows_kernel<8, false><<<grid, threads, 0, stream>>>(xp, wp, op, M, N, K);
        }
        return out;
    }

    // -------------------------------------------------------------------------
    // Zero-stack Block AttnRes + Fused Message Gate / RMSNorm / Residual / Gate
    // -------------------------------------------------------------------------
    struct AttnResInputs {
        const void* ptr[12];
        int64_t row_stride[12];
    };

    __device__ __forceinline__ float block_sum256(float v, float* sh) {
        int lane = threadIdx.x & 31;
        int warp = threadIdx.x >> 5;
        v = warp_sum32(v);
        if (lane == 0) sh[warp] = v;
        __syncthreads();
        float x = (lane < 8) ? sh[lane] : 0.0f;
        float tot = warp_sum32(x);
        __syncthreads();
        return tot;
    }

    template <int Q_CNT, int MAX_E, bool NORM_VALS, bool HAS_NW, bool OUT_BF16>
    __global__ void attn_res_blocks_kernel(
        AttnResInputs inputs,
        uint32_t fp32_mask,
        int B,
        const float* __restrict__ q_ptr,
        int64_t q_stride,
        const void* __restrict__ nw0,
        const void* __restrict__ nw1,
        const void* __restrict__ nw2,
        uint32_t nw_fp32_mask,
        void* __restrict__ out0,
        void* __restrict__ out1,
        void* __restrict__ out2,
        int H, float inv_sqrt_H, float eps
    ) {
        int m = blockIdx.x;
        int tid = threadIdx.x;
        __shared__ float sh[8];

        int n_el = (H - tid + 255) >> 8;
        if (n_el < 0) n_el = 0;

        float q_reg[Q_CNT][MAX_E];
        float acc[Q_CNT][MAX_E];
        float m_i[Q_CNT];
        float l_i[Q_CNT];

        #pragma unroll
        for (int q = 0; q < Q_CNT; ++q) {
            m_i[q] = -1e38f;
            l_i[q] = 0.0f;
            const float* qp = q_ptr + q * q_stride;
            #pragma unroll
            for (int e = 0; e < MAX_E; ++e) {
                int d = tid + e * 256;
                q_reg[q][e] = (d < H) ? qp[d] : 0.0f;
                acc[q][e] = 0.0f;
            }
        }

        for (int b = 0; b < B; ++b) {
            bool is_f32 = ((fp32_mask >> b) & 1u) != 0;
            float v_reg[MAX_E];
            float ss = 0.0f;
            if (is_f32) {
                const float* row = reinterpret_cast<const float*>(inputs.ptr[b]) + (size_t)m * inputs.row_stride[b];
                #pragma unroll
                for (int e = 0; e < MAX_E; ++e) {
                    int d = tid + e * 256;
                    float val = (d < H) ? row[d] : 0.0f;
                    v_reg[e] = val;
                    ss = fmaf(val, val, ss);
                }
            } else {
                const __nv_bfloat16* row = reinterpret_cast<const __nv_bfloat16*>(inputs.ptr[b]) + (size_t)m * inputs.row_stride[b];
                #pragma unroll
                for (int e = 0; e < MAX_E; ++e) {
                    int d = tid + e * 256;
                    float val = (d < H) ? __bfloat162float(row[d]) : 0.0f;
                    v_reg[e] = val;
                    ss = fmaf(val, val, ss);
                }
            }

            if (NORM_VALS) {
                float r = rsqrtf(block_sum256(ss, sh) / (float)H + eps);
                #pragma unroll
                for (int e = 0; e < MAX_E; ++e) v_reg[e] *= r;
            }

            #pragma unroll
            for (int q = 0; q < Q_CNT; ++q) {
                float dot = 0.0f;
                #pragma unroll
                for (int e = 0; e < MAX_E; ++e) dot = fmaf(v_reg[e], q_reg[q][e], dot);
                float sb = block_sum256(dot, sh) * inv_sqrt_H;
                float m_new = (b > 0) ? fmaxf(m_i[q], sb) : sb;
                float alpha = (b > 0) ? expf(m_i[q] - m_new) : 0.0f;
                float wb = expf(sb - m_new);
                l_i[q] = l_i[q] * alpha + wb;
                m_i[q] = m_new;
                #pragma unroll
                for (int e = 0; e < MAX_E; ++e) {
                    acc[q][e] = fmaf(acc[q][e], alpha, wb * v_reg[e]);
                }
            }
        }

        const void* nws[3] = {nw0, nw1, nw2};
        void* outs[3] = {out0, out1, out2};
        #pragma unroll
        for (int q = 0; q < Q_CNT; ++q) {
            float inv_l = 1.0f / l_i[q];
            float ss_out = 0.0f;
            #pragma unroll
            for (int e = 0; e < MAX_E; ++e) {
                acc[q][e] *= inv_l;
                if (HAS_NW) ss_out = fmaf(acc[q][e], acc[q][e], ss_out);
            }
            float r_out = HAS_NW ? rsqrtf(block_sum256(ss_out, sh) / (float)H + eps) : 1.0f;
            bool nw_f32 = ((nw_fp32_mask >> q) & 1u) != 0;
            const void* nw_q = nws[q];
            void* out_q = outs[q];
            #pragma unroll
            for (int e = 0; e < MAX_E; ++e) {
                int d = tid + e * 256;
                if (d < H) {
                    float val = acc[q][e];
                    if (HAS_NW) {
                        float wv = (nw_q != nullptr)
                            ? (nw_f32 ? reinterpret_cast<const float*>(nw_q)[d]
                                      : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(nw_q)[d]))
                            : 1.0f;
                        val = val * r_out * wv;
                    }
                    size_t dst = (size_t)m * H + d;
                    if (OUT_BF16) reinterpret_cast<__nv_bfloat16*>(out_q)[dst] = __float2bfloat16(val);
                    else          reinterpret_cast<float*>(out_q)[dst] = val;
                }
            }
        }
    }

    std::vector<torch::Tensor> attn_res_blocks_cuda(
        std::vector<torch::Tensor> states,
        torch::Tensor query,
        bool normalize_values,
        double eps,
        std::vector<torch::Tensor> norms,
        bool out_bf16
    ) {
        int B = (int)states.size();
        int M = states[0].size(0);
        int H = states[0].size(1);
        auto q32 = (query.dtype() == torch::kFloat32 ? query : query.to(torch::kFloat32)).contiguous().view({-1, H});
        int Q = (int)q32.size(0);
        auto out_dt = out_bf16 ? torch::kBFloat16 : torch::kFloat32;
        std::vector<torch::Tensor> outs;
        outs.reserve(Q);
        for (int q = 0; q < Q; ++q) {
            outs.push_back(torch::empty({M, H}, states[0].options().dtype(out_dt)));
        }
        if (M == 0) return outs;

        AttnResInputs inp{};
        uint32_t fp32_mask = 0;
        for (int b = 0; b < B; ++b) {
            auto s = states[b].is_contiguous() ? states[b] : states[b].contiguous();
            states[b] = s;
            inp.ptr[b] = s.data_ptr();
            inp.row_stride[b] = s.stride(0);
            if (s.dtype() == torch::kFloat32) fp32_mask |= (1u << b);
        }

        bool has_nw = !norms.empty();
        const void* nwp[3] = {nullptr, nullptr, nullptr};
        uint32_t nw_mask = 0;
        if (has_nw) {
            for (int q = 0; q < Q; ++q) {
                auto nw = (norms.size() == 1) ? norms[0] : norms[q];
                auto nwc = nw.is_contiguous() ? nw : nw.contiguous();
                norms[q < (int)norms.size() ? q : 0] = nwc;
                nwp[q] = nwc.data_ptr();
                if (nwc.dtype() == torch::kFloat32) nw_mask |= (1u << q);
            }
        }
        void* outp[3] = {outs[0].data_ptr(), (Q > 1) ? outs[1].data_ptr() : nullptr, (Q > 2) ? outs[2].data_ptr() : nullptr};
        float inv_sqrt_H = 1.0f / sqrtf((float)H);
        float epsf = (float)eps;
        auto stream = c10::cuda::getCurrentCUDAStream();

        #define LAUNCH_AR(QC, ME, NV, NW, BF) \
            attn_res_blocks_kernel<QC, ME, NV, NW, BF><<<M, 256, 0, stream>>>( \
                inp, fp32_mask, B, q32.data_ptr<float>(), q32.stride(0), \
                nwp[0], nwp[1], nwp[2], nw_mask, outp[0], outp[1], outp[2], H, inv_sqrt_H, epsf)

        #define DISPATCH_AR_FLAGS(QC, ME) \
            if (normalize_values) { \
                if (has_nw) { if (out_bf16) LAUNCH_AR(QC, ME, true, true, true); else LAUNCH_AR(QC, ME, true, true, false); } \
                else        { if (out_bf16) LAUNCH_AR(QC, ME, true, false, true); else LAUNCH_AR(QC, ME, true, false, false); } \
            } else { \
                if (has_nw) { if (out_bf16) LAUNCH_AR(QC, ME, false, true, true); else LAUNCH_AR(QC, ME, false, true, false); } \
                else        { if (out_bf16) LAUNCH_AR(QC, ME, false, false, true); else LAUNCH_AR(QC, ME, false, false, false); } \
            }

        if (Q == 1) {
            if (H <= 2560) { DISPATCH_AR_FLAGS(1, 10) }
            else           { DISPATCH_AR_FLAGS(1, 16) }
        } else {
            if (H <= 2560) { DISPATCH_AR_FLAGS(3, 10) }
            else           { DISPATCH_AR_FLAGS(3, 16) }
        }
        #undef DISPATCH_AR_FLAGS
        #undef LAUNCH_AR
        return outs;
    }

    template <int MAX_E, bool H_F32, bool M_F32, bool FG_F32, bool HAS_NW, bool NW_F32, bool OUT_BF16>
    __global__ void msg_mix_rms_kernel(
        const void* __restrict__ h_ptr,
        const void* __restrict__ m_ptr,
        const void* __restrict__ fg_ptr,
        const void* __restrict__ nw_ptr,
        void* __restrict__ out_ptr,
        int H, float eps
    ) {
        int row = blockIdx.x;
        int tid = threadIdx.x;
        __shared__ float sh[8];
        float vals[MAX_E];
        float ss = 0.0f;
        const char* hb = reinterpret_cast<const char*>(h_ptr);
        const char* mb = reinterpret_cast<const char*>(m_ptr);
        const char* fgb = reinterpret_cast<const char*>(fg_ptr);
        #pragma unroll
        for (int e = 0; e < MAX_E; ++e) {
            int d = tid + e * 256;
            if (d < H) {
                size_t off = (size_t)row * H + d;
                float hv = H_F32 ? reinterpret_cast<const float*>(hb)[off]
                                 : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(hb)[off]);
                float mv = M_F32 ? reinterpret_cast<const float*>(mb)[off]
                                 : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(mb)[off]);
                size_t fg_off = (size_t)row * (2 * H) + d;
                float fin = FG_F32 ? reinterpret_cast<const float*>(fgb)[fg_off]
                                   : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(fgb)[fg_off]);
                float gin = FG_F32 ? reinterpret_cast<const float*>(fgb)[fg_off + H]
                                   : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(fgb)[fg_off + H]);
                float v = (1.0f - tanhf(fin)) * hv + tanhf(gin) * mv;
                vals[e] = v;
                ss = fmaf(v, v, ss);
            }
        }
        float r = HAS_NW ? rsqrtf(block_sum256(ss, sh) / (float)H + eps) : 1.0f;
        #pragma unroll
        for (int e = 0; e < MAX_E; ++e) {
            int d = tid + e * 256;
            if (d < H) {
                float v = vals[e];
                if (HAS_NW) {
                    float wv = NW_F32 ? reinterpret_cast<const float*>(nw_ptr)[d]
                                      : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(nw_ptr)[d]);
                    v = v * r * wv;
                }
                size_t dst = (size_t)row * H + d;
                if (OUT_BF16) reinterpret_cast<__nv_bfloat16*>(out_ptr)[dst] = __float2bfloat16(v);
                else          reinterpret_cast<float*>(out_ptr)[dst] = v;
            }
        }
    }

    torch::Tensor msg_mix_rms_cuda(
        torch::Tensor h,
        torch::Tensor msg,
        torch::Tensor fg,
        c10::optional<torch::Tensor> norm_w,
        double eps,
        bool out_bf16
    ) {
        int M = h.size(0);
        int H = h.size(1);
        auto out = torch::empty({M, H}, h.options().dtype(out_bf16 ? torch::kBFloat16 : torch::kFloat32));
        if (M == 0) return out;
        auto hc = h.is_contiguous() ? h : h.contiguous();
        auto mc = msg.is_contiguous() ? msg : msg.contiguous();
        auto fgc = fg.is_contiguous() ? fg : fg.contiguous();
        bool h_f32 = (hc.dtype() == torch::kFloat32);
        bool m_f32 = (mc.dtype() == torch::kFloat32);
        bool fg_f32 = (fgc.dtype() == torch::kFloat32);
        bool has_nw = norm_w.has_value();
        torch::Tensor nwc;
        bool nw_f32 = false;
        const void* nwp = nullptr;
        if (has_nw) {
            nwc = norm_w->is_contiguous() ? *norm_w : norm_w->contiguous();
            nw_f32 = (nwc.dtype() == torch::kFloat32);
            nwp = nwc.data_ptr();
        }
        auto stream = c10::cuda::getCurrentCUDAStream();
        int key = (h_f32 ? 1 : 0) | (m_f32 ? 2 : 0) | (fg_f32 ? 4 : 0) | (has_nw ? 8 : 0) | (nw_f32 ? 16 : 0) | (out_bf16 ? 32 : 0);
        // Dispatch common paths cleanly via helper lambda over MAX_E
        auto run_me = [&](auto me_tag) {
            constexpr int ME = decltype(me_tag)::value;
            #define CASE_MM(HF, MF, FGF, HNW, NWF, OBF) \
                msg_mix_rms_kernel<ME, HF, MF, FGF, HNW, NWF, OBF><<<M, 256, 0, stream>>>( \
                    hc.data_ptr(), mc.data_ptr(), fgc.data_ptr(), nwp, out.data_ptr(), H, (float)eps)
            if (has_nw && nw_f32 && out_bf16) {
                if (h_f32 && m_f32 && !fg_f32) CASE_MM(true, true, false, true, true, true);
                else if (h_f32 && m_f32 && fg_f32) CASE_MM(true, true, true, true, true, true);
                else if (!h_f32 && m_f32 && !fg_f32) CASE_MM(false, true, false, true, true, true);
                else {
                    hc = hc.to(torch::kFloat32); mc = mc.to(torch::kFloat32); fgc = fgc.to(torch::kFloat32);
                    msg_mix_rms_kernel<ME, true, true, true, true, true, true><<<M, 256, 0, stream>>>(
                        hc.data_ptr(), mc.data_ptr(), fgc.data_ptr(), nwp, out.data_ptr(), H, (float)eps);
                }
            } else if (has_nw && !nw_f32 && out_bf16) {
                if (h_f32 && m_f32 && !fg_f32) CASE_MM(true, true, false, true, false, true);
                else if (h_f32 && m_f32 && fg_f32) CASE_MM(true, true, true, true, false, true);
                else {
                    hc = hc.to(torch::kFloat32); mc = mc.to(torch::kFloat32); fgc = fgc.to(torch::kFloat32);
                    msg_mix_rms_kernel<ME, true, true, true, true, false, true><<<M, 256, 0, stream>>>(
                        hc.data_ptr(), mc.data_ptr(), fgc.data_ptr(), nwp, out.data_ptr(), H, (float)eps);
                }
            } else {
                hc = hc.to(torch::kFloat32); mc = mc.to(torch::kFloat32); fgc = fgc.to(torch::kFloat32);
                if (has_nw) {
                    if (nw_f32) {
                        if (out_bf16) CASE_MM(true, true, true, true, true, true);
                        else          CASE_MM(true, true, true, true, true, false);
                    } else {
                        if (out_bf16) CASE_MM(true, true, true, true, false, true);
                        else          CASE_MM(true, true, true, true, false, false);
                    }
                } else {
                    if (out_bf16) msg_mix_rms_kernel<ME, true, true, true, false, false, true><<<M, 256, 0, stream>>>(
                        hc.data_ptr(), mc.data_ptr(), fgc.data_ptr(), nullptr, out.data_ptr(), H, (float)eps);
                    else msg_mix_rms_kernel<ME, true, true, true, false, false, false><<<M, 256, 0, stream>>>(
                        hc.data_ptr(), mc.data_ptr(), fgc.data_ptr(), nullptr, out.data_ptr(), H, (float)eps);
                }
            }
            #undef CASE_MM
        };
        if (H <= 2560) run_me(std::integral_constant<int, 10>{});
        else           run_me(std::integral_constant<int, 16>{});
        (void)key;
        return out;
    }

    template <bool HAS_CARRY, bool CARRY_F32, bool Y_F32, bool OUT_BF16>
    __global__ void residual_add_kernel(
        const void* __restrict__ carry,
        const void* __restrict__ y,
        void* __restrict__ out,
        size_t total
    ) {
        size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= total) return;
        float yv = Y_F32 ? reinterpret_cast<const float*>(y)[i]
                         : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(y)[i]);
        float cv = HAS_CARRY ? (CARRY_F32 ? reinterpret_cast<const float*>(carry)[i]
                                          : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(carry)[i]))
                             : 0.0f;
        float s = cv + yv;
        if (OUT_BF16) reinterpret_cast<__nv_bfloat16*>(out)[i] = __float2bfloat16(s);
        else          reinterpret_cast<float*>(out)[i] = s;
    }

    torch::Tensor residual_add_cuda(
        c10::optional<torch::Tensor> carry,
        torch::Tensor y,
        bool out_bf16
    ) {
        auto out = torch::empty_like(y, y.options().dtype(out_bf16 ? torch::kBFloat16 : torch::kFloat32));
        size_t total = (size_t)y.numel();
        if (total == 0) return out;
        auto yc = y.is_contiguous() ? y : y.contiguous();
        bool y_f32 = (yc.dtype() == torch::kFloat32);
        bool has_c = carry.has_value();
        torch::Tensor cc;
        bool c_f32 = false;
        const void* cp = nullptr;
        if (has_c) {
            cc = carry->is_contiguous() ? *carry : carry->contiguous();
            c_f32 = (cc.dtype() == torch::kFloat32);
            cp = cc.data_ptr();
        }
        int th = 256;
        int bl = (int)((total + th - 1) / th);
        auto stream = c10::cuda::getCurrentCUDAStream();
        if (!has_c) {
            if (!y_f32 && !out_bf16)     residual_add_kernel<false, false, false, false><<<bl, th, 0, stream>>>(nullptr, yc.data_ptr(), out.data_ptr(), total);
            else if (y_f32 && out_bf16)  residual_add_kernel<false, false, true, true><<<bl, th, 0, stream>>>(nullptr, yc.data_ptr(), out.data_ptr(), total);
            else if (!y_f32 && out_bf16) residual_add_kernel<false, false, false, true><<<bl, th, 0, stream>>>(nullptr, yc.data_ptr(), out.data_ptr(), total);
            else                         residual_add_kernel<false, false, true, false><<<bl, th, 0, stream>>>(nullptr, yc.data_ptr(), out.data_ptr(), total);
        } else if (c_f32 && !y_f32 && out_bf16) {
            residual_add_kernel<true, true, false, true><<<bl, th, 0, stream>>>(cp, yc.data_ptr(), out.data_ptr(), total);
        } else if (!c_f32 && !y_f32 && !out_bf16) {
            residual_add_kernel<true, false, false, false><<<bl, th, 0, stream>>>(cp, yc.data_ptr(), out.data_ptr(), total);
        } else if (!c_f32 && !y_f32 && out_bf16) {
            residual_add_kernel<true, false, false, true><<<bl, th, 0, stream>>>(cp, yc.data_ptr(), out.data_ptr(), total);
        } else if (c_f32 && y_f32 && out_bf16) {
            residual_add_kernel<true, true, true, true><<<bl, th, 0, stream>>>(cp, yc.data_ptr(), out.data_ptr(), total);
        } else if (c_f32 && !y_f32 && !out_bf16) {
            residual_add_kernel<true, true, false, false><<<bl, th, 0, stream>>>(cp, yc.data_ptr(), out.data_ptr(), total);
        } else {
            cc = cc.to(torch::kFloat32); yc = yc.to(torch::kFloat32);
            if (out_bf16) residual_add_kernel<true, true, true, true><<<bl, th, 0, stream>>>(cc.data_ptr(), yc.data_ptr(), out.data_ptr(), total);
            else          residual_add_kernel<true, true, true, false><<<bl, th, 0, stream>>>(cc.data_ptr(), yc.data_ptr(), out.data_ptr(), total);
        }
        return out;
    }

    __global__ void gate_mul_bf16_kernel(
        const __nv_bfloat16* __restrict__ o,
        const __nv_bfloat16* __restrict__ g,
        __nv_bfloat16* __restrict__ out,
        size_t total
    ) {
        size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= total) return;
        float ov = __bfloat162float(o[i]);
        float gv = __bfloat162float(g[i]);
        float s = ov / (1.0f + expf(-gv));
        out[i] = __float2bfloat16(s);
    }

    torch::Tensor gate_mul_bf16_cuda(torch::Tensor o, torch::Tensor g) {
        auto oc = o.is_contiguous() ? o : o.contiguous();
        auto gc = g.is_contiguous() ? g : g.contiguous();
        auto out = torch::empty_like(oc);
        size_t total = (size_t)oc.numel();
        if (total == 0) return out;
        int th = 256;
        int bl = (int)((total + th - 1) / th);
        auto stream = c10::cuda::getCurrentCUDAStream();
        gate_mul_bf16_kernel<<<bl, th, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(oc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(gc.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            total
        );
        return out;
    }

    __global__ void moe_prefill_gather_reduce_kernel(
        const float* __restrict__ down_s,      // [N_pairs, H]
        const int32_t* __restrict__ inv_order, // [M * K_top]
        const int32_t* __restrict__ topk_idx,  // [M * K_top]
        __nv_bfloat16* __restrict__ out,       // [M, H]
        int H, int E, int K_top
    ) {
        int h = blockIdx.x * blockDim.x + threadIdx.x;
        int m = blockIdx.y;
        if (h >= H) return;
        float s = 0.0f;
        int base = m * K_top;
        for (int k = 0; k < K_top; ++k) {
            int ms = base + k;
            int ex = topk_idx[ms];
            if (ex >= 0 && ex < E) {
                s += down_s[(size_t)inv_order[ms] * H + h];
            }
        }
        out[(size_t)m * H + h] = __float2bfloat16(s);
    }

    torch::Tensor moe_prefill_gather_reduce_cuda(
        torch::Tensor down_s,
        torch::Tensor inv_order,
        torch::Tensor topk_idx,
        int64_t M,
        int64_t E,
        int64_t K_top
    ) {
        int H = down_s.size(1);
        auto out = torch::empty({M, H}, down_s.options().dtype(torch::kBFloat16));
        if (M == 0 || H == 0) return out;
        auto idx32 = (topk_idx.dtype() == torch::kInt32) ? topk_idx.contiguous() : topk_idx.to(torch::kInt32).contiguous();
        auto stream = c10::cuda::getCurrentCUDAStream();
        dim3 g((H + 255) / 256, (int)M);
        moe_prefill_gather_reduce_kernel<<<g, 256, 0, stream>>>(
            down_s.data_ptr<float>(),
            inv_order.data_ptr<int32_t>(),
            idx32.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            H, (int)E, (int)K_top
        );
        return out;
    }
    """
    for _d in (os.path.dirname(os.path.realpath(sys.executable)), os.path.dirname(sys.executable), "/usr/local/cuda/bin"):
        if _d and _d not in os.environ.get("PATH", "").split(os.pathsep) and os.path.isdir(_d):
            os.environ["PATH"] = f"{_d}{os.pathsep}{os.environ.get('PATH', '')}"
    return load_inline(
        name="k_nvfp4_moe_sm121a_v9",
        cpp_sources=(
            "void build_expert_map_cuda(torch::Tensor topk_idx, torch::Tensor ex_cnt, torch::Tensor ex_tok, "
            "torch::Tensor ex_ms, int64_t E, int64_t K_top, int64_t CAP);"
            "torch::Tensor nvfp4_moe_cuda(torch::Tensor x, torch::Tensor topk_idx, torch::Tensor topk_w, "
            "torch::Tensor w13, torch::Tensor w13_scale, torch::Tensor w13_outer, "
            "torch::Tensor w2, torch::Tensor w2_scale, torch::Tensor w2_outer, "
            "torch::Tensor act_buf, double gate_cap, double up_cap, bool interleaved);"
            "torch::Tensor nvfp4_moe_grouped_cuda(torch::Tensor x, torch::Tensor topk_idx, torch::Tensor topk_w, "
            "torch::Tensor w13, torch::Tensor w13_scale, torch::Tensor w13_outer, "
            "torch::Tensor w2, torch::Tensor w2_scale, torch::Tensor w2_outer, "
            "torch::Tensor ex_cnt, torch::Tensor ex_tok, torch::Tensor ex_ms, "
            "torch::Tensor act_buf, torch::Tensor down_buf, double gate_cap, double up_cap, bool interleaved);"
            "void moe_weighted_reduce_cuda(torch::Tensor down_buf, torch::Tensor topk_idx, torch::Tensor topk_w, "
            "torch::Tensor out, int64_t E);"
            "void nvfp4_dequant_into(torch::Tensor w_ex, torch::Tensor scale_ex, torch::Tensor outer_vec, "
            "int64_t ex, torch::Tensor out_bf16);"
            "torch::Tensor nvfp4_swiglu_bf16(torch::Tensor gu, double gate_cap, double up_cap, bool interleaved);"
            "std::vector<torch::Tensor> cs_prune_top1_cuda(torch::Tensor s0, torch::Tensor fold_w, "
            "torch::Tensor row_norm, torch::Tensor u, torch::Tensor seed_id, torch::Tensor seed_val, "
            "torch::Tensor u_norm, torch::Tensor blk_val, torch::Tensor blk_id);"
            "torch::Tensor bf16_linear_rows_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor out, bool out_f32);"
            "std::vector<torch::Tensor> attn_res_blocks_cuda(std::vector<torch::Tensor> states, torch::Tensor query, "
            "bool normalize_values, double eps, std::vector<torch::Tensor> norms, bool out_bf16);"
            "torch::Tensor msg_mix_rms_cuda(torch::Tensor h, torch::Tensor msg, torch::Tensor fg, "
            "c10::optional<torch::Tensor> norm_w, double eps, bool out_bf16);"
            "torch::Tensor residual_add_cuda(c10::optional<torch::Tensor> carry, torch::Tensor y, bool out_bf16);"
            "torch::Tensor gate_mul_bf16_cuda(torch::Tensor o, torch::Tensor g);"
            "torch::Tensor moe_prefill_gather_reduce_cuda(torch::Tensor down_s, torch::Tensor inv_order, "
            "torch::Tensor topk_idx, int64_t M, int64_t E, int64_t K_top);"
        ),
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
