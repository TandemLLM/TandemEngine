"""Model-neutral NVFP4 MoE (`[1, 16]` e4m3 micro-scales, softcapped SwiGLU) host reference & sm_121a CUDA dispatch."""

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

_DEQUANT_SCRATCH: dict[tuple[object, int, int], torch.Tensor] = {}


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
            float gs_g = __half2float(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)sg[g], __NV_E4M3));
            float gs_u = __half2float(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)su[g], __NV_E4M3));
            uint2 pg = *reinterpret_cast<const uint2*>(wg + g * 8);
            uint2 pu = *reinterpret_cast<const uint2*>(wu + g * 8);
            const uint8_t* bg = reinterpret_cast<const uint8_t*>(&pg);
            const uint8_t* bu = reinterpret_cast<const uint8_t*>(&pu);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(xm + g * 16);
            float gacc = 0.0f;
            float uacc = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 xv = __bfloat1622float2(x2[j]);
                uint8_t b0 = bg[j];
                uint8_t b1 = bu[j];
                gacc = fmaf(xv.x, e2m1_decode(b0 & 0x0F), gacc);
                gacc = fmaf(xv.y, e2m1_decode((b0 >> 4) & 0x0F), gacc);
                uacc = fmaf(xv.x, e2m1_decode(b1 & 0x0F), uacc);
                uacc = fmaf(xv.y, e2m1_decode((b1 >> 4) & 0x0F), uacc);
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
                float gs = __half2float(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)sp[g], __NV_E4M3));
                uint2 pw = *reinterpret_cast<const uint2*>(wp + g * 8);
                const uint8_t* bw = reinterpret_cast<const uint8_t*>(&pw);
                const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(am + g * 16);
                float gacc = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float2 av = __bfloat1622float2(a2[j]);
                    uint8_t b = bw[j];
                    gacc = fmaf(av.x, e2m1_decode(b & 0x0F), gacc);
                    gacc = fmaf(av.y, e2m1_decode((b >> 4) & 0x0F), gacc);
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
        float sc = __half2float(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)scale[idx], __NV_E4M3)) * outer_ptr[outer_idx];
        uint2 pv = *reinterpret_cast<const uint2*>(w + idx * 8);
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(&pv);
        __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(out + idx * 16);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t b = bp[j];
            dst[j] = __float22bfloat162_rn(make_float2(e2m1_decode(b & 0x0F) * sc,
                                                        e2m1_decode((b >> 4) & 0x0F) * sc));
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

        auto act = torch::empty({M * K_top, I}, x.options());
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
                reinterpret_cast<__nv_bfloat16*>(act.data_ptr()),
                I, H, K_top, static_cast<float>(gate_cap), static_cast<float>(up_cap)
            );
        } else {
            nvfp4_up_act_kernel<false><<<g1, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf.data_ptr()),
                idx32.data_ptr<int32_t>(),
                w13.data_ptr<uint8_t>(),
                reinterpret_cast<const uint8_t*>(w13_scale.data_ptr()),
                o13.data_ptr<float>(), o13_stride,
                reinterpret_cast<__nv_bfloat16*>(act.data_ptr()),
                I, H, K_top, static_cast<float>(gate_cap), static_cast<float>(up_cap)
            );
        }

        dim3 g2((H + 3) / 4, M);
        nvfp4_down_reduce_kernel<<<g2, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(act.data_ptr()),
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
    """
    for _d in (os.path.dirname(os.path.realpath(sys.executable)), os.path.dirname(sys.executable), "/usr/local/cuda/bin"):
        if _d and _d not in os.environ.get("PATH", "").split(os.pathsep) and os.path.isdir(_d):
            os.environ["PATH"] = f"{_d}{os.pathsep}{os.environ.get('PATH', '')}"
    return load_inline(
        name="k_nvfp4_moe_sm121a_v4",
        cpp_sources=(
            "torch::Tensor nvfp4_moe_cuda(torch::Tensor x, torch::Tensor topk_idx, torch::Tensor topk_w, "
            "torch::Tensor w13, torch::Tensor w13_scale, torch::Tensor w13_outer, "
            "torch::Tensor w2, torch::Tensor w2_scale, torch::Tensor w2_outer, "
            "double gate_cap, double up_cap, bool interleaved);"
            "void nvfp4_dequant_into(torch::Tensor w_ex, torch::Tensor scale_ex, torch::Tensor outer_vec, "
            "int64_t ex, torch::Tensor out_bf16);"
            "torch::Tensor nvfp4_swiglu_bf16(torch::Tensor gu, double gate_cap, double up_cap, bool interleaved);"
        ),
        cuda_sources=src,
        functions=["nvfp4_moe_cuda", "nvfp4_dequant_into", "nvfp4_swiglu_bf16"],
        extra_cuda_cflags=list(arch_flags("fn_seq_kernels")) + ["-O3", "--use_fast_math"],
    )


def _scratch_bf16(dev: torch.device, rows: int, cols: int) -> torch.Tensor:
    key = (dev, rows, cols)
    t = _DEQUANT_SCRATCH.get(key)
    if t is None:
        t = _DEQUANT_SCRATCH[key] = torch.empty((rows, cols), dtype=torch.bfloat16, device=dev)
    return t


def _nvfp4_moe_prefill(x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, bank,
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
    """Graph-safe, row-invariant NVFP4 MoE for M<=32; grouped Tensor-Core prefill for M>32."""
    if not x.is_cuda or x.dtype != torch.bfloat16 or (x.shape[1] % 16) != 0 or ((bank.w13.shape[1] // 2) % 16) != 0:
        return nvfp4_moe_reference(x, top_k_index, top_k_weights, bank, gate_cap=gate_cap, up_cap=up_cap)
    if x.shape[0] > 32:
        return _nvfp4_moe_prefill(x, top_k_index, top_k_weights, bank, gate_cap=gate_cap, up_cap=up_cap)
    ext = _load_sm121a_ext()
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
        float(gate_cap),
        float(up_cap),
        bool(getattr(bank, "interleaved", False)),
    )


__all__ = ["dequant_nvfp4_block16", "nvfp4_moe_forward", "nvfp4_moe_reference", "softcapped_swiglu"]
