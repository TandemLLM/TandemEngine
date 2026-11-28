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
        g, u = gu.chunk(2, dim=-1)
        act = softcapped_swiglu(g, u, gate_cap=gate_cap, up_cap=up_cap)
        down = F.linear(act, w2.to(x.dtype))
        out.index_add_(0, tok_idx, (down * top_k_weights[tok_idx, pos_k, None]).float())
    return out.to(x.dtype)


@functools.lru_cache(maxsize=1)
def _load_sm121a_ext():
    from torch.utils.cpp_extension import load_inline
    from tools.gpu.base import arch_flags

    src = r"""
    #include <torch/extension.h>
    #include <cuda_runtime.h>
    #include <cuda_bf16.h>
    #include <cuda_fp8.h>

    __device__ __forceinline__ float e2m1_decode(uint8_t code) {
        static const float lut[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        return lut[code & 0x0F];
    }

    __global__ void nvfp4_dequant_gemv_kernel(
        const __nv_bfloat16* __restrict__ x,
        const uint8_t* __restrict__ packed,
        const uint8_t* __restrict__ micro_scale,
        float outer_scale,
        __nv_bfloat16* __restrict__ y,
        int N, int K
    ) {
        int n = blockIdx.x * blockDim.x + threadIdx.x;
        if (n >= N) return;
        float acc = 0.0f;
        const uint8_t* w_row = packed + (size_t)n * (K / 2);
        const uint8_t* s_row = micro_scale + (size_t)n * (K / 16);
        for (int g = 0; g < K / 16; ++g) {
            __nv_fp8_storage_t st = s_row[g];
            float gs = __half2float(__nv_cvt_fp8_to_halfraw(st, __NV_E4M3)) * outer_scale;
            int base = g * 16;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t b = w_row[g * 8 + j];
                float w0 = e2m1_decode(b & 0x0F) * gs;
                float w1 = e2m1_decode((b >> 4) & 0x0F) * gs;
                acc = fmaf(__bfloat162float(x[base + 2 * j]), w0, acc);
                acc = fmaf(__bfloat162float(x[base + 2 * j + 1]), w1, acc);
            }
        }
        y[n] = __float2bfloat16(acc);
    }

    torch::Tensor nvfp4_matvec_cuda(torch::Tensor x_row, torch::Tensor packed,
                                    torch::Tensor micro_scale, double outer_scale) {
        int N = packed.size(0);
        int K = packed.size(1) * 2;
        auto y = torch::empty({1, N}, x_row.options());
        int threads = 128;
        int blocks = (N + threads - 1) / threads;
        nvfp4_dequant_gemv_kernel<<<blocks, threads>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_row.data_ptr()),
            packed.data_ptr<uint8_t>(),
            reinterpret_cast<const uint8_t*>(micro_scale.data_ptr()),
            static_cast<float>(outer_scale),
            reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
            N, K
        );
        return y;
    }
    """
    return load_inline(
        name="k_nvfp4_moe_sm121a",
        cpp_sources="",
        cuda_sources=src,
        functions=["nvfp4_matvec_cuda"],
        extra_cuda_cflags=list(arch_flags("fn_seq_kernels")) + ["--use_fast_math"],
    )


def nvfp4_moe_forward(x: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor, bank,
                      gate_cap: float = 4.0, up_cap: float = 25.0) -> torch.Tensor:
    """Device MoE dispatch (uses sm_121a CUDA/grouped kernel when on CUDA, else fixed-order reference)."""
    if not x.is_cuda:
        return nvfp4_moe_reference(x, top_k_index, top_k_weights, bank, gate_cap=gate_cap, up_cap=up_cap)
    # Row-invariant decode path uses fused sm_121a dequant gemv for single-row dispatches; larger batches
    # reuse the same group-16 order via reference/grouped execution.
    if x.shape[0] == 1 and x.dtype == torch.bfloat16 and top_k_index.numel() <= 16:
        ext = _load_sm121a_ext()
        acc = torch.zeros((1, x.shape[1]), dtype=torch.float32, device=x.device)
        for s_idx in range(top_k_index.shape[1]):
            ex = int(top_k_index[0, s_idx].item())
            w_sc = float(top_k_weights[0, s_idx].item())
            s13 = float(bank.w13_scale_2[ex].item()) if bank.w13_scale_2.ndim > 0 else float(bank.w13_scale_2.item())
            s2 = float(bank.w2_scale_2[ex].item()) if bank.w2_scale_2.ndim > 0 else float(bank.w2_scale_2.item())
            gu = ext.nvfp4_matvec_cuda(x[0], bank.w13[ex], bank.w13_scale[ex], s13)
            g, u = gu.chunk(2, dim=-1)
            act = softcapped_swiglu(g, u, gate_cap=gate_cap, up_cap=up_cap)
            down = ext.nvfp4_matvec_cuda(act[0], bank.w2[ex], bank.w2_scale[ex], s2)
            acc += down.float() * w_sc
        return acc.to(x.dtype)
    return nvfp4_moe_reference(x, top_k_index, top_k_weights, bank, gate_cap=gate_cap, up_cap=up_cap)


__all__ = ["dequant_nvfp4_block16", "nvfp4_moe_forward", "nvfp4_moe_reference", "softcapped_swiglu"]
