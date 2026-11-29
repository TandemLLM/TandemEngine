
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
    