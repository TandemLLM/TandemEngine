#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <cstdint>

namespace {

// ============================================================================
// 0. Low-level SM121a PTX & math helpers
// ============================================================================

__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
    );
#endif
}

__device__ __forceinline__ void mma_fp8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#endif
}

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#endif
}

__device__ __forceinline__ uint4 ld_cs_u4(const void* ptr) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
    return r;
}

__device__ __forceinline__ void st_cs_u4(void* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr
) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr)
    );
}

__device__ __forceinline__ void cp_async_16_cg(void* smem_ptr, const void* glob_ptr, bool valid) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(glob_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ float warp_max32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_sum32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float bfr(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float sigm_f(float x) {
    return 1.0f / (1.0f + ::expf(-x));
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + ::expf(-x));
}

__device__ __forceinline__ float2 decode_e2m1x2_f32(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t h2;
    asm("{.reg .b8 q; cvt.u8.u32 q, %1; cvt.rn.f16x2.e2m1x2 %0, q;}" : "=r"(h2) : "r"((uint32_t)b));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    static const float lut[16] = {
        0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
        -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
    };
    return make_float2(lut[b & 15], lut[(b >> 4) & 15]);
#endif
}

__device__ __forceinline__ uint8_t encode_e4m3_pos(float v) {
    __nv_fp8_e4m3 x(v);
    return *reinterpret_cast<const uint8_t*>(&x);
}

__device__ __forceinline__ float decode_e4m3(uint8_t u) {
    __nv_fp8_storage_t s = static_cast<__nv_fp8_storage_t>(u);
    return __half2float(__nv_cvt_fp8_to_halfraw(s, __NV_E4M3));
}

__device__ __forceinline__ uint8_t quant_e2m1x2(float v0, float v1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t res;
    asm("{.reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %2, %1; cvt.u32.u8 %0, b;}" : "=r"(res) : "f"(v0), "f"(v1));
    return static_cast<uint8_t>(res);
#else
    auto q1 = [](float v) -> uint8_t {
        uint8_t sign = (v < 0.0f) ? 8u : 0u;
        float a = fabsf(v);
        uint8_t m = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u :
                    (a < 1.75f) ? 3u : (a < 2.5f)  ? 4u : (a < 3.5f)  ? 5u :
                    (a < 5.0f)  ? 6u : 7u;
        return sign | m;
    };
    return q1(v0) | (q1(v1) << 4);
#endif
}

__device__ __forceinline__ uint16_t quant_e4m3x2(float v0, float v1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t res;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(res) : "f"(v0), "f"(v1));
    return res;
#else
    __nv_fp8_e4m3 a(v0), b(v1);
    return static_cast<uint16_t>(*reinterpret_cast<const uint8_t*>(&a)) |
           (static_cast<uint16_t>(*reinterpret_cast<const uint8_t*>(&b)) << 8);
#endif
}

__device__ __forceinline__ uint32_t ord_f_u32(float f) {
    const uint32_t u = __float_as_uint(f + 0.0f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ void unpack_b64_quad(
    uint4 u, int lane, int t4,
    uint32_t& b0_0, uint32_t& b1_0, uint32_t& b0_1, uint32_t& b1_1
) {
    int base = lane & ~3;
    uint32_t x0 = __shfl_sync(0xFFFFFFFFu, u.x, base + 0);
    uint32_t y0 = __shfl_sync(0xFFFFFFFFu, u.y, base + 0);
    uint32_t z0 = __shfl_sync(0xFFFFFFFFu, u.z, base + 0);
    uint32_t w0 = __shfl_sync(0xFFFFFFFFu, u.w, base + 0);
    uint32_t x1 = __shfl_sync(0xFFFFFFFFu, u.x, base + 1);
    uint32_t y1 = __shfl_sync(0xFFFFFFFFu, u.y, base + 1);
    uint32_t z1 = __shfl_sync(0xFFFFFFFFu, u.z, base + 1);
    uint32_t w1 = __shfl_sync(0xFFFFFFFFu, u.w, base + 1);
    uint32_t x2 = __shfl_sync(0xFFFFFFFFu, u.x, base + 2);
    uint32_t y2 = __shfl_sync(0xFFFFFFFFu, u.y, base + 2);
    uint32_t z2 = __shfl_sync(0xFFFFFFFFu, u.z, base + 2);
    uint32_t w2 = __shfl_sync(0xFFFFFFFFu, u.w, base + 2);
    uint32_t x3 = __shfl_sync(0xFFFFFFFFu, u.x, base + 3);
    uint32_t y3 = __shfl_sync(0xFFFFFFFFu, u.y, base + 3);
    uint32_t z3 = __shfl_sync(0xFFFFFFFFu, u.z, base + 3);
    uint32_t w3 = __shfl_sync(0xFFFFFFFFu, u.w, base + 3);
    b0_0 = (t4 == 0) ? x0 : (t4 == 1) ? y0 : (t4 == 2) ? z0 : w0;
    b1_0 = (t4 == 0) ? x1 : (t4 == 1) ? y1 : (t4 == 2) ? z1 : w1;
    b0_1 = (t4 == 0) ? x2 : (t4 == 1) ? y2 : (t4 == 2) ? z2 : w2;
    b1_1 = (t4 == 0) ? x3 : (t4 == 1) ? y3 : (t4 == 2) ? z3 : w3;
}

// ============================================================================
// 1. Fast FP8 / NVFP4 Quantizers & Zero-SMEM __ldg FP8 MMA Linear (M <= 64)
// ============================================================================

__global__ void quant_fp8_rows_fast_kernel(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ X_q,
    float* __restrict__ S_x,
    int K
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int n_warps = blockDim.x >> 5;
    const __nv_bfloat16* xp = X + (size_t)r * K;
    uint8_t* qp = X_q + (size_t)r * K;
    int k8 = K >> 3;
    float amax = 0.0f;
    for (int i = tid; i < k8; i += blockDim.x) {
        uint4 u = *reinterpret_cast<const uint4*>(xp + i * 8);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    amax = warp_max32(amax);
    __shared__ float sh_max[8];
    if (lane == 0) sh_max[warp] = amax;
    __syncthreads();
    float ra = (tid < n_warps) ? sh_max[tid] : 0.0f;
    if (warp == 0) {
        ra = warp_max32(ra);
        if (lane == 0) sh_max[0] = fmaxf(ra, 1e-12f);
    }
    __syncthreads();
    float sc = sh_max[0] * (1.0f / 448.0f);
    float inv_sc = 1.0f / sc;
    for (int i = tid; i < k8; i += blockDim.x) {
        uint4 u = *reinterpret_cast<const uint4*>(xp + i * 8);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
        uint16_t q4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            q4[j] = quant_e4m3x2(f.x * inv_sc, f.y * inv_sc);
        }
        *reinterpret_cast<uint2*>(qp + i * 8) = *reinterpret_cast<uint2*>(q4);
    }
    if (tid == 0) S_x[r] = sc;
}

// Dual FP8 + Four-Over-Six NVFP4 quantizer for H=2048 rows (1 CTA/row, 256 threads = 8 bf16/thread)
template <bool OUT_FP8, bool OUT_NV4>
__global__ void quant_2048_fp8_nv4_kernel(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ X_fp8,
    float* __restrict__ S_fp8,
    uint8_t* __restrict__ X_nv4_q,
    uint8_t* __restrict__ X_nv4_sf,
    float* __restrict__ X_nv4_rs
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    size_t base = (size_t)r * 2048 + tid * 8;

    uint4 xu = *reinterpret_cast<const uint4*>(X + base);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xu);
    float nv[8];
    float my_amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(xp[i]);
        nv[2 * i] = f.x;
        nv[2 * i + 1] = f.y;
        my_amax = fmaxf(my_amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    __shared__ float sh_max[8];
    float row_amax = warp_max32(my_amax);
    if (lane == 0) sh_max[warp] = row_amax;
    __syncthreads();
    float ra = (tid < 8) ? sh_max[tid] : 0.0f;
    if (warp == 0) {
        ra = warp_max32(ra);
        if (lane == 0) sh_max[0] = fmaxf(ra, 1e-12f);
    }
    __syncthreads();
    float amax = sh_max[0];

    if constexpr (OUT_FP8) {
        float sc = amax * (1.0f / 448.0f);
        float inv_sc = 1.0f / sc;
        uint16_t q4[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q4[i] = quant_e4m3x2(nv[2 * i] * inv_sc, nv[2 * i + 1] * inv_sc);
        }
        *reinterpret_cast<uint2*>(X_fp8 + base) = *reinterpret_cast<uint2*>(q4);
        if (tid == 0) S_fp8[r] = sc;
    }
    if constexpr (OUT_NV4) {
        float rs = (amax > 1e-12f) ? (amax / (448.0f * 6.0f)) : 1.0f;
        float inv_rs = 1.0f / rs;
        float gmax = fmaxf(my_amax, __shfl_xor_sync(0xFFFFFFFFu, my_amax, 1));
        float raw_sf6 = (gmax * (1.0f / 6.0f)) * inv_rs;
        uint8_t sf_b = encode_e4m3_pos(fminf(raw_sf6, 448.0f));
        float eff6 = decode_e4m3(sf_b) * rs;
        float inv6 = (eff6 > 0.0f) ? (1.0f / eff6) : 0.0f;
        uint8_t pq[4];
        float mae6 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint8_t b = quant_e2m1x2(nv[2 * i] * inv6, nv[2 * i + 1] * inv6);
            pq[i] = b;
            float2 d2 = decode_e2m1x2_f32(b);
            mae6 += fabsf(nv[2 * i] - d2.x * eff6) + fabsf(nv[2 * i + 1] - d2.y * eff6);
        }
        mae6 += __shfl_xor_sync(0xFFFFFFFFu, mae6, 1);

        float raw_sf4 = (gmax * 0.25f) * inv_rs;
        bool try4 = (gmax > 0.0f && raw_sf4 <= 448.0f);
        uint8_t sf4_b = try4 ? encode_e4m3_pos(raw_sf4) : 0;
        float eff4 = try4 ? (decode_e4m3(sf4_b) * rs) : 0.0f;
        bool ok4 = (try4 && eff4 > 0.0f);
        float inv4 = ok4 ? (1.0f / eff4) : 0.0f;
        uint8_t pq4[4];
        float mae4 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint8_t b = ok4 ? quant_e2m1x2(nv[2 * i] * inv4, nv[2 * i + 1] * inv4) : 0;
            pq4[i] = b;
            float2 d2 = decode_e2m1x2_f32(b);
            mae4 += fabsf(nv[2 * i] - d2.x * eff4) + fabsf(nv[2 * i + 1] - d2.y * eff4);
        }
        mae4 += __shfl_xor_sync(0xFFFFFFFFu, mae4, 1);
        if (ok4 && mae4 < mae6) {
            sf_b = sf4_b;
#pragma unroll
            for (int i = 0; i < 4; ++i) pq[i] = pq4[i];
        }
        *reinterpret_cast<uint32_t*>(X_nv4_q + (size_t)r * 1024 + tid * 4) = *reinterpret_cast<uint32_t*>(pq);
        if ((tid & 1) == 0) {
            X_nv4_sf[(size_t)r * 128 + (tid >> 1)] = sf_b;
        }
        if (tid == 0) X_nv4_rs[r] = rs;
    }
}

// Fused silu_mul + quant_fp8 (split [g|u] or interleaved [g0,u0,...])
template <bool INTER>
__global__ void silu_mul_quant_fp8_kernel(
    const __nv_bfloat16* __restrict__ GU,
    uint8_t* __restrict__ Y_fp8,
    float* __restrict__ S_y,
    int I
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    const __nv_bfloat16* gp = GU + (size_t)r * (2 * I);
    const __nv_bfloat16* up = gp + I;
    uint8_t* yp = Y_fp8 + (size_t)r * I;
    int i8 = I >> 3;

    float amax = 0.0f;
    for (int i = tid; i < i8; i += 256) {
        int off = i * 8;
        if constexpr (INTER) {
            uint4 p0 = *reinterpret_cast<const uint4*>(gp + off * 2);
            uint4 p1 = *reinterpret_cast<const uint4*>(gp + off * 2 + 8);
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&p0);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&p1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fa = __bfloat1622float2(a2[j]);
                float2 fb = __bfloat1622float2(b2[j]);
                float ya = bfr(bfr(fa.x / (1.0f + __expf(-fa.x))) * fa.y);
                float yb = bfr(bfr(fb.x / (1.0f + __expf(-fb.x))) * fb.y);
                amax = fmaxf(amax, fmaxf(fabsf(ya), fabsf(yb)));
            }
        } else {
            uint4 gu = *reinterpret_cast<const uint4*>(gp + off);
            uint4 uu = *reinterpret_cast<const uint4*>(up + off);
            const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gu);
            const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uu);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 gf = __bfloat1622float2(g2[j]);
                float2 uf = __bfloat1622float2(u2[j]);
                float y0 = bfr(bfr(gf.x / (1.0f + __expf(-gf.x))) * uf.x);
                float y1 = bfr(bfr(gf.y / (1.0f + __expf(-gf.y))) * uf.y);
                amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
            }
        }
    }
    amax = warp_max32(amax);
    __shared__ float sh_max[8];
    if (lane == 0) sh_max[warp] = amax;
    __syncthreads();
    float ra = (tid < 8) ? sh_max[tid] : 0.0f;
    if (warp == 0) {
        ra = warp_max32(ra);
        if (lane == 0) sh_max[0] = fmaxf(ra, 1e-12f);
    }
    __syncthreads();
    float sc = sh_max[0] * (1.0f / 448.0f);
    float inv_sc = 1.0f / sc;
    for (int i = tid; i < i8; i += 256) {
        int off = i * 8;
        uint16_t q4[4];
        if constexpr (INTER) {
            uint4 p0 = *reinterpret_cast<const uint4*>(gp + off * 2);
            uint4 p1 = *reinterpret_cast<const uint4*>(gp + off * 2 + 8);
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&p0);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&p1);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float2 f0 = __bfloat1622float2(a2[2 * j]);
                float2 f1 = __bfloat1622float2(a2[2 * j + 1]);
                float y0 = bfr(bfr(f0.x / (1.0f + __expf(-f0.x))) * f0.y);
                float y1 = bfr(bfr(f1.x / (1.0f + __expf(-f1.x))) * f1.y);
                q4[j] = quant_e4m3x2(y0 * inv_sc, y1 * inv_sc);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float2 f0 = __bfloat1622float2(b2[2 * j]);
                float2 f1 = __bfloat1622float2(b2[2 * j + 1]);
                float y0 = bfr(bfr(f0.x / (1.0f + __expf(-f0.x))) * f0.y);
                float y1 = bfr(bfr(f1.x / (1.0f + __expf(-f1.x))) * f1.y);
                q4[2 + j] = quant_e4m3x2(y0 * inv_sc, y1 * inv_sc);
            }
        } else {
            uint4 gu = *reinterpret_cast<const uint4*>(gp + off);
            uint4 uu = *reinterpret_cast<const uint4*>(up + off);
            const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gu);
            const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uu);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 gf = __bfloat1622float2(g2[j]);
                float2 uf = __bfloat1622float2(u2[j]);
                float y0 = bfr(bfr(gf.x / (1.0f + __expf(-gf.x))) * uf.x);
                float y1 = bfr(bfr(gf.y / (1.0f + __expf(-gf.y))) * uf.y);
                q4[j] = quant_e4m3x2(y0 * inv_sc, y1 * inv_sc);
            }
        }
        *reinterpret_cast<uint2*>(yp + off) = *reinterpret_cast<uint2*>(q4);
    }
    if (tid == 0) S_y[r] = sc;
}

// Fused QSA interleaved gate_mul + FP8 quant:
// O [M, Hq*D] bf16, QKV [M, ldq] bf16 (gate at h*2*D + D + d) -> Y_fp8 [M, Hq*D] u8, S_y [M] f32.
// Single pass in registers for Hq=16, D=256 (N=4096): 256 threads/CTA, 16 bf16 (2 uint4) per thread!
__global__ void qsa_gate_mul_quant_fp8_kernel(
    const __nv_bfloat16* __restrict__ O,
    const __nv_bfloat16* __restrict__ QKV,
    uint8_t* __restrict__ Y_fp8,
    float* __restrict__ S_y,
    int ldq, int Hq, int D
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int N = Hq * D;
    const __nv_bfloat16* op = O + (size_t)r * N;
    const __nv_bfloat16* qp = QKV + (size_t)r * ldq;
    uint8_t* yp = Y_fp8 + (size_t)r * N;

    if (N == 4096 && D == 256) {
        float v[16];
        float amax = 0.0f;
#pragma unroll
        for (int seg = 0; seg < 2; ++seg) {
            int off = (seg * 256 + tid) * 8;
            int h = off >> 8;
            int d = off & 255;
            uint4 ou = *reinterpret_cast<const uint4*>(op + off);
            uint4 gu = *reinterpret_cast<const uint4*>(qp + h * 512 + 256 + d);
            const __nv_bfloat162* o2 = reinterpret_cast<const __nv_bfloat162*>(&ou);
            const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gu);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 of = __bfloat1622float2(o2[j]);
                float2 gf = __bfloat1622float2(g2[j]);
                float y0 = bfr(of.x * bfr(sigm_f(gf.x)));
                float y1 = bfr(of.y * bfr(sigm_f(gf.y)));
                v[seg * 8 + 2 * j] = y0;
                v[seg * 8 + 2 * j + 1] = y1;
                amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
            }
        }
        amax = warp_max32(amax);
        __shared__ float sh_max[8];
        if (lane == 0) sh_max[warp] = amax;
        __syncthreads();
        float ra = (tid < 8) ? sh_max[tid] : 0.0f;
        if (warp == 0) {
            ra = warp_max32(ra);
            if (lane == 0) sh_max[0] = fmaxf(ra, 1e-12f);
        }
        __syncthreads();
        float sc = sh_max[0] * (1.0f / 448.0f);
        float inv_sc = 1.0f / sc;
#pragma unroll
        for (int seg = 0; seg < 2; ++seg) {
            int off = (seg * 256 + tid) * 8;
            uint16_t q4[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                q4[j] = quant_e4m3x2(v[seg * 8 + 2 * j] * inv_sc, v[seg * 8 + 2 * j + 1] * inv_sc);
            }
            *reinterpret_cast<uint2*>(yp + off) = *reinterpret_cast<uint2*>(q4);
        }
        if (tid == 0) S_y[r] = sc;
        return;
    }

    int n8 = N >> 3;
    float amax = 0.0f;
    for (int i = tid; i < n8; i += 256) {
        int off = i * 8;
        int h = off / D;
        int d = off - h * D;
        uint4 ou = *reinterpret_cast<const uint4*>(op + off);
        uint4 gu = *reinterpret_cast<const uint4*>(qp + h * 2 * D + D + d);
        const __nv_bfloat162* o2 = reinterpret_cast<const __nv_bfloat162*>(&ou);
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gu);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 of = __bfloat1622float2(o2[j]);
            float2 gf = __bfloat1622float2(g2[j]);
            float y0 = bfr(of.x * bfr(sigm_f(gf.x)));
            float y1 = bfr(of.y * bfr(sigm_f(gf.y)));
            amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
        }
    }
    amax = warp_max32(amax);
    __shared__ float sh_max[8];
    if (lane == 0) sh_max[warp] = amax;
    __syncthreads();
    float ra = (tid < 8) ? sh_max[tid] : 0.0f;
    if (warp == 0) {
        ra = warp_max32(ra);
        if (lane == 0) sh_max[0] = fmaxf(ra, 1e-12f);
    }
    __syncthreads();
    float sc = sh_max[0] * (1.0f / 448.0f);
    float inv_sc = 1.0f / sc;
    for (int i = tid; i < n8; i += 256) {
        int off = i * 8;
        int h = off / D;
        int d = off - h * D;
        uint4 ou = *reinterpret_cast<const uint4*>(op + off);
        uint4 gu = *reinterpret_cast<const uint4*>(qp + h * 2 * D + D + d);
        const __nv_bfloat162* o2 = reinterpret_cast<const __nv_bfloat162*>(&ou);
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gu);
        uint16_t q4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 of = __bfloat1622float2(o2[j]);
            float2 gf = __bfloat1622float2(g2[j]);
            float y0 = bfr(of.x * bfr(sigm_f(gf.x)));
            float y1 = bfr(of.y * bfr(sigm_f(gf.y)));
            q4[j] = quant_e4m3x2(y0 * inv_sc, y1 * inv_sc);
        }
        *reinterpret_cast<uint2*>(yp + off) = *reinterpret_cast<uint2*>(q4);
    }
    if (tid == 0) S_y[r] = sc;
}

// Fused GDN output gated RMSNorm + row-wise FP8 quant:
// O [M, H*128] bf16, Z [M, ldz] bf16 (stride ldz, offset z_off), W [128] bf16 -> Y_fp8 [M, H*128], S_y [M].
// Single pass in registers for H=32 (1 CTA = 1 row, 256 threads = 8 warps, each warp handles 4 heads of 128)!
__global__ void gdn_gated_norm_quant_fp8_kernel(
    const __nv_bfloat16* __restrict__ O,
    const __nv_bfloat16* __restrict__ Z,
    const __nv_bfloat16* __restrict__ W,
    uint8_t* __restrict__ Y_fp8,
    float* __restrict__ S_y,
    int ldz, int z_off, int H, float eps, int sig
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;   // 0..7
    int lane = tid & 31;   // 0..31 (4 elements per lane -> 128 elements per head!)

    // Cache W[128] in registers (4 floats per lane!)
    uint2 wu = *reinterpret_cast<const uint2*>(W + lane * 4);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wu);
    float2 wf0 = __bfloat1622float2(w2[0]);
    float2 wf1 = __bfloat1622float2(w2[1]);
    float wv[4] = {wf0.x, wf0.y, wf1.x, wf1.y};

    const __nv_bfloat16* op = O + (size_t)r * (H * 128);
    const __nv_bfloat16* zp = Z + (size_t)r * ldz + z_off;
    uint8_t* yp = Y_fp8 + (size_t)r * (H * 128);

    if (H == 32) {
        float yv[4][4];
        float amax = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int h = warp * 4 + s;
            int off = h * 128 + lane * 4;
            uint2 ou = *reinterpret_cast<const uint2*>(op + off);
            uint2 zu = *reinterpret_cast<const uint2*>(zp + off);
            const __nv_bfloat162* o2 = reinterpret_cast<const __nv_bfloat162*>(&ou);
            const __nv_bfloat162* z2 = reinterpret_cast<const __nv_bfloat162*>(&zu);
            float2 of0 = __bfloat1622float2(o2[0]);
            float2 of1 = __bfloat1622float2(o2[1]);
            float2 zf0 = __bfloat1622float2(z2[0]);
            float2 zf1 = __bfloat1622float2(z2[1]);
            float ov[4] = {of0.x, of0.y, of1.x, of1.y};
            float zv[4] = {zf0.x, zf0.y, zf1.x, zf1.y};
            float ss = fmaf(ov[0], ov[0], fmaf(ov[1], ov[1], fmaf(ov[2], ov[2], ov[3] * ov[3])));
            ss = warp_sum32(ss);
            float rr = rsqrtf(ss * (1.0f / 128.0f) + eps);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float hn = bfr(wv[e] * bfr(ov[e] * rr));
                float a = sig ? sigm_f(zv[e]) : silu_f(zv[e]);
                float y = bfr(hn * a);
                yv[s][e] = y;
                amax = fmaxf(amax, fabsf(y));
            }
        }
        amax = warp_max32(amax);
        __shared__ float sh_max[8];
        if (lane == 0) sh_max[warp] = amax;
        __syncthreads();
        float ra = (tid < 8) ? sh_max[tid] : 0.0f;
        if (warp == 0) {
            ra = warp_max32(ra);
            if (lane == 0) sh_max[0] = fmaxf(ra, 1e-12f);
        }
        __syncthreads();
        float sc = sh_max[0] * (1.0f / 448.0f);
        float inv_sc = 1.0f / sc;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int h = warp * 4 + s;
            int off = h * 128 + lane * 4;
            uint16_t q0 = quant_e4m3x2(yv[s][0] * inv_sc, yv[s][1] * inv_sc);
            uint16_t q1 = quant_e4m3x2(yv[s][2] * inv_sc, yv[s][3] * inv_sc);
            uint32_t pk = (uint32_t)q0 | ((uint32_t)q1 << 16);
            *reinterpret_cast<uint32_t*>(yp + off) = pk;
        }
        if (tid == 0) S_y[r] = sc;
        return;
    }

    // Generic H
    float amax = 0.0f;
    for (int h = warp; h < H; h += 8) {
        int off = h * 128 + lane * 4;
        uint2 ou = *reinterpret_cast<const uint2*>(op + off);
        uint2 zu = *reinterpret_cast<const uint2*>(zp + off);
        const __nv_bfloat162* o2 = reinterpret_cast<const __nv_bfloat162*>(&ou);
        const __nv_bfloat162* z2 = reinterpret_cast<const __nv_bfloat162*>(&zu);
        float2 of0 = __bfloat1622float2(o2[0]);
        float2 of1 = __bfloat1622float2(o2[1]);
        float2 zf0 = __bfloat1622float2(z2[0]);
        float2 zf1 = __bfloat1622float2(z2[1]);
        float ov[4] = {of0.x, of0.y, of1.x, of1.y};
        float zv[4] = {zf0.x, zf0.y, zf1.x, zf1.y};
        float ss = fmaf(ov[0], ov[0], fmaf(ov[1], ov[1], fmaf(ov[2], ov[2], ov[3] * ov[3])));
        ss = warp_sum32(ss);
        float rr = rsqrtf(ss * (1.0f / 128.0f) + eps);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float hn = bfr(wv[e] * bfr(ov[e] * rr));
            float a = sig ? sigm_f(zv[e]) : silu_f(zv[e]);
            amax = fmaxf(amax, fabsf(bfr(hn * a)));
        }
    }
    amax = warp_max32(amax);
    __shared__ float sh_max[8];
    if (lane == 0) sh_max[warp] = amax;
    __syncthreads();
    float ra = (tid < 8) ? sh_max[tid] : 0.0f;
    if (warp == 0) {
        ra = warp_max32(ra);
        if (lane == 0) sh_max[0] = fmaxf(ra, 1e-12f);
    }
    __syncthreads();
    float sc = sh_max[0] * (1.0f / 448.0f);
    float inv_sc = 1.0f / sc;
    for (int h = warp; h < H; h += 8) {
        int off = h * 128 + lane * 4;
        uint2 ou = *reinterpret_cast<const uint2*>(op + off);
        uint2 zu = *reinterpret_cast<const uint2*>(zp + off);
        const __nv_bfloat162* o2 = reinterpret_cast<const __nv_bfloat162*>(&ou);
        const __nv_bfloat162* z2 = reinterpret_cast<const __nv_bfloat162*>(&zu);
        float2 of0 = __bfloat1622float2(o2[0]);
        float2 of1 = __bfloat1622float2(o2[1]);
        float2 zf0 = __bfloat1622float2(z2[0]);
        float2 zf1 = __bfloat1622float2(z2[1]);
        float ov[4] = {of0.x, of0.y, of1.x, of1.y};
        float zv[4] = {zf0.x, zf0.y, zf1.x, zf1.y};
        float ss = fmaf(ov[0], ov[0], fmaf(ov[1], ov[1], fmaf(ov[2], ov[2], ov[3] * ov[3])));
        ss = warp_sum32(ss);
        float rr = rsqrtf(ss * (1.0f / 128.0f) + eps);
        float yv[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float hn = bfr(wv[e] * bfr(ov[e] * rr));
            float a = sig ? sigm_f(zv[e]) : silu_f(zv[e]);
            yv[e] = bfr(hn * a);
        }
        uint16_t q0 = quant_e4m3x2(yv[0] * inv_sc, yv[1] * inv_sc);
        uint16_t q1 = quant_e4m3x2(yv[2] * inv_sc, yv[3] * inv_sc);
        *reinterpret_cast<uint32_t*>(yp + off) = (uint32_t)q0 | ((uint32_t)q1 << 16);
    }
    if (tid == 0) S_y[r] = sc;
}

// Zero-SMEM, zero-barrier L1-cached X FP8 MMA kernel for M <= 16
template <int MAX_M, int WARP_NT, int N_WARPS, bool OUT_SILU_INTER = false, bool HAS_ADD = false>
__global__ void fp8_mma_ldgx_kernel(
    const uint8_t* __restrict__ X_q,
    const float* __restrict__ S_x,
    const uint8_t* __restrict__ W_q,
    const float* __restrict__ S_w,
    const __nv_bfloat16* __restrict__ Add_in,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int M, int N, int K
) {
    constexpr int BN = N_WARPS * WARP_NT * 8;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int t4 = lane & 3;
    int row0 = blockIdx.x * BN + warp * (WARP_NT * 8);
    int n_steps = K >> 6;

    float acc[WARP_NT][4];
#pragma unroll
    for (int ni = 0; ni < WARP_NT; ++ni)
        for (int t = 0; t < 4; ++t) acc[ni][t] = 0.0f;

    bool ok0 = (row0 + group) < N;
    bool ok1 = (WARP_NT > 1) && ((row0 + 8 + group) < N);
    const uint8_t* w_r0 = W_q + (size_t)(ok0 ? (row0 + group) : 0) * K;
    const uint8_t* w_r1 = W_q + (size_t)(ok1 ? (row0 + 8 + group) : 0) * K;

    bool mr0_ok = (group < M);
    bool mr1_ok = (MAX_M > 8) && ((group + 8) < M);
    const uint8_t* x_r0 = X_q + (size_t)(mr0_ok ? group : 0) * K + t4 * 4;
    const uint8_t* x_r1 = X_q + (size_t)(mr1_ok ? (group + 8) : 0) * K + t4 * 4;

    auto run_step = [&](int st, uint4 u0, uint4 u1) {
        uint32_t b0_0, b1_0, b0_1, b1_1, c0_0 = 0, c1_0 = 0, c0_1 = 0, c1_1 = 0;
        unpack_b64_quad(u0, lane, t4, b0_0, b1_0, b0_1, b1_1);
        if constexpr (WARP_NT > 1) {
            unpack_b64_quad(u1, lane, t4, c0_0, c1_0, c0_1, c1_1);
        }
        int kb = st << 6;
        uint32_t a0 = mr0_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r0 + kb)) : 0u;
        uint32_t a1 = mr1_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r1 + kb)) : 0u;
        uint32_t a2 = mr0_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r0 + kb + 16)) : 0u;
        uint32_t a3 = mr1_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r1 + kb + 16)) : 0u;
        mma_fp8_m16n8k32(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0_0, b1_0);
        if constexpr (WARP_NT > 1) {
            mma_fp8_m16n8k32(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, c0_0, c1_0);
        }
        uint32_t a4 = mr0_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r0 + kb + 32)) : 0u;
        uint32_t a5 = mr1_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r1 + kb + 32)) : 0u;
        uint32_t a6 = mr0_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r0 + kb + 48)) : 0u;
        uint32_t a7 = mr1_ok ? __ldg(reinterpret_cast<const uint32_t*>(x_r1 + kb + 48)) : 0u;
        mma_fp8_m16n8k32(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a4, a5, a6, a7, b0_1, b1_1);
        if constexpr (WARP_NT > 1) {
            mma_fp8_m16n8k32(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a4, a5, a6, a7, c0_1, c1_1);
        }
    };

    const uint8_t* w0_p = w_r0 + t4 * 16;
    const uint8_t* w1_p = w_r1 + t4 * 16;
    uint4 w0a_cur = (n_steps > 0 && ok0) ? ld_cs_u4(w0_p) : make_uint4(0, 0, 0, 0);
    uint4 w1a_cur = make_uint4(0, 0, 0, 0);
    uint4 w0b_cur = (n_steps >= 2 && ok0) ? ld_cs_u4(w0_p + 64) : make_uint4(0, 0, 0, 0);
    uint4 w1b_cur = make_uint4(0, 0, 0, 0);
    if constexpr (WARP_NT > 1) {
        w1a_cur = (n_steps > 0 && ok1) ? ld_cs_u4(w1_p) : make_uint4(0, 0, 0, 0);
        w1b_cur = (n_steps >= 2 && ok1) ? ld_cs_u4(w1_p + 64) : make_uint4(0, 0, 0, 0);
    }

#pragma unroll 1
    for (int step = 0; step + 1 < n_steps; step += 2) {
        w0_p += 128; w1_p += 128;
        uint4 w0a_nxt = make_uint4(0, 0, 0, 0), w1a_nxt = make_uint4(0, 0, 0, 0);
        uint4 w0b_nxt = make_uint4(0, 0, 0, 0), w1b_nxt = make_uint4(0, 0, 0, 0);
        if (step + 2 < n_steps) {
            w0a_nxt = ok0 ? ld_cs_u4(w0_p) : make_uint4(0, 0, 0, 0);
            if constexpr (WARP_NT > 1) w1a_nxt = ok1 ? ld_cs_u4(w1_p) : make_uint4(0, 0, 0, 0);
        }
        if (step + 3 < n_steps) {
            w0b_nxt = ok0 ? ld_cs_u4(w0_p + 64) : make_uint4(0, 0, 0, 0);
            if constexpr (WARP_NT > 1) w1b_nxt = ok1 ? ld_cs_u4(w1_p + 64) : make_uint4(0, 0, 0, 0);
        }
        run_step(step, w0a_cur, w1a_cur);
        run_step(step + 1, w0b_cur, w1b_cur);
        w0a_cur = w0a_nxt; w0b_cur = w0b_nxt;
        if constexpr (WARP_NT > 1) { w1a_cur = w1a_nxt; w1b_cur = w1b_nxt; }
    }
    if (n_steps & 1) {
        run_step(n_steps - 1, w0a_cur, w1a_cur);
    }

    float sx0 = mr0_ok ? S_x[group] : 0.0f;
    float sx1 = mr1_ok ? S_x[group + 8] : 0.0f;
#pragma unroll
    for (int ni = 0; ni < WARP_NT; ++ni) {
        int c = row0 + ni * 8 + t4 * 2;
        if (c + 1 >= N) {
            if (c < N && !OUT_SILU_INTER) {
                float sw0 = S_w[c];
                if (mr0_ok) {
                    float v = acc[ni][0] * sx0 * sw0;
                    if constexpr (HAS_ADD) v += __bfloat162float(Add_in[(size_t)group * N + c]);
                    if (out_f32) out_f32[(size_t)group * N + c] = v;
                    else out_bf16[(size_t)group * N + c] = __float2bfloat16_rn(v);
                }
                if (mr1_ok) {
                    float v = acc[ni][2] * sx1 * sw0;
                    if constexpr (HAS_ADD) v += __bfloat162float(Add_in[(size_t)(group + 8) * N + c]);
                    if (out_f32) out_f32[(size_t)(group + 8) * N + c] = v;
                    else out_bf16[(size_t)(group + 8) * N + c] = __float2bfloat16_rn(v);
                }
            }
            continue;
        }
        float sw0 = S_w[c];
        float sw1 = S_w[c + 1];
        if constexpr (OUT_SILU_INTER) {
            int p = c >> 1;
            int I = N >> 1;
            if (mr0_ok) {
                float g = bfr(acc[ni][0] * sx0 * sw0);
                float u = bfr(acc[ni][1] * sx0 * sw1);
                float sg = bfr(g / (1.0f + __expf(-g)));
                out_bf16[(size_t)group * I + p] = __float2bfloat16_rn(sg * u);
            }
            if (mr1_ok) {
                float g = bfr(acc[ni][2] * sx1 * sw0);
                float u = bfr(acc[ni][3] * sx1 * sw1);
                float sg = bfr(g / (1.0f + __expf(-g)));
                out_bf16[(size_t)(group + 8) * I + p] = __float2bfloat16_rn(sg * u);
            }
        } else {
            if (mr0_ok) {
                float v0 = acc[ni][0] * sx0 * sw0;
                float v1 = acc[ni][1] * sx0 * sw1;
                if constexpr (HAS_ADD) {
                    __nv_bfloat162 a2 = *reinterpret_cast<const __nv_bfloat162*>(Add_in + (size_t)group * N + c);
                    float2 af = __bfloat1622float2(a2);
                    v0 = bfr(v0) + af.x;
                    v1 = bfr(v1) + af.y;
                }
                if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)group * N + c) = make_float2(v0, v1);
                else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)group * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
            }
            if (mr1_ok) {
                float v0 = acc[ni][2] * sx1 * sw0;
                float v1 = acc[ni][3] * sx1 * sw1;
                if constexpr (HAS_ADD) {
                    __nv_bfloat162 a2 = *reinterpret_cast<const __nv_bfloat162*>(Add_in + (size_t)(group + 8) * N + c);
                    float2 af = __bfloat1622float2(a2);
                    v0 = bfr(v0) + af.x;
                    v1 = bfr(v1) + af.y;
                }
                if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)(group + 8) * N + c) = make_float2(v0, v1);
                else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)(group + 8) * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
            }
        }
    }
}

template <int M_TILES, int WARP_NT, int N_WARPS, bool OUT_SILU_INTER = false, bool HAS_ADD = false>
__global__ void fp8_mma_mt_ldgx_kernel(
    const uint8_t* __restrict__ X_q,
    const float* __restrict__ S_x,
    const uint8_t* __restrict__ W_q,
    const float* __restrict__ S_w,
    const __nv_bfloat16* __restrict__ Add_in,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    int M, int N, int K
) {
    constexpr int BN = N_WARPS * WARP_NT * 8;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int t4 = lane & 3;
    int row0 = blockIdx.x * BN + warp * (WARP_NT * 8);
    int n_steps = K >> 6;

    float acc[M_TILES][WARP_NT][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        for (int ni = 0; ni < WARP_NT; ++ni)
            for (int t = 0; t < 4; ++t) acc[mt][ni][t] = 0.0f;

    bool ok0 = (row0 + group) < N;
    bool ok1 = (WARP_NT > 1) && ((row0 + 8 + group) < N);
    const uint8_t* w_r0 = W_q + (size_t)(ok0 ? (row0 + group) : 0) * K;
    const uint8_t* w_r1 = W_q + (size_t)(ok1 ? (row0 + 8 + group) : 0) * K;

    auto run_step = [&](int st, uint4 u0, uint4 u1) {
        uint32_t b0_0, b1_0, b0_1, b1_1, c0_0 = 0, c1_0 = 0, c0_1 = 0, c1_1 = 0;
        unpack_b64_quad(u0, lane, t4, b0_0, b1_0, b0_1, b1_1);
        if constexpr (WARP_NT > 1) {
            unpack_b64_quad(u1, lane, t4, c0_0, c1_0, c0_1, c1_1);
        }
        int kb = (st << 6) + t4 * 4;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r0 = mt * 16 + group;
            int r1 = r0 + 8;
            bool ok_r0 = (r0 < M);
            bool ok_r1 = (r1 < M);
            const uint8_t* xp0 = X_q + (size_t)(ok_r0 ? r0 : 0) * K + kb;
            const uint8_t* xp1 = X_q + (size_t)(ok_r1 ? r1 : 0) * K + kb;
            uint32_t a0 = ok_r0 ? __ldg(reinterpret_cast<const uint32_t*>(xp0)) : 0u;
            uint32_t a1 = ok_r1 ? __ldg(reinterpret_cast<const uint32_t*>(xp1)) : 0u;
            uint32_t a2 = ok_r0 ? __ldg(reinterpret_cast<const uint32_t*>(xp0 + 16)) : 0u;
            uint32_t a3 = ok_r1 ? __ldg(reinterpret_cast<const uint32_t*>(xp1 + 16)) : 0u;
            mma_fp8_m16n8k32(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, b0_0, b1_0);
            if constexpr (WARP_NT > 1) {
                mma_fp8_m16n8k32(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, c0_0, c1_0);
            }
            uint32_t a4 = ok_r0 ? __ldg(reinterpret_cast<const uint32_t*>(xp0 + 32)) : 0u;
            uint32_t a5 = ok_r1 ? __ldg(reinterpret_cast<const uint32_t*>(xp1 + 32)) : 0u;
            uint32_t a6 = ok_r0 ? __ldg(reinterpret_cast<const uint32_t*>(xp0 + 48)) : 0u;
            uint32_t a7 = ok_r1 ? __ldg(reinterpret_cast<const uint32_t*>(xp1 + 48)) : 0u;
            mma_fp8_m16n8k32(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a4, a5, a6, a7, b0_1, b1_1);
            if constexpr (WARP_NT > 1) {
                mma_fp8_m16n8k32(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a4, a5, a6, a7, c0_1, c1_1);
            }
        }
    };

    const uint8_t* w0_p = w_r0 + t4 * 16;
    const uint8_t* w1_p = w_r1 + t4 * 16;
    uint4 w0a_cur = (n_steps > 0 && ok0) ? ld_cs_u4(w0_p) : make_uint4(0, 0, 0, 0);
    uint4 w1a_cur = make_uint4(0, 0, 0, 0);
    uint4 w0b_cur = (n_steps >= 2 && ok0) ? ld_cs_u4(w0_p + 64) : make_uint4(0, 0, 0, 0);
    uint4 w1b_cur = make_uint4(0, 0, 0, 0);
    if constexpr (WARP_NT > 1) {
        w1a_cur = (n_steps > 0 && ok1) ? ld_cs_u4(w1_p) : make_uint4(0, 0, 0, 0);
        w1b_cur = (n_steps >= 2 && ok1) ? ld_cs_u4(w1_p + 64) : make_uint4(0, 0, 0, 0);
    }

#pragma unroll 1
    for (int step = 0; step + 1 < n_steps; step += 2) {
        w0_p += 128; w1_p += 128;
        uint4 w0a_nxt = make_uint4(0, 0, 0, 0), w1a_nxt = make_uint4(0, 0, 0, 0);
        uint4 w0b_nxt = make_uint4(0, 0, 0, 0), w1b_nxt = make_uint4(0, 0, 0, 0);
        if (step + 2 < n_steps) {
            w0a_nxt = ok0 ? ld_cs_u4(w0_p) : make_uint4(0, 0, 0, 0);
            if constexpr (WARP_NT > 1) w1a_nxt = ok1 ? ld_cs_u4(w1_p) : make_uint4(0, 0, 0, 0);
        }
        if (step + 3 < n_steps) {
            w0b_nxt = ok0 ? ld_cs_u4(w0_p + 64) : make_uint4(0, 0, 0, 0);
            if constexpr (WARP_NT > 1) w1b_nxt = ok1 ? ld_cs_u4(w1_p + 64) : make_uint4(0, 0, 0, 0);
        }
        run_step(step, w0a_cur, w1a_cur);
        run_step(step + 1, w0b_cur, w1b_cur);
        w0a_cur = w0a_nxt; w0b_cur = w0b_nxt;
        if constexpr (WARP_NT > 1) { w1a_cur = w1a_nxt; w1b_cur = w1b_nxt; }
    }
    if (n_steps & 1) {
        run_step(n_steps - 1, w0a_cur, w1a_cur);
    }

#pragma unroll
    for (int ni = 0; ni < WARP_NT; ++ni) {
        int c = row0 + ni * 8 + t4 * 2;
        if (c + 1 >= N) continue;
        float sw0 = S_w[c];
        float sw1 = S_w[c + 1];
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r0 = mt * 16 + group;
            int r1 = r0 + 8;
            if constexpr (OUT_SILU_INTER) {
                int p = c >> 1;
                int I = N >> 1;
                if (r0 < M) {
                    float sx = S_x[r0];
                    float g = bfr(acc[mt][ni][0] * sx * sw0);
                    float u = bfr(acc[mt][ni][1] * sx * sw1);
                    out_bf16[(size_t)r0 * I + p] = __float2bfloat16_rn(bfr(g / (1.0f + __expf(-g))) * u);
                }
                if (r1 < M) {
                    float sx = S_x[r1];
                    float g = bfr(acc[mt][ni][2] * sx * sw0);
                    float u = bfr(acc[mt][ni][3] * sx * sw1);
                    out_bf16[(size_t)r1 * I + p] = __float2bfloat16_rn(bfr(g / (1.0f + __expf(-g))) * u);
                }
            } else {
                if (r0 < M) {
                    float sx = S_x[r0];
                    float v0 = acc[mt][ni][0] * sx * sw0;
                    float v1 = acc[mt][ni][1] * sx * sw1;
                    if constexpr (HAS_ADD) {
                        __nv_bfloat162 a2 = *reinterpret_cast<const __nv_bfloat162*>(Add_in + (size_t)r0 * N + c);
                        float2 af = __bfloat1622float2(a2);
                        v0 = bfr(v0) + af.x;
                        v1 = bfr(v1) + af.y;
                    }
                    if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)r0 * N + c) = make_float2(v0, v1);
                    else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)r0 * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
                }
                if (r1 < M) {
                    float sx = S_x[r1];
                    float v0 = acc[mt][ni][2] * sx * sw0;
                    float v1 = acc[mt][ni][3] * sx * sw1;
                    if constexpr (HAS_ADD) {
                        __nv_bfloat162 a2 = *reinterpret_cast<const __nv_bfloat162*>(Add_in + (size_t)r1 * N + c);
                        float2 af = __bfloat1622float2(a2);
                        v0 = bfr(v0) + af.x;
                        v1 = bfr(v1) + af.y;
                    }
                    if (out_f32) *reinterpret_cast<float2*>(out_f32 + (size_t)r1 * N + c) = make_float2(v0, v1);
                    else *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)r1 * N + c) = __float22bfloat162_rn(make_float2(v0, v1));
                }
            }
        }
    }
}

// ============================================================================
// 2. Native BF16 4-Stream Hyper-Connections (HC norm, inject_norm, TC down/up)
// ============================================================================

__global__ void qwen4_hc_norm_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    int ldx, int ldy, int G, float eps
) {
    int m = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    const __nv_bfloat16* x = X + (size_t)m * ldx + (size_t)s * G;
    const __nv_bfloat16* w = W + (size_t)s * G;
    __nv_bfloat16* y = Y + (size_t)m * ldy + (size_t)s * G;
    __shared__ float sh_red[8];

    if (G == 2048) {
        int off = tid * 8;
        uint4 xu = *reinterpret_cast<const uint4*>(x + off);
        uint4 wu = *reinterpret_cast<const uint4*>(w + off);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xu);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);
        float xv[8];
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(xp[i]);
            xv[2 * i] = f.x;
            xv[2 * i + 1] = f.y;
            ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
        }
        ss = warp_sum32(ss);
        if (lane == 0) sh_red[warp] = ss;
        __syncthreads();
        float tot = (tid < 8) ? sh_red[tid] : 0.0f;
        if (warp == 0) {
            tot = warp_sum32(tot);
            if (lane == 0) sh_red[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        float r = sh_red[0];
        uint4 yu;
        __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&yu);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 wf = __bfloat1622float2(wp[i]);
            yp[i] = __float22bfloat162_rn(make_float2(
                xv[2 * i] * r * (1.0f + wf.x),
                xv[2 * i + 1] * r * (1.0f + wf.y)
            ));
        }
        *reinterpret_cast<uint4*>(y + off) = yu;
        return;
    }

    int g8 = G >> 3;
    float ss = 0.0f;
    for (int i = tid; i < g8; i += 256) {
        uint4 xu = *reinterpret_cast<const uint4*>(x + i * 8);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xu);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(xp[j]);
            ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
        }
    }
    ss = warp_sum32(ss);
    if (lane == 0) sh_red[warp] = ss;
    __syncthreads();
    float tot = (tid < 8) ? sh_red[tid] : 0.0f;
    if (warp == 0) {
        tot = warp_sum32(tot);
        if (lane == 0) sh_red[0] = rsqrtf(tot / (float)G + eps);
    }
    __syncthreads();
    float r = sh_red[0];
    for (int i = tid; i < g8; i += 256) {
        int off = i * 8;
        uint4 xu = *reinterpret_cast<const uint4*>(x + off);
        uint4 wu = *reinterpret_cast<const uint4*>(w + off);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xu);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);
        uint4 yu;
        __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&yu);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xp[j]);
            float2 wf = __bfloat1622float2(wp[j]);
            yp[j] = __float22bfloat162_rn(make_float2(
                xf.x * r * (1.0f + wf.x),
                xf.y * r * (1.0f + wf.y)
            ));
        }
        *reinterpret_cast<uint4*>(y + off) = yu;
    }
}

// Vectorized 128-bit inject_norm (G=2048 single-pass register RMSNorm; supports D in fp32 or bf16!)
template <bool D_IS_F32, bool HAS_NORM, bool STREAM_NN = false>
__global__ void qwen4_inject_norm_kernel(
    const __nv_bfloat16* H0,
    const __nv_bfloat16* __restrict__ OUT,
    const void* __restrict__ D_ptr,
    const __nv_bfloat16* __restrict__ W_next,
    __nv_bfloat16* HN,
    __nv_bfloat16* __restrict__ NN,
    int ldh, int ldo, int ldd, int R, int G, float inv_hc, float eps
) {
    int m = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    float d_raw;
    if constexpr (D_IS_F32) {
        d_raw = bfr(reinterpret_cast<const float*>(D_ptr)[(size_t)m * ldd + R + s]);
    } else {
        d_raw = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(D_ptr)[(size_t)m * ldd + R + s]);
    }
    const float inj = 2.0f * bfr(sigm_f(bfr(d_raw * inv_hc)));

    const __nv_bfloat16* h0 = H0 + (size_t)m * ldh + (size_t)s * G;
    const __nv_bfloat16* o = OUT + (size_t)m * ldo;
    __nv_bfloat16* hn = HN + (size_t)m * ldh + (size_t)s * G;
    __shared__ float sh_red[8];

    if (G == 2048) {
        int off = tid * 8;
        uint4 h0u = *reinterpret_cast<const uint4*>(h0 + off);
        uint4 ou = *reinterpret_cast<const uint4*>(o + off);
        const __nv_bfloat162* h0p = reinterpret_cast<const __nv_bfloat162*>(&h0u);
        const __nv_bfloat162* op = reinterpret_cast<const __nv_bfloat162*>(&ou);
        float hv[8];
        uint4 hnu;
        __nv_bfloat162* hnp = reinterpret_cast<__nv_bfloat162*>(&hnu);
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 hf = __bfloat1622float2(h0p[i]);
            float2 of = __bfloat1622float2(op[i]);
            float v0 = bfr(hf.x + bfr(of.x * inj));
            float v1 = bfr(hf.y + bfr(of.y * inj));
            hv[2 * i] = v0;
            hv[2 * i + 1] = v1;
            hnp[i] = __float22bfloat162_rn(make_float2(v0, v1));
            if constexpr (HAS_NORM) {
                ss = fmaf(v0, v0, fmaf(v1, v1, ss));
            }
        }
        st_cs_u4(hn + off, hnu);
        if constexpr (HAS_NORM) {
            ss = warp_sum32(ss);
            if (lane == 0) sh_red[warp] = ss;
            __syncthreads();
            float tot = (tid < 8) ? sh_red[tid] : 0.0f;
            if (warp == 0) {
                tot = warp_sum32(tot);
                if (lane == 0) sh_red[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
            }
            __syncthreads();
            float r = sh_red[0];
            uint4 wu = *reinterpret_cast<const uint4*>(W_next + (size_t)s * 2048 + off);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);
            uint4 nnu;
            __nv_bfloat162* nnp = reinterpret_cast<__nv_bfloat162*>(&nnu);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 wf = __bfloat1622float2(wp[i]);
                nnp[i] = __float22bfloat162_rn(make_float2(
                    hv[2 * i] * r * (1.0f + wf.x),
                    hv[2 * i + 1] * r * (1.0f + wf.y)
                ));
            }
            if constexpr (STREAM_NN) {
                st_cs_u4(NN + (size_t)m * ldh + (size_t)s * 2048 + off, nnu);
            } else {
                *reinterpret_cast<uint4*>(NN + (size_t)m * ldh + (size_t)s * 2048 + off) = nnu;
            }
        }
        return;
    }

    int g8 = G >> 3;
    float ss = 0.0f;
    for (int i = tid; i < g8; i += 256) {
        int off = i * 8;
        uint4 h0u = *reinterpret_cast<const uint4*>(h0 + off);
        uint4 ou = *reinterpret_cast<const uint4*>(o + off);
        const __nv_bfloat162* h0p = reinterpret_cast<const __nv_bfloat162*>(&h0u);
        const __nv_bfloat162* op = reinterpret_cast<const __nv_bfloat162*>(&ou);
        uint4 hnu;
        __nv_bfloat162* hnp = reinterpret_cast<__nv_bfloat162*>(&hnu);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 hf = __bfloat1622float2(h0p[j]);
            float2 of = __bfloat1622float2(op[j]);
            float v0 = bfr(hf.x + bfr(of.x * inj));
            float v1 = bfr(hf.y + bfr(of.y * inj));
            hnp[j] = __float22bfloat162_rn(make_float2(v0, v1));
            if constexpr (HAS_NORM) {
                ss = fmaf(v0, v0, fmaf(v1, v1, ss));
            }
        }
        *reinterpret_cast<uint4*>(hn + off) = hnu;
    }
    if constexpr (HAS_NORM) {
        ss = warp_sum32(ss);
        if (lane == 0) sh_red[warp] = ss;
        __syncthreads();
        float tot = (tid < 8) ? sh_red[tid] : 0.0f;
        if (warp == 0) {
            tot = warp_sum32(tot);
            if (lane == 0) sh_red[0] = rsqrtf(tot / (float)G + eps);
        }
        __syncthreads();
        float r = sh_red[0];
        for (int i = tid; i < g8; i += 256) {
            int off = i * 8;
            uint4 hnu = *reinterpret_cast<const uint4*>(hn + off);
            uint4 wu = *reinterpret_cast<const uint4*>(W_next + (size_t)s * G + off);
            const __nv_bfloat162* hnp = reinterpret_cast<const __nv_bfloat162*>(&hnu);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);
            uint4 nnu;
            __nv_bfloat162* nnp = reinterpret_cast<__nv_bfloat162*>(&nnu);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(hnp[j]);
                float2 wf = __bfloat1622float2(wp[j]);
                nnp[j] = __float22bfloat162_rn(make_float2(
                    hf.x * r * (1.0f + wf.x),
                    hf.y * r * (1.0f + wf.y)
                ));
            }
            *reinterpret_cast<uint4*>(NN + (size_t)m * ldh + (size_t)s * G + off) = nnu;
        }
    }
}

// Chunk-prefill HC SiLU helper: D [M, N_out] bf16 -> A [M, R] bf16 = bf16(silu(bf16(D / hc)))
__global__ void qwen4_hc_silu_bf16_kernel(
    const __nv_bfloat16* __restrict__ D,
    __nv_bfloat16* __restrict__ A,
    int M, int N_out, int R, float inv_hc
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * (R >> 2);  // 4 bf16 per thread (2 bf162)
    if (idx >= total) return;
    int r4 = R >> 2;
    int m = idx / r4;
    int c = (idx - m * r4) * 4;
    uint2 du = *reinterpret_cast<const uint2*>(D + (size_t)m * N_out + c);
    const __nv_bfloat162* dp = reinterpret_cast<const __nv_bfloat162*>(&du);
    float2 f0 = __bfloat1622float2(dp[0]);
    float2 f1 = __bfloat1622float2(dp[1]);
    float a0 = silu_f(bfr(f0.x * inv_hc));
    float a1 = silu_f(bfr(f0.y * inv_hc));
    float a2 = silu_f(bfr(f1.x * inv_hc));
    float a3 = silu_f(bfr(f1.y * inv_hc));
    uint2 au;
    __nv_bfloat162* ap = reinterpret_cast<__nv_bfloat162*>(&au);
    ap[0] = __float22bfloat162_rn(make_float2(a0, a1));
    ap[1] = __float22bfloat162_rn(make_float2(a2, a3));
    *reinterpret_cast<uint2*>(A + (size_t)m * R + c) = au;
}

// Native BF16 SM121a Tensor Core HC down_inject GEMM (M <= 64, 4 warps = 32 rows, KS=16 -> 9*16 = 144 = 3*48 CTAs!).
// Zero-SMEM __ldg X, 2-step ld_cs_u4 prefetch, fused A = silu(D/hc), all 4 warp schedulers fed!
// Strictly row-invariant M=1 == M=2..64 bitwise!
template <int MAX_M, int KS>
__global__ void __launch_bounds__(128) qwen4_hc_down_mma_kernel(
    const __nv_bfloat16* __restrict__ X,     // [M, K] bf16
    const __nv_bfloat16* __restrict__ W,     // [N, K] bf16 (N=260 or 256)
    float* __restrict__ P,                   // [KS, M, N] fp32 partial workspace
    int32_t* __restrict__ CNT,               // [ceil(N/32)] atomic tickets (zero before & after!)
    float* __restrict__ D_out,               // [M, N] fp32
    __nv_bfloat16* __restrict__ A_out,       // [M, R] bf16
    int M, int N, int K, int R, float inv_hc
) {
    constexpr int M_TILES = (MAX_M + 15) / 16;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int t4 = lane & 3;
    int bx = blockIdx.x;
    int sl = blockIdx.y;
    int row0 = bx * 32 + warp * 8;
    int k_slice = K / KS;
    int k0 = sl * k_slice;
    int n_steps = k_slice >> 5;  // 32 bf16 per step = 2 x m16n8k16

    float acc[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;

    bool ok_w = (row0 + group) < N;
    const __nv_bfloat16* w_p = W + (size_t)(ok_w ? (row0 + group) : 0) * K + k0 + t4 * 8;

    auto run_step = [&](int st, uint4 wu) {
        uint32_t b0_0, b1_0, b0_1, b1_1;
        unpack_b64_quad(wu, lane, t4, b0_0, b1_0, b0_1, b1_1);
        int ke = k0 + (st << 5) + t4 * 2;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r0 = mt * 16 + group;
            bool ok0 = (r0 < M);
            const __nv_bfloat16* xp0 = X + (size_t)(ok0 ? r0 : 0) * K + ke;
            uint32_t a0 = ok0 ? __ldg(reinterpret_cast<const uint32_t*>(xp0)) : 0u;
            uint32_t a2 = ok0 ? __ldg(reinterpret_cast<const uint32_t*>(xp0 + 8)) : 0u;
            uint32_t a4 = ok0 ? __ldg(reinterpret_cast<const uint32_t*>(xp0 + 16)) : 0u;
            uint32_t a6 = ok0 ? __ldg(reinterpret_cast<const uint32_t*>(xp0 + 24)) : 0u;
            uint32_t a1 = 0u, a3 = 0u, a5 = 0u, a7 = 0u;
            if constexpr (MAX_M > 8) {
                int r1 = r0 + 8;
                bool ok1 = (r1 < M);
                const __nv_bfloat16* xp1 = X + (size_t)(ok1 ? r1 : 0) * K + ke;
                a1 = ok1 ? __ldg(reinterpret_cast<const uint32_t*>(xp1)) : 0u;
                a3 = ok1 ? __ldg(reinterpret_cast<const uint32_t*>(xp1 + 8)) : 0u;
                a5 = ok1 ? __ldg(reinterpret_cast<const uint32_t*>(xp1 + 16)) : 0u;
                a7 = ok1 ? __ldg(reinterpret_cast<const uint32_t*>(xp1 + 24)) : 0u;
            }
            mma_bf16_m16n8k16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a0, a1, a2, a3, b0_0, b1_0);
            mma_bf16_m16n8k16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a4, a5, a6, a7, b0_1, b1_1);
        }
    };

    uint4 wa_cur = (n_steps > 0 && ok_w) ? ld_cs_u4(w_p) : make_uint4(0, 0, 0, 0);
    uint4 wb_cur = (n_steps >= 2 && ok_w) ? ld_cs_u4(w_p + 32) : make_uint4(0, 0, 0, 0);

#pragma unroll 1
    for (int st = 0; st + 1 < n_steps; st += 2) {
        w_p += 64;
        uint4 wa_nxt = (st + 2 < n_steps && ok_w) ? ld_cs_u4(w_p) : make_uint4(0, 0, 0, 0);
        uint4 wb_nxt = (st + 3 < n_steps && ok_w) ? ld_cs_u4(w_p + 32) : make_uint4(0, 0, 0, 0);
        run_step(st, wa_cur);
        run_step(st + 1, wb_cur);
        wa_cur = wa_nxt;
        wb_cur = wb_nxt;
    }
    if (n_steps & 1) {
        run_step(n_steps - 1, wa_cur);
    }

    int c0 = row0 + t4 * 2;
    int c1 = c0 + 1;
    if constexpr (KS == 1) {
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r0 = mt * 16 + group;
            if (r0 < M) {
                if (c0 < N) {
                    D_out[(size_t)r0 * N + c0] = acc[mt][0];
                    if (c0 < R) A_out[(size_t)r0 * R + c0] = __float2bfloat16_rn(silu_f(bfr(bfr(acc[mt][0]) * inv_hc)));
                }
                if (c1 < N) {
                    D_out[(size_t)r0 * N + c1] = acc[mt][1];
                    if (c1 < R) A_out[(size_t)r0 * R + c1] = __float2bfloat16_rn(silu_f(bfr(bfr(acc[mt][1]) * inv_hc)));
                }
            }
            if constexpr (MAX_M > 8) {
                int r1 = r0 + 8;
                if (r1 < M) {
                    if (c0 < N) {
                        D_out[(size_t)r1 * N + c0] = acc[mt][2];
                        if (c0 < R) A_out[(size_t)r1 * R + c0] = __float2bfloat16_rn(silu_f(bfr(bfr(acc[mt][2]) * inv_hc)));
                    }
                    if (c1 < N) {
                        D_out[(size_t)r1 * N + c1] = acc[mt][3];
                        if (c1 < R) A_out[(size_t)r1 * R + c1] = __float2bfloat16_rn(silu_f(bfr(bfr(acc[mt][3]) * inv_hc)));
                    }
                }
            }
        }
        return;
    }

    float* p_sl = P + (size_t)sl * M * N;
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int r0 = mt * 16 + group;
        if (r0 < M) {
            if (c0 < N) p_sl[(size_t)r0 * N + c0] = acc[mt][0];
            if (c1 < N) p_sl[(size_t)r0 * N + c1] = acc[mt][1];
        }
        if constexpr (MAX_M > 8) {
            int r1 = r0 + 8;
            if (r1 < M) {
                if (c0 < N) p_sl[(size_t)r1 * N + c0] = acc[mt][2];
                if (c1 < N) p_sl[(size_t)r1 * N + c1] = acc[mt][3];
            }
        }
    }

    __shared__ int is_last;
    __threadfence();
    __syncthreads();
    if (tid == 0) is_last = (atomicAdd(CNT + bx, 1) == KS - 1);
    __syncthreads();
    if (!is_last) return;
    __threadfence();

    int col_base = bx * 32;
    int nc = min(32, N - col_base);
    int total = M * nc;
    for (int e = tid; e < total; e += 128) {
        int m = e / nc;
        int nn = col_base + (e - m * nc);
        size_t o = (size_t)m * N + nn;
        float v = __ldcg(P + o);
#pragma unroll
        for (int s = 1; s < KS; ++s) {
            v += __ldcg(P + (size_t)s * M * N + o);
        }
        D_out[o] = v;
        if (nn < R) {
            A_out[(size_t)m * R + nn] = __float2bfloat16_rn(silu_f(bfr(bfr(v) * inv_hc)));
        }
    }
    __syncthreads();
    if (tid == 0) CNT[bx] = 0;
}

// Native BF16 SM121a Tensor Core HC up-projection + sigmoid*n + 4-stream mean (M <= 64, hc=4)!
// Grid (H / 8) = 256 CTAs (5.33 waves!), 4 warps/CTA (warp s = stream s, WARP_NT = 1 -> 8 cols of H, half regs!).
// Strictly row-invariant M=1 == M=2..64 bitwise!
template <int MAX_M>
__global__ void __launch_bounds__(128) qwen4_hc_up_mma_kernel(
    const __nv_bfloat16* __restrict__ A,     // [M, R] bf16
    const __nv_bfloat16* __restrict__ Nn,    // [M, 4*H] bf16
    const __nv_bfloat16* __restrict__ W,     // [4*H, R] bf16
    __nv_bfloat16* __restrict__ X_out,       // [M, H] bf16
    int M, int H, int R, float inv_hc
) {
    constexpr int M_TILES = (MAX_M + 15) / 16;
    extern __shared__ float sm_p[];  // [4][M][8]
    int tid = threadIdx.x;
    int s = tid >> 5;       // stream 0..3
    int lane = tid & 31;
    int group = lane >> 2;
    int t4 = lane & 3;
    int j0 = blockIdx.x * 8;
    if (j0 >= H) return;
    int n_steps = R >> 5;   // 32 bf16 per step = 2 x m16n8k16

    float acc[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;

    int row_base = s * H + j0;
    const __nv_bfloat16* w0_p = W + (size_t)(row_base + group) * R + t4 * 8;

    auto run_step = [&](int st, uint4 u0) {
        uint32_t b0_0, b1_0, b0_1, b1_1;
        unpack_b64_quad(u0, lane, t4, b0_0, b1_0, b0_1, b1_1);
        int ke = (st << 5) + t4 * 2;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r0 = mt * 16 + group;
            bool ok0 = (r0 < M);
            const __nv_bfloat16* ap0 = A + (size_t)(ok0 ? r0 : 0) * R + ke;
            uint32_t a0 = ok0 ? __ldg(reinterpret_cast<const uint32_t*>(ap0)) : 0u;
            uint32_t a2 = ok0 ? __ldg(reinterpret_cast<const uint32_t*>(ap0 + 8)) : 0u;
            uint32_t a4 = ok0 ? __ldg(reinterpret_cast<const uint32_t*>(ap0 + 16)) : 0u;
            uint32_t a6 = ok0 ? __ldg(reinterpret_cast<const uint32_t*>(ap0 + 24)) : 0u;
            uint32_t a1 = 0u, a3 = 0u, a5 = 0u, a7 = 0u;
            if constexpr (MAX_M > 8) {
                int r1 = r0 + 8;
                bool ok1 = (r1 < M);
                const __nv_bfloat16* ap1 = A + (size_t)(ok1 ? r1 : 0) * R + ke;
                a1 = ok1 ? __ldg(reinterpret_cast<const uint32_t*>(ap1)) : 0u;
                a3 = ok1 ? __ldg(reinterpret_cast<const uint32_t*>(ap1 + 8)) : 0u;
                a5 = ok1 ? __ldg(reinterpret_cast<const uint32_t*>(ap1 + 16)) : 0u;
                a7 = ok1 ? __ldg(reinterpret_cast<const uint32_t*>(ap1 + 24)) : 0u;
            }
            mma_bf16_m16n8k16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a0, a1, a2, a3, b0_0, b1_0);
            mma_bf16_m16n8k16(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a4, a5, a6, a7, b0_1, b1_1);
        }
    };

    uint4 u0a = (n_steps > 0) ? ld_cs_u4(w0_p) : make_uint4(0, 0, 0, 0);
    uint4 u0b = (n_steps >= 2) ? ld_cs_u4(w0_p + 32) : make_uint4(0, 0, 0, 0);

#pragma unroll 1
    for (int st = 0; st + 1 < n_steps; st += 2) {
        w0_p += 64;
        uint4 u0a_n = (st + 2 < n_steps) ? ld_cs_u4(w0_p) : make_uint4(0, 0, 0, 0);
        uint4 u0b_n = (st + 3 < n_steps) ? ld_cs_u4(w0_p + 32) : make_uint4(0, 0, 0, 0);
        run_step(st, u0a);
        run_step(st + 1, u0b);
        u0a = u0a_n;
        u0b = u0b_n;
    }
    if (n_steps & 1) {
        run_step(n_steps - 1, u0a);
    }

    int ldn = 4 * H;
    int jj0 = t4 * 2;
    int n_col = s * H + j0 + jj0;
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int r0 = mt * 16 + group;
        if (r0 < M) {
            __nv_bfloat162 n2 = *reinterpret_cast<const __nv_bfloat162*>(Nn + (size_t)r0 * ldn + n_col);
            float2 nf = __bfloat1622float2(n2);
            sm_p[((s * M + r0) * 8) + jj0 + 0] = bfr(bfr(sigm_f(bfr(acc[mt][0]))) * nf.x);
            sm_p[((s * M + r0) * 8) + jj0 + 1] = bfr(bfr(sigm_f(bfr(acc[mt][1]))) * nf.y);
        }
        if constexpr (MAX_M > 8) {
            int r1 = r0 + 8;
            if (r1 < M) {
                __nv_bfloat162 n2 = *reinterpret_cast<const __nv_bfloat162*>(Nn + (size_t)r1 * ldn + n_col);
                float2 nf = __bfloat1622float2(n2);
                sm_p[((s * M + r1) * 8) + jj0 + 0] = bfr(bfr(sigm_f(bfr(acc[mt][2]))) * nf.x);
                sm_p[((s * M + r1) * 8) + jj0 + 1] = bfr(bfr(sigm_f(bfr(acc[mt][3]))) * nf.y);
            }
        }
    }
    __syncthreads();

    int total = M * 4;  // 4 bf162 pairs = 8 columns
    for (int e = tid; e < total; e += 128) {
        int m = e >> 2;
        int jj = (e & 3) << 1;
        float p00 = sm_p[(0 * M + m) * 8 + jj], p10 = sm_p[(1 * M + m) * 8 + jj];
        float p20 = sm_p[(2 * M + m) * 8 + jj], p30 = sm_p[(3 * M + m) * 8 + jj];
        float p01 = sm_p[(0 * M + m) * 8 + jj + 1], p11 = sm_p[(1 * M + m) * 8 + jj + 1];
        float p21 = sm_p[(2 * M + m) * 8 + jj + 1], p31 = sm_p[(3 * M + m) * 8 + jj + 1];
        float v0 = (((p00 + p10) + p20) + p30) * inv_hc;
        float v1 = (((p01 + p11) + p21) + p31) * inv_hc;
        *reinterpret_cast<__nv_bfloat162*>(X_out + (size_t)m * H + j0 + jj) = __float22bfloat162_rn(make_float2(v0, v1));
    }
}

// ============================================================================
// 3. Row-Invariant BF16 GEMV (router_shg [257, 2048], GDN ab [64, 2048])
//    + Fused Softmax Top-8 Renorm + Shared Gate Kernel
// ============================================================================

template <bool OUT_F32>
__global__ void __launch_bounds__(128) qwen4_bf16_gemv_rows_kernel(
    const __nv_bfloat16* __restrict__ X,  // [M, K]
    const __nv_bfloat16* __restrict__ W,  // [N, K]
    void* __restrict__ OUT,               // [M, N] fp32 or bf16
    int M, int N, int K
) {
    // 1 warp per output row, 4 warps/CTA, looping over K in 8-bf16 (uint4) chunks!
    // Strictly row-invariant M=1 == M=64!
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp;
    if (n >= N) return;
    int m0 = blockIdx.y * 8;
    int mc = min(8, M - m0);
    if (mc <= 0) return;

    const __nv_bfloat16* wn = W + (size_t)n * K;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int k = lane * 8; k < K; k += 256) {
        uint4 wu = *reinterpret_cast<const uint4*>(wn + k);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wu);
        float2 wf0 = __bfloat1622float2(w2[0]);
        float2 wf1 = __bfloat1622float2(w2[1]);
        float2 wf2 = __bfloat1622float2(w2[2]);
        float2 wf3 = __bfloat1622float2(w2[3]);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < mc) {
                uint4 xu = *reinterpret_cast<const uint4*>(X + (size_t)(m0 + r) * K + k);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xu);
                float2 xf0 = __bfloat1622float2(x2[0]);
                float2 xf1 = __bfloat1622float2(x2[1]);
                float2 xf2 = __bfloat1622float2(x2[2]);
                float2 xf3 = __bfloat1622float2(x2[3]);
                float a = acc[r];
                a = fmaf(xf0.x, wf0.x, fmaf(xf0.y, wf0.y, a));
                a = fmaf(xf1.x, wf1.x, fmaf(xf1.y, wf1.y, a));
                a = fmaf(xf2.x, wf2.x, fmaf(xf2.y, wf2.y, a));
                a = fmaf(xf3.x, wf3.x, fmaf(xf3.y, wf3.y, a));
                acc[r] = a;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < mc) {
            float s = warp_sum32(acc[r]);
            if (lane == 0) {
                size_t idx = (size_t)(m0 + r) * N + n;
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(OUT)[idx] = s;
                } else {
                    reinterpret_cast<__nv_bfloat16*>(OUT)[idx] = __float2bfloat16_rn(s);
                }
            }
        }
    }
}

// Single-launch Qwen4 Softmax + Top-8 + Renorm + Sigmoid(shared_gate)
// Works on LG [M, E + 1] fp32 OR bf16 (E <= 256, k = 8)!
template <bool LG_IS_F32>
__global__ void __launch_bounds__(128) qwen4_softmax_topk8_shgate_kernel(
    const void* __restrict__ LG,
    int32_t* __restrict__ IDS,     // [M, 8]
    float* __restrict__ WTS,       // [M, 8]
    float* __restrict__ SHG,       // [M]
    int M, int E, int ldl, bool norm_topk
) {
    // 1 warp per token row m, 4 warps/CTA; 256 = 8 * 32 experts in registers!
    int m = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (m >= M) return;
    int lane = threadIdx.x & 31;

    float v[8];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int e = i * 32 + lane;
        float x = -INFINITY;
        if (e < E) {
            if constexpr (LG_IS_F32) {
                x = bfr(reinterpret_cast<const float*>(LG)[(size_t)m * ldl + e]);
            } else {
                x = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(LG)[(size_t)m * ldl + e]);
            }
        }
        v[i] = x;
        mx = fmaxf(mx, x);
    }
    mx = warp_max32(mx);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int e = i * 32 + lane;
        float ev = (e < E) ? ::expf(v[i] - mx) : 0.0f;
        v[i] = ev;
        sum += ev;
    }
    sum = warp_sum32(sum);
    float inv_sum = 1.0f / sum;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int e = i * 32 + lane;
        v[i] = (e < E) ? (v[i] * inv_sum) : -1.0f;
    }

    int32_t sel_id[8];
    float sel_w[8];
    float tot = 0.0f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        float bv = v[0];
        int bi = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            int ei = i * 32 + lane;
            if (v[i] > bv) {
                bv = v[i];
                bi = ei;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        sel_id[s] = bi;
        sel_w[s] = bv;
        tot += bv;
        if ((bi & 31) == lane) {
            v[bi >> 5] = -2.0f;
        }
    }

    if (lane < 8) {
        IDS[(size_t)m * 8 + lane] = sel_id[lane];
        float w = norm_topk ? (sel_w[lane] / tot) : sel_w[lane];
        WTS[(size_t)m * 8 + lane] = bfr(w);
    } else if (lane == 8) {
        float g_raw;
        if constexpr (LG_IS_F32) {
            g_raw = bfr(reinterpret_cast<const float*>(LG)[(size_t)m * ldl + E]);
        } else {
            g_raw = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(LG)[(size_t)m * ldl + E]);
        }
        SHG[m] = bfr(sigm_f(g_raw));
    }
}

// ============================================================================
// 4. Zero-SMEM __ldg NVFP4 MoE Decode + Fused Gated Shared Expert Reduce
//    (E=256, K_top=8, I=512, H=2048, interleaved w13)
// ============================================================================

__global__ void build_expert_map_active_kernel(
    const int32_t* __restrict__ topk_idx,
    int32_t* __restrict__ ex_cnt,
    int32_t* __restrict__ ex_tok,
    int32_t* __restrict__ ex_ms,
    int32_t* __restrict__ active_ex,
    int32_t* __restrict__ active_n,
    int M, int K_top, int E, int CAP
) {
    int tid = threadIdx.x;
    for (int e = tid; e < E; e += 256) ex_cnt[e] = 0;
    __syncthreads();

    int n_pairs = M * K_top;
    for (int p = tid; p < n_pairs; p += 256) {
        int ex = topk_idx[p];
        if (ex >= 0 && ex < E) {
            int slot = atomicAdd(&ex_cnt[ex], 1);
            if (slot < CAP) {
                ex_tok[(size_t)ex * CAP + slot] = p / K_top;
                ex_ms[(size_t)ex * CAP + slot] = p;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int n = 0;
        for (int e = 0; e < E; ++e) {
            if (ex_cnt[e] > CAP) ex_cnt[e] = CAP;
            if (ex_cnt[e] >= 2) active_ex[n++] = e;
        }
        for (int e = 0; e < E; ++e) {
            if (ex_cnt[e] == 1) active_ex[n++] = e;
        }
        active_n[0] = n;
    }
}

template <bool M_IS_ONE>
__global__ void __launch_bounds__(64) qwen4_nvfp4_fc1_ldg_kernel(
    const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_sf, const float* __restrict__ x_rs,
    const int32_t* __restrict__ topk_idx,
    const int32_t* __restrict__ ex_cnt, const int32_t* __restrict__ ex_tok, const int32_t* __restrict__ ex_ms,
    const int32_t* __restrict__ active_ex, const int32_t* __restrict__ active_n,
    const uint8_t* __restrict__ w13, const uint8_t* __restrict__ w13_sf, const float* __restrict__ w13_outer,
    __nv_bfloat16* __restrict__ act_bf16,
    int I, int K, int CAP
) {
    int aidx = blockIdx.y;
    int ex, cnt;
    if constexpr (M_IS_ONE) {
        ex = topk_idx[aidx];
        cnt = 1;
    } else {
        if (aidx >= active_n[0]) return;
        ex = active_ex[aidx];
        cnt = ex_cnt[ex];
    }
    int pair_base = blockIdx.x * 16;  // 2 warps x 8 pairs = 16 pairs/CTA -> 32 * 8 = 256 CTAs at M=1!
    if (pair_base >= I) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int t4 = lane & 3;
    int k_bytes = K >> 1, k_sf = K >> 4, n_steps = K >> 7;

    bool has_r = (group < cnt);
    int tok_g = 0, ms_g = 0;
    float sc_g = 0.0f;
    if (has_r) {
        if constexpr (M_IS_ONE) {
            tok_g = 0;
            ms_g = aidx;
        } else {
            tok_g = ex_tok[(size_t)ex * CAP + group];
            ms_g = ex_ms[(size_t)ex * CAP + group];
        }
        sc_g = x_rs[tok_g] * w13_outer[ex];
    }

    const uint8_t* xq_r = x_q + (size_t)tok_g * k_bytes;
    const uint8_t* xsf_r = x_sf + (size_t)tok_g * k_sf;

    size_t w_ex_off = (size_t)ex * (2 * I) * k_bytes;
    size_t sf_ex_off = (size_t)ex * (2 * I) * k_sf;
    int row0 = (pair_base + warp * 8) * 2;
    const uint8_t* w_r0 = w13 + w_ex_off + (size_t)(row0 + group) * k_bytes;
    const uint8_t* w_r1 = w13 + w_ex_off + (size_t)(row0 + 8 + group) * k_bytes;
    const uint8_t* wsf_r0 = w13_sf + sf_ex_off + (size_t)(row0 + group) * k_sf;
    const uint8_t* wsf_r1 = w13_sf + sf_ex_off + (size_t)(row0 + 8 + group) * k_sf;

    float d00 = 0.f, d01 = 0.f, d02 = 0.f, d03 = 0.f;
    float d10 = 0.f, d11 = 0.f, d12 = 0.f, d13 = 0.f;

    auto run_step = [&](int st, uint4 u0, uint4 u1, uint2 sf0, uint2 sf1) {
        uint32_t b0_0, b1_0, b0_1, b1_1, c0_0, c1_0, c0_1, c1_1;
        unpack_b64_quad(u0, lane, t4, b0_0, b1_0, b0_1, b1_1);
        unpack_b64_quad(u1, lane, t4, c0_0, c1_0, c0_1, c1_1);
        int kb = st * 64, ksf = st * 8;
        {
            uint32_t a0 = has_r ? __ldg(reinterpret_cast<const uint32_t*>(xq_r + kb + t4 * 4)) : 0u;
            uint32_t a2 = has_r ? __ldg(reinterpret_cast<const uint32_t*>(xq_r + kb + 16 + t4 * 4)) : 0u;
            uint32_t sfa = (t4 == 0 && has_r) ? __ldg(reinterpret_cast<const uint32_t*>(xsf_r + ksf)) : 0u;
            mma_nvfp4_m16n8k64(d00, d01, d02, d03, a0, 0u, a2, 0u, b0_0, b1_0, sfa, sf0.x);
            mma_nvfp4_m16n8k64(d10, d11, d12, d13, a0, 0u, a2, 0u, c0_0, c1_0, sfa, sf1.x);
        }
        {
            uint32_t a0 = has_r ? __ldg(reinterpret_cast<const uint32_t*>(xq_r + kb + 32 + t4 * 4)) : 0u;
            uint32_t a2 = has_r ? __ldg(reinterpret_cast<const uint32_t*>(xq_r + kb + 48 + t4 * 4)) : 0u;
            uint32_t sfa = (t4 == 0 && has_r) ? __ldg(reinterpret_cast<const uint32_t*>(xsf_r + ksf + 4)) : 0u;
            mma_nvfp4_m16n8k64(d00, d01, d02, d03, a0, 0u, a2, 0u, b0_1, b1_1, sfa, sf0.y);
            mma_nvfp4_m16n8k64(d10, d11, d12, d13, a0, 0u, a2, 0u, c0_1, c1_1, sfa, sf1.y);
        }
    };

    const uint8_t* w0_p = w_r0 + t4 * 16;
    const uint8_t* w1_p = w_r1 + t4 * 16;
    const uint8_t* s0_p = wsf_r0;
    const uint8_t* s1_p = wsf_r1;

    uint4 u0a = ld_cs_u4(w0_p);
    uint4 u1a = ld_cs_u4(w1_p);
    uint2 sf0a = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p)) : make_uint2(0, 0);
    uint2 sf1a = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p)) : make_uint2(0, 0);
    uint4 u0b = (n_steps >= 2) ? ld_cs_u4(w0_p + 64) : make_uint4(0, 0, 0, 0);
    uint4 u1b = (n_steps >= 2) ? ld_cs_u4(w1_p + 64) : make_uint4(0, 0, 0, 0);
    uint2 sf0b = (n_steps >= 2 && t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p + 8)) : make_uint2(0, 0);
    uint2 sf1b = (n_steps >= 2 && t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p + 8)) : make_uint2(0, 0);

#pragma unroll 1
    for (int step = 0; step + 1 < n_steps; step += 2) {
        w0_p += 128; w1_p += 128; s0_p += 16; s1_p += 16;
        uint4 u0a_n, u1a_n, u0b_n, u1b_n;
        uint2 sf0a_n, sf1a_n, sf0b_n, sf1b_n;
        if (step + 2 < n_steps) {
            u0a_n = ld_cs_u4(w0_p);
            u1a_n = ld_cs_u4(w1_p);
            sf0a_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p)) : make_uint2(0, 0);
            sf1a_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p)) : make_uint2(0, 0);
        }
        if (step + 3 < n_steps) {
            u0b_n = ld_cs_u4(w0_p + 64);
            u1b_n = ld_cs_u4(w1_p + 64);
            sf0b_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p + 8)) : make_uint2(0, 0);
            sf1b_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p + 8)) : make_uint2(0, 0);
        }
        run_step(step, u0a, u1a, sf0a, sf1a);
        run_step(step + 1, u0b, u1b, sf0b, sf1b);
        u0a = u0a_n; u1a = u1a_n; sf0a = sf0a_n; sf1a = sf1a_n;
        u0b = u0b_n; u1b = u1b_n; sf0b = sf0b_n; sf1b = sf1b_n;
    }
    if (n_steps & 1) {
        run_step(n_steps - 1, u0a, u1a, sf0a, sf1a);
    }

    if (has_r) {
        int col0 = pair_base + warp * 8 + t4;
        int col1 = col0 + 4;
        float g0 = d00 * sc_g, u0_v = d01 * sc_g;
        float g1 = d10 * sc_g, u1_v = d11 * sc_g;
        act_bf16[(size_t)ms_g * I + col0] = __float2bfloat16_rn((g0 / (1.0f + __expf(-g0))) * u0_v);
        act_bf16[(size_t)ms_g * I + col1] = __float2bfloat16_rn((g1 / (1.0f + __expf(-g1))) * u1_v);
    }
}

template <bool M_IS_ONE>
__global__ void __launch_bounds__(64) qwen4_nvfp4_fc2_ldg_kernel(
    const uint8_t* __restrict__ act_q, const uint8_t* __restrict__ act_sf, const float* __restrict__ act_rs,
    const int32_t* __restrict__ topk_idx,
    const int32_t* __restrict__ ex_cnt, const int32_t* __restrict__ ex_ms,
    const int32_t* __restrict__ active_ex, const int32_t* __restrict__ active_n,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w2_sf, const float* __restrict__ w2_outer,
    __nv_bfloat16* __restrict__ down_out,
    int H, int I, int CAP
) {
    int aidx = blockIdx.y;
    int ex, cnt;
    if constexpr (M_IS_ONE) {
        ex = topk_idx[aidx];
        cnt = 1;
    } else {
        if (aidx >= active_n[0]) return;
        ex = active_ex[aidx];
        cnt = ex_cnt[ex];
    }
    int h0 = blockIdx.x * 32;  // 2 warps x 16 rows = 32 rows/CTA -> 64 * 8 = 512 CTAs, half regs!
    if (h0 >= H) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int t4 = lane & 3;
    int k_bytes = I >> 1, k_sf = I >> 4, n_steps = I >> 7;

    bool has_r = (group < cnt);
    int ms_g = 0;
    float sc_g = 0.0f;
    if (has_r) {
        ms_g = M_IS_ONE ? aidx : ex_ms[(size_t)ex * CAP + group];
        sc_g = act_rs[ms_g] * w2_outer[ex];
    }

    const uint8_t* aq_r = act_q + (size_t)ms_g * k_bytes;
    const uint8_t* asf_r = act_sf + (size_t)ms_g * k_sf;

    size_t w_ex_off = (size_t)ex * H * k_bytes;
    size_t sf_ex_off = (size_t)ex * H * k_sf;
    int row0 = h0 + warp * 16;
    const uint8_t* w0_p = w2 + w_ex_off + (size_t)(row0 + 0 + group) * k_bytes + t4 * 16;
    const uint8_t* w1_p = w2 + w_ex_off + (size_t)(row0 + 8 + group) * k_bytes + t4 * 16;
    const uint8_t* s0_p = w2_sf + sf_ex_off + (size_t)(row0 + 0 + group) * k_sf;
    const uint8_t* s1_p = w2_sf + sf_ex_off + (size_t)(row0 + 8 + group) * k_sf;

    float d00 = 0.f, d01 = 0.f, d02 = 0.f, d03 = 0.f;
    float d10 = 0.f, d11 = 0.f, d12 = 0.f, d13 = 0.f;

    auto run_step = [&](int st, uint4 u0, uint4 u1, uint2 sf0, uint2 sf1) {
        uint32_t b0_0, b1_0, b0_1, b1_1, c0_0, c1_0, c0_1, c1_1;
        unpack_b64_quad(u0, lane, t4, b0_0, b1_0, b0_1, b1_1);
        unpack_b64_quad(u1, lane, t4, c0_0, c1_0, c0_1, c1_1);
        int kb = st * 64, ksf = st * 8;
        {
            uint32_t a0 = has_r ? __ldg(reinterpret_cast<const uint32_t*>(aq_r + kb + t4 * 4)) : 0u;
            uint32_t a2 = has_r ? __ldg(reinterpret_cast<const uint32_t*>(aq_r + kb + 16 + t4 * 4)) : 0u;
            uint32_t sfa = (t4 == 0 && has_r) ? __ldg(reinterpret_cast<const uint32_t*>(asf_r + ksf)) : 0u;
            mma_nvfp4_m16n8k64(d00, d01, d02, d03, a0, 0u, a2, 0u, b0_0, b1_0, sfa, sf0.x);
            mma_nvfp4_m16n8k64(d10, d11, d12, d13, a0, 0u, a2, 0u, c0_0, c1_0, sfa, sf1.x);
        }
        {
            uint32_t a0 = has_r ? __ldg(reinterpret_cast<const uint32_t*>(aq_r + kb + 32 + t4 * 4)) : 0u;
            uint32_t a2 = has_r ? __ldg(reinterpret_cast<const uint32_t*>(aq_r + kb + 48 + t4 * 4)) : 0u;
            uint32_t sfa = (t4 == 0 && has_r) ? __ldg(reinterpret_cast<const uint32_t*>(asf_r + ksf + 4)) : 0u;
            mma_nvfp4_m16n8k64(d00, d01, d02, d03, a0, 0u, a2, 0u, b0_1, b1_1, sfa, sf0.y);
            mma_nvfp4_m16n8k64(d10, d11, d12, d13, a0, 0u, a2, 0u, c0_1, c1_1, sfa, sf1.y);
        }
    };

    uint4 u0a = ld_cs_u4(w0_p);
    uint4 u1a = ld_cs_u4(w1_p);
    uint2 sf0a = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p)) : make_uint2(0, 0);
    uint2 sf1a = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p)) : make_uint2(0, 0);
    uint4 u0b = (n_steps >= 2) ? ld_cs_u4(w0_p + 64) : make_uint4(0, 0, 0, 0);
    uint4 u1b = (n_steps >= 2) ? ld_cs_u4(w1_p + 64) : make_uint4(0, 0, 0, 0);
    uint2 sf0b = (n_steps >= 2 && t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p + 8)) : make_uint2(0, 0);
    uint2 sf1b = (n_steps >= 2 && t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p + 8)) : make_uint2(0, 0);

#pragma unroll 1
    for (int step = 0; step + 1 < n_steps; step += 2) {
        w0_p += 128; w1_p += 128; s0_p += 16; s1_p += 16;
        uint4 u0a_n, u1a_n, u0b_n, u1b_n;
        uint2 sf0a_n, sf1a_n, sf0b_n, sf1b_n;
        if (step + 2 < n_steps) {
            u0a_n = ld_cs_u4(w0_p);
            u1a_n = ld_cs_u4(w1_p);
            sf0a_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p)) : make_uint2(0, 0);
            sf1a_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p)) : make_uint2(0, 0);
        }
        if (step + 3 < n_steps) {
            u0b_n = ld_cs_u4(w0_p + 64);
            u1b_n = ld_cs_u4(w1_p + 64);
            sf0b_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p + 8)) : make_uint2(0, 0);
            sf1b_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p + 8)) : make_uint2(0, 0);
        }
        run_step(step, u0a, u1a, sf0a, sf1a);
        run_step(step + 1, u0b, u1b, sf0b, sf1b);
        u0a = u0a_n; u1a = u1a_n; sf0a = sf0a_n; sf1a = sf1a_n;
        u0b = u0b_n; u1b = u1b_n; sf0b = sf0b_n; sf1b = sf1b_n;
    }
    if (n_steps & 1) {
        run_step(n_steps - 1, u0a, u1a, sf0a, sf1a);
    }

    if (has_r) {
        int c0 = row0 + t4 * 2;
        int c1 = row0 + 8 + t4 * 2;
        *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms_g * H + c0) =
            __float22bfloat162_rn(make_float2(d00 * sc_g, d01 * sc_g));
        *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms_g * H + c1) =
            __float22bfloat162_rn(make_float2(d10 * sc_g, d11 * sc_g));
    }
}

template <int MAX_C, bool STREAM_W>
__global__ void qwen4_nvfp4_fc1_bf16_kernel(
    const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_sf, const float* __restrict__ x_rs,
    const int32_t* __restrict__ ex_cnt, const int32_t* __restrict__ ex_tok, const int32_t* __restrict__ ex_ms,
    const int32_t* __restrict__ active_ex, const int32_t* __restrict__ active_n,
    const uint8_t* __restrict__ w13, const uint8_t* __restrict__ w13_sf, const float* __restrict__ w13_outer,
    __nv_bfloat16* __restrict__ act_bf16,
    int I, int K, int CAP
) {
    constexpr int MT = (MAX_C + 15) / 16;
    int aidx = blockIdx.y;
    if (aidx >= active_n[0]) return;
    int ex = active_ex[aidx];
    int cnt = ex_cnt[ex];
    int pair_base = blockIdx.x * 32;
    if (pair_base >= I) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int t4 = lane & 3;
    int k_bytes = K >> 1, k_stride = k_bytes + 16, k_sf = K >> 4, n_steps = K >> 7;

    extern __shared__ uint8_t smem[];
    uint8_t* smA = smem;
    uint8_t* smSFA = smA + MAX_C * k_stride;
    __shared__ int32_t sh_tok[MAX_C];
    __shared__ int32_t sh_ms[MAX_C];
    __shared__ float sh_rs[MAX_C];

    size_t w_ex_off = (size_t)ex * (2 * I) * k_bytes;
    size_t sf_ex_off = (size_t)ex * (2 * I) * k_sf;
    float outer = w13_outer[ex];

    int row0 = (pair_base + warp * 8) * 2;
    const uint8_t* w_r0 = w13 + w_ex_off + (size_t)(row0 + group) * k_bytes;
    const uint8_t* w_r1 = w13 + w_ex_off + (size_t)(row0 + 8 + group) * k_bytes;
    const uint8_t* wsf_r0 = w13_sf + sf_ex_off + (size_t)(row0 + group) * k_sf;
    const uint8_t* wsf_r1 = w13_sf + sf_ex_off + (size_t)(row0 + 8 + group) * k_sf;

    auto load_u4 = [](const void* p) -> uint4 {
        return STREAM_W ? ld_cs_u4(p) : __ldg(reinterpret_cast<const uint4*>(p));
    };

    for (int base = 0; base < cnt; base += MAX_C) {
        int n_c = cnt - base;
        if (n_c > MAX_C) n_c = MAX_C;
        if (tid < MAX_C) {
            if (tid < n_c) {
                int tok = ex_tok[(size_t)ex * CAP + base + tid];
                int ms = ex_ms[(size_t)ex * CAP + base + tid];
                sh_tok[tid] = tok;
                sh_ms[tid] = ms;
                sh_rs[tid] = x_rs[tok] * outer;
            } else {
                sh_tok[tid] = -1; sh_ms[tid] = -1; sh_rs[tid] = 0.0f;
            }
        }
        __syncthreads();

        int a_u4_row = k_bytes >> 4;
        int total_a_u4 = n_c * a_u4_row;
        for (int idx = tid; idx < total_a_u4; idx += 128) {
            int r = idx / a_u4_row, c4 = idx - r * a_u4_row;
            int tok = sh_tok[r];
            *reinterpret_cast<uint4*>(smA + r * k_stride + (c4 << 4)) =
                *reinterpret_cast<const uint4*>(x_q + (size_t)tok * k_bytes + (c4 << 4));
        }
        int total_sf = n_c * (k_sf >> 2);
        for (int idx = tid; idx < total_sf; idx += 128) {
            int r = idx / (k_sf >> 2), c4 = idx - r * (k_sf >> 2);
            int tok = sh_tok[r];
            *reinterpret_cast<uint32_t*>(smSFA + r * k_sf + (c4 << 2)) =
                *reinterpret_cast<const uint32_t*>(x_sf + (size_t)tok * k_sf + (c4 << 2));
        }
        __syncthreads();

        float d0[MT][4], d1[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            d0[mt][0] = 0.f; d0[mt][1] = 0.f; d0[mt][2] = 0.f; d0[mt][3] = 0.f;
            d1[mt][0] = 0.f; d1[mt][1] = 0.f; d1[mt][2] = 0.f; d1[mt][3] = 0.f;
        }

        auto run_step = [&](int st, uint4 u0, uint4 u1, uint2 sf0, uint2 sf1) {
            uint32_t b0_0, b1_0, b0_1, b1_1, c0_0, c1_0, c0_1, c1_1;
            unpack_b64_quad(u0, lane, t4, b0_0, b1_0, b0_1, b1_1);
            unpack_b64_quad(u1, lane, t4, c0_0, c1_0, c0_1, c1_1);
            int kb = st * 64, ksf = st * 8;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int r0 = mt * 16 + group;
                int r1 = r0 + 8;
                if (mt == 0 || (mt * 16) < n_c) {
                    const uint8_t* a_r0 = smA + r0 * k_stride + kb;
                    const uint8_t* a_r1 = (MAX_C > 8) ? (smA + r1 * k_stride + kb) : a_r0;
                    {
                        uint32_t a0 = (r0 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r0 + t4 * 4) : 0u;
                        uint32_t a1 = (MAX_C > 8 && r1 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r1 + t4 * 4) : 0u;
                        uint32_t a2 = (r0 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r0 + 16 + t4 * 4) : 0u;
                        uint32_t a3 = (MAX_C > 8 && r1 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r1 + 16 + t4 * 4) : 0u;
                        uint32_t sfa = (t4 == 0 && r0 < n_c) ? *reinterpret_cast<const uint32_t*>(smSFA + r0 * k_sf + ksf)
                                     : ((MAX_C > 8 && t4 == 1 && r1 < n_c) ? *reinterpret_cast<const uint32_t*>(smSFA + r1 * k_sf + ksf) : 0u);
                        mma_nvfp4_m16n8k64(d0[mt][0], d0[mt][1], d0[mt][2], d0[mt][3], a0, a1, a2, a3, b0_0, b1_0, sfa, sf0.x);
                        mma_nvfp4_m16n8k64(d1[mt][0], d1[mt][1], d1[mt][2], d1[mt][3], a0, a1, a2, a3, c0_0, c1_0, sfa, sf1.x);
                    }
                    {
                        uint32_t a0 = (r0 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r0 + 32 + t4 * 4) : 0u;
                        uint32_t a1 = (MAX_C > 8 && r1 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r1 + 32 + t4 * 4) : 0u;
                        uint32_t a2 = (r0 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r0 + 48 + t4 * 4) : 0u;
                        uint32_t a3 = (MAX_C > 8 && r1 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r1 + 48 + t4 * 4) : 0u;
                        uint32_t sfa = (t4 == 0 && r0 < n_c) ? *reinterpret_cast<const uint32_t*>(smSFA + r0 * k_sf + ksf + 4)
                                     : ((MAX_C > 8 && t4 == 1 && r1 < n_c) ? *reinterpret_cast<const uint32_t*>(smSFA + r1 * k_sf + ksf + 4) : 0u);
                        mma_nvfp4_m16n8k64(d0[mt][0], d0[mt][1], d0[mt][2], d0[mt][3], a0, a1, a2, a3, b0_1, b1_1, sfa, sf0.y);
                        mma_nvfp4_m16n8k64(d1[mt][0], d1[mt][1], d1[mt][2], d1[mt][3], a0, a1, a2, a3, c0_1, c1_1, sfa, sf1.y);
                    }
                }
            }
        };

        const uint8_t* w0_p = w_r0 + t4 * 16;
        const uint8_t* w1_p = w_r1 + t4 * 16;
        const uint8_t* s0_p = wsf_r0;
        const uint8_t* s1_p = wsf_r1;
        uint4 u0a = load_u4(w0_p);
        uint4 u1a = load_u4(w1_p);
        uint2 sf0a = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p)) : make_uint2(0, 0);
        uint2 sf1a = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p)) : make_uint2(0, 0);
        uint4 u0b = (n_steps >= 2) ? load_u4(w0_p + 64) : make_uint4(0, 0, 0, 0);
        uint4 u1b = (n_steps >= 2) ? load_u4(w1_p + 64) : make_uint4(0, 0, 0, 0);
        uint2 sf0b = (n_steps >= 2 && t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p + 8)) : make_uint2(0, 0);
        uint2 sf1b = (n_steps >= 2 && t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p + 8)) : make_uint2(0, 0);

#pragma unroll 1
        for (int step = 0; step + 1 < n_steps; step += 2) {
            w0_p += 128; w1_p += 128; s0_p += 16; s1_p += 16;
            uint4 u0a_n, u1a_n, u0b_n, u1b_n;
            uint2 sf0a_n, sf1a_n, sf0b_n, sf1b_n;
            if (step + 2 < n_steps) {
                u0a_n = load_u4(w0_p);
                u1a_n = load_u4(w1_p);
                sf0a_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p)) : make_uint2(0, 0);
                sf1a_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p)) : make_uint2(0, 0);
            }
            if (step + 3 < n_steps) {
                u0b_n = load_u4(w0_p + 64);
                u1b_n = load_u4(w1_p + 64);
                sf0b_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p + 8)) : make_uint2(0, 0);
                sf1b_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p + 8)) : make_uint2(0, 0);
            }
            run_step(step, u0a, u1a, sf0a, sf1a);
            run_step(step + 1, u0b, u1b, sf0b, sf1b);
            u0a = u0a_n; u1a = u1a_n; sf0a = sf0a_n; sf1a = sf1a_n;
            u0b = u0b_n; u1b = u1b_n; sf0b = sf0b_n; sf1b = sf1b_n;
        }
        if (n_steps & 1) {
            run_step(n_steps - 1, u0a, u1a, sf0a, sf1a);
        }

        int col0 = pair_base + warp * 8 + t4;
        int col1 = col0 + 4;
        auto swiglu = [](float g, float u) -> __nv_bfloat16 {
            return __float2bfloat16_rn((g / (1.0f + __expf(-g))) * u);
        };
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int r0 = mt * 16 + group;
            if (r0 < n_c) {
                int ms0 = sh_ms[r0];
                float sc0 = sh_rs[r0];
                act_bf16[(size_t)ms0 * I + col0] = swiglu(d0[mt][0] * sc0, d0[mt][1] * sc0);
                act_bf16[(size_t)ms0 * I + col1] = swiglu(d1[mt][0] * sc0, d1[mt][1] * sc0);
            }
            if constexpr (MAX_C > 8) {
                int r1 = r0 + 8;
                if (r1 < n_c) {
                    int ms1 = sh_ms[r1];
                    float sc1 = sh_rs[r1];
                    act_bf16[(size_t)ms1 * I + col0] = swiglu(d0[mt][2] * sc1, d0[mt][3] * sc1);
                    act_bf16[(size_t)ms1 * I + col1] = swiglu(d1[mt][2] * sc1, d1[mt][3] * sc1);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void quant_nvfp4_512_46_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ sf_out,
    float* __restrict__ row_scale,
    int N_pairs
) {
    int row = blockIdx.x;
    if (row >= N_pairs) return;
    int lane = threadIdx.x;
    const __nv_bfloat16* xr = x + (size_t)row * 512 + lane * 16;
    uint4 u0 = *reinterpret_cast<const uint4*>(xr);
    uint4 u1 = *reinterpret_cast<const uint4*>(xr + 8);
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&u1);

    float v[16];
    float gmax = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(p0[j]);
        float2 f1 = __bfloat1622float2(p1[j]);
        v[2 * j] = f0.x; v[2 * j + 1] = f0.y;
        v[8 + 2 * j] = f1.x; v[8 + 2 * j + 1] = f1.y;
        gmax = fmaxf(gmax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
        gmax = fmaxf(gmax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
    }
    float rmax = warp_max32(gmax);
    float rs = (rmax > 0.0f) ? (rmax / (448.0f * 6.0f)) : 1.0f;
    if (lane == 0) row_scale[row] = rs;
    float inv_rs = 1.0f / rs;

    float raw_sf6 = (gmax * (1.0f / 6.0f)) * inv_rs;
    uint8_t sf_b = encode_e4m3_pos(fminf(raw_sf6, 448.0f));
    float eff6 = decode_e4m3(sf_b) * rs;
    float inv6 = (eff6 > 0.0f) ? (1.0f / eff6) : 0.0f;
    alignas(8) uint8_t pk[8];
    float mae6 = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint8_t b = quant_e2m1x2(v[2 * j] * inv6, v[2 * j + 1] * inv6);
        pk[j] = b;
        float2 d2 = decode_e2m1x2_f32(b);
        mae6 += fabsf(v[2 * j] - d2.x * eff6) + fabsf(v[2 * j + 1] - d2.y * eff6);
    }
    float raw_sf4 = (gmax * 0.25f) * inv_rs;
    if (gmax > 0.0f && raw_sf4 <= 448.0f) {
        uint8_t sf4_b = encode_e4m3_pos(raw_sf4);
        float eff4 = decode_e4m3(sf4_b) * rs;
        if (eff4 > 0.0f) {
            float inv4 = 1.0f / eff4;
            alignas(8) uint8_t pk4[8];
            float mae4 = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t b = quant_e2m1x2(v[2 * j] * inv4, v[2 * j + 1] * inv4);
                pk4[j] = b;
                float2 d2 = decode_e2m1x2_f32(b);
                mae4 += fabsf(v[2 * j] - d2.x * eff4) + fabsf(v[2 * j + 1] - d2.y * eff4);
            }
            if (mae4 < mae6) {
                sf_b = sf4_b;
#pragma unroll
                for (int j = 0; j < 8; ++j) pk[j] = pk4[j];
            }
        }
    }
    sf_out[(size_t)row * 32 + lane] = sf_b;
    uint32_t pk_lo = (uint32_t)pk[0] | ((uint32_t)pk[1] << 8) | ((uint32_t)pk[2] << 16) | ((uint32_t)pk[3] << 24);
    uint32_t pk_hi = (uint32_t)pk[4] | ((uint32_t)pk[5] << 8) | ((uint32_t)pk[6] << 16) | ((uint32_t)pk[7] << 24);
    *reinterpret_cast<uint2*>(q_out + (size_t)row * 256 + lane * 8) = make_uint2(pk_lo, pk_hi);
}

template <int MAX_C, bool STREAM_W>
__global__ void qwen4_nvfp4_fc2_kernel(
    const uint8_t* __restrict__ act_q, const uint8_t* __restrict__ act_sf, const float* __restrict__ act_rs,
    const int32_t* __restrict__ ex_cnt, const int32_t* __restrict__ ex_ms,
    const int32_t* __restrict__ active_ex, const int32_t* __restrict__ active_n,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w2_sf, const float* __restrict__ w2_outer,
    __nv_bfloat16* __restrict__ down_out,
    int H, int I, int CAP
) {
    constexpr int MT = (MAX_C + 15) / 16;
    int aidx = blockIdx.y;
    if (aidx >= active_n[0]) return;
    int ex = active_ex[aidx];
    int cnt = ex_cnt[ex];
    int h0 = blockIdx.x * 64;
    if (h0 >= H) return;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int t4 = lane & 3;
    int k_bytes = I >> 1, k_stride = k_bytes + 16, k_sf = I >> 4, n_steps = I >> 7;

    extern __shared__ uint8_t smem[];
    uint8_t* smA = smem;
    uint8_t* smSFA = smA + MAX_C * k_stride;
    __shared__ int32_t sh_ms[MAX_C];
    __shared__ float sh_rs[MAX_C];

    size_t w_ex_off = (size_t)ex * H * k_bytes;
    size_t sf_ex_off = (size_t)ex * H * k_sf;
    float outer = w2_outer[ex];

    int row0 = h0 + warp * 16;
    const uint8_t* w_r0 = w2 + w_ex_off + (size_t)(row0 + group) * k_bytes;
    const uint8_t* w_r1 = w2 + w_ex_off + (size_t)(row0 + 8 + group) * k_bytes;
    const uint8_t* wsf_r0 = w2_sf + sf_ex_off + (size_t)(row0 + group) * k_sf;
    const uint8_t* wsf_r1 = w2_sf + sf_ex_off + (size_t)(row0 + 8 + group) * k_sf;

    auto load_u4 = [](const void* p) -> uint4 {
        return STREAM_W ? ld_cs_u4(p) : __ldg(reinterpret_cast<const uint4*>(p));
    };

    for (int base = 0; base < cnt; base += MAX_C) {
        int n_c = cnt - base;
        if (n_c > MAX_C) n_c = MAX_C;
        if (tid < MAX_C) {
            if (tid < n_c) {
                int ms = ex_ms[(size_t)ex * CAP + base + tid];
                sh_ms[tid] = ms;
                sh_rs[tid] = act_rs[ms] * outer;
            } else {
                sh_ms[tid] = -1; sh_rs[tid] = 0.0f;
            }
        }
        __syncthreads();

        int a_u4_row = k_bytes >> 4;
        int total_a_u4 = n_c * a_u4_row;
        for (int idx = tid; idx < total_a_u4; idx += 128) {
            int r = idx / a_u4_row, c4 = idx - r * a_u4_row;
            int ms = sh_ms[r];
            *reinterpret_cast<uint4*>(smA + r * k_stride + (c4 << 4)) =
                *reinterpret_cast<const uint4*>(act_q + (size_t)ms * k_bytes + (c4 << 4));
        }
        int total_sf = n_c * (k_sf >> 2);
        for (int idx = tid; idx < total_sf; idx += 128) {
            int r = idx / (k_sf >> 2), c4 = idx - r * (k_sf >> 2);
            int ms = sh_ms[r];
            *reinterpret_cast<uint32_t*>(smSFA + r * k_sf + (c4 << 2)) =
                *reinterpret_cast<const uint32_t*>(act_sf + (size_t)ms * k_sf + (c4 << 2));
        }
        __syncthreads();

        float d0[MT][4], d1[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            d0[mt][0] = 0.f; d0[mt][1] = 0.f; d0[mt][2] = 0.f; d0[mt][3] = 0.f;
            d1[mt][0] = 0.f; d1[mt][1] = 0.f; d1[mt][2] = 0.f; d1[mt][3] = 0.f;
        }

        auto run_step = [&](int st, uint4 u0, uint4 u1, uint2 sf0, uint2 sf1) {
            uint32_t b0_0, b1_0, b0_1, b1_1, c0_0, c1_0, c0_1, c1_1;
            unpack_b64_quad(u0, lane, t4, b0_0, b1_0, b0_1, b1_1);
            unpack_b64_quad(u1, lane, t4, c0_0, c1_0, c0_1, c1_1);
            int kb = st * 64, ksf = st * 8;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int r0 = mt * 16 + group;
                int r1 = r0 + 8;
                if (mt == 0 || (mt * 16) < n_c) {
                    const uint8_t* a_r0 = smA + r0 * k_stride + kb;
                    const uint8_t* a_r1 = (MAX_C > 8) ? (smA + r1 * k_stride + kb) : a_r0;
                    {
                        uint32_t a0 = (r0 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r0 + t4 * 4) : 0u;
                        uint32_t a1 = (MAX_C > 8 && r1 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r1 + t4 * 4) : 0u;
                        uint32_t a2 = (r0 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r0 + 16 + t4 * 4) : 0u;
                        uint32_t a3 = (MAX_C > 8 && r1 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r1 + 16 + t4 * 4) : 0u;
                        uint32_t sfa = (t4 == 0 && r0 < n_c) ? *reinterpret_cast<const uint32_t*>(smSFA + r0 * k_sf + ksf)
                                     : ((MAX_C > 8 && t4 == 1 && r1 < n_c) ? *reinterpret_cast<const uint32_t*>(smSFA + r1 * k_sf + ksf) : 0u);
                        mma_nvfp4_m16n8k64(d0[mt][0], d0[mt][1], d0[mt][2], d0[mt][3], a0, a1, a2, a3, b0_0, b1_0, sfa, sf0.x);
                        mma_nvfp4_m16n8k64(d1[mt][0], d1[mt][1], d1[mt][2], d1[mt][3], a0, a1, a2, a3, c0_0, c1_0, sfa, sf1.x);
                    }
                    {
                        uint32_t a0 = (r0 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r0 + 32 + t4 * 4) : 0u;
                        uint32_t a1 = (MAX_C > 8 && r1 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r1 + 32 + t4 * 4) : 0u;
                        uint32_t a2 = (r0 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r0 + 48 + t4 * 4) : 0u;
                        uint32_t a3 = (MAX_C > 8 && r1 < n_c) ? *reinterpret_cast<const uint32_t*>(a_r1 + 48 + t4 * 4) : 0u;
                        uint32_t sfa = (t4 == 0 && r0 < n_c) ? *reinterpret_cast<const uint32_t*>(smSFA + r0 * k_sf + ksf + 4)
                                     : ((MAX_C > 8 && t4 == 1 && r1 < n_c) ? *reinterpret_cast<const uint32_t*>(smSFA + r1 * k_sf + ksf + 4) : 0u);
                        mma_nvfp4_m16n8k64(d0[mt][0], d0[mt][1], d0[mt][2], d0[mt][3], a0, a1, a2, a3, b0_1, b1_1, sfa, sf0.y);
                        mma_nvfp4_m16n8k64(d1[mt][0], d1[mt][1], d1[mt][2], d1[mt][3], a0, a1, a2, a3, c0_1, c1_1, sfa, sf1.y);
                    }
                }
            }
        };

        const uint8_t* w0_p = w_r0 + t4 * 16;
        const uint8_t* w1_p = w_r1 + t4 * 16;
        const uint8_t* s0_p = wsf_r0;
        const uint8_t* s1_p = wsf_r1;
        uint4 u0a = load_u4(w0_p);
        uint4 u1a = load_u4(w1_p);
        uint2 sf0a = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p)) : make_uint2(0, 0);
        uint2 sf1a = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p)) : make_uint2(0, 0);
        uint4 u0b = (n_steps >= 2) ? load_u4(w0_p + 64) : make_uint4(0, 0, 0, 0);
        uint4 u1b = (n_steps >= 2) ? load_u4(w1_p + 64) : make_uint4(0, 0, 0, 0);
        uint2 sf0b = (n_steps >= 2 && t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p + 8)) : make_uint2(0, 0);
        uint2 sf1b = (n_steps >= 2 && t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p + 8)) : make_uint2(0, 0);

#pragma unroll 1
        for (int step = 0; step + 1 < n_steps; step += 2) {
            w0_p += 128; w1_p += 128; s0_p += 16; s1_p += 16;
            uint4 u0a_n, u1a_n, u0b_n, u1b_n;
            uint2 sf0a_n, sf1a_n, sf0b_n, sf1b_n;
            if (step + 2 < n_steps) {
                u0a_n = load_u4(w0_p);
                u1a_n = load_u4(w1_p);
                sf0a_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p)) : make_uint2(0, 0);
                sf1a_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p)) : make_uint2(0, 0);
            }
            if (step + 3 < n_steps) {
                u0b_n = load_u4(w0_p + 64);
                u1b_n = load_u4(w1_p + 64);
                sf0b_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p + 8)) : make_uint2(0, 0);
                sf1b_n = (t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p + 8)) : make_uint2(0, 0);
            }
            run_step(step, u0a, u1a, sf0a, sf1a);
            run_step(step + 1, u0b, u1b, sf0b, sf1b);
            u0a = u0a_n; u1a = u1a_n; sf0a = sf0a_n; sf1a = sf1a_n;
            u0b = u0b_n; u1b = u1b_n; sf0b = sf0b_n; sf1b = sf1b_n;
        }
        if (n_steps & 1) {
            run_step(n_steps - 1, u0a, u1a, sf0a, sf1a);
        }

        int c0 = row0 + t4 * 2;
        int c1 = row0 + 8 + t4 * 2;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int r0 = mt * 16 + group;
            if (r0 < n_c) {
                int ms0 = sh_ms[r0];
                float sc0 = sh_rs[r0];
                *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms0 * H + c0) =
                    __float22bfloat162_rn(make_float2(d0[mt][0] * sc0, d0[mt][1] * sc0));
                *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms0 * H + c1) =
                    __float22bfloat162_rn(make_float2(d1[mt][0] * sc0, d1[mt][1] * sc0));
            }
            if constexpr (MAX_C > 8) {
                int r1 = r0 + 8;
                if (r1 < n_c) {
                    int ms1 = sh_ms[r1];
                    float sc1 = sh_rs[r1];
                    *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms1 * H + c0) =
                        __float22bfloat162_rn(make_float2(d0[mt][2] * sc1, d0[mt][3] * sc1));
                    *reinterpret_cast<__nv_bfloat162*>(down_out + (size_t)ms1 * H + c1) =
                        __float22bfloat162_rn(make_float2(d1[mt][2] * sc1, d1[mt][3] * sc1));
                }
            }
        }
        __syncthreads();
    }
}

// Deterministic ascending expert-id weighted reduce + fused gated shared_out (shg[m] * shared_out[m, c])!
template <bool HAS_SHARED>
__global__ void qwen4_moe_weighted_reduce_gated_shared_kernel(
    const __nv_bfloat16* __restrict__ down_bf16,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ shg,
    __nv_bfloat16* __restrict__ out,
    int H, int K_top
) {
    int m = blockIdx.x;
    int chunk = blockIdx.y;
    int lane = threadIdx.x;

    __shared__ int32_t sh_order[16];
    __shared__ float sh_w[16];
    if (lane == 0) {
        int32_t ids[16];
        int32_t ord[16];
        for (int s = 0; s < K_top; ++s) {
            ids[s] = topk_idx[(size_t)m * K_top + s];
            ord[s] = s;
        }
        for (int i = 1; i < K_top; ++i) {
            int key_id = ids[i];
            int key_o = ord[i];
            int j = i - 1;
            while (j >= 0 && ids[j] > key_id) {
                ids[j + 1] = ids[j];
                ord[j + 1] = ord[j];
                --j;
            }
            ids[j + 1] = key_id;
            ord[j + 1] = key_o;
        }
        for (int s = 0; s < K_top; ++s) {
            sh_order[s] = ord[s];
            sh_w[s] = topk_w[(size_t)m * K_top + ord[s]];
        }
    }
    __syncwarp();

    int h8 = H >> 3;
    int i = chunk * 32 + lane;
    if (i < h8) {
        int off = i * 8;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < K_top; ++s) {
            int ms = m * K_top + sh_order[s];
            float w = sh_w[s];
            uint4 du = *reinterpret_cast<const uint4*>(down_bf16 + (size_t)ms * H + off);
            const __nv_bfloat162* d2 = reinterpret_cast<const __nv_bfloat162*>(&du);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 df = __bfloat1622float2(d2[j]);
                acc[2 * j] = fmaf(df.x, w, acc[2 * j]);
                acc[2 * j + 1] = fmaf(df.y, w, acc[2 * j + 1]);
            }
        }
        uint4 ou;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ou);
        if constexpr (HAS_SHARED) {
            float sg = shg[m];
            uint4 su = *reinterpret_cast<const uint4*>(shared_out + (size_t)m * H + off);
            const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&su);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 sf = __bfloat1622float2(s2[j]);
                float y0 = bfr(acc[2 * j]) + bfr(sf.x * sg);
                float y1 = bfr(acc[2 * j + 1]) + bfr(sf.y * sg);
                op[j] = __float22bfloat162_rn(make_float2(y0, y1));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                op[j] = __float22bfloat162_rn(make_float2(acc[2 * j], acc[2 * j + 1]));
            }
        }
        *reinterpret_cast<uint4*>(out + (size_t)m * H + off) = ou;
    }
}

// Prefill FlashInfer MoE gather-reduce + fused gated shared_out
__global__ void qwen4_fi_gather_reduce_gated_shared_kernel(
    const __nv_bfloat16* __restrict__ down_sorted,
    const int32_t* __restrict__ pair_to_dst,
    const float* __restrict__ topk_w,
    const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ shg,
    __nv_bfloat16* __restrict__ out,
    int M, int H, int K_top
) {
    int m = blockIdx.x;
    int tid = threadIdx.x;
    int h8 = H >> 3;
    float sg = shg[m];
    int dsts[8];
    float ws[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (s < K_top) {
            dsts[s] = pair_to_dst[(size_t)m * K_top + s];
            ws[s] = topk_w[(size_t)m * K_top + s];
        }
    }
    for (int i = tid; i < h8; i += blockDim.x) {
        int off = i * 8;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < K_top; ++s) {
            uint4 du = *reinterpret_cast<const uint4*>(down_sorted + (size_t)dsts[s] * H + off);
            const __nv_bfloat162* d2 = reinterpret_cast<const __nv_bfloat162*>(&du);
            float w = ws[s];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 df = __bfloat1622float2(d2[j]);
                acc[2 * j] = fmaf(df.x, w, acc[2 * j]);
                acc[2 * j + 1] = fmaf(df.y, w, acc[2 * j + 1]);
            }
        }
        uint4 su = *reinterpret_cast<const uint4*>(shared_out + (size_t)m * H + off);
        const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&su);
        uint4 ou;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ou);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 sf = __bfloat1622float2(s2[j]);
            op[j] = __float22bfloat162_rn(make_float2(
                bfr(acc[2 * j]) + bfr(sf.x * sg),
                bfr(acc[2 * j + 1]) + bfr(sf.y * sg)
            ));
        }
        *reinterpret_cast<uint4*>(out + (size_t)m * H + off) = ou;
    }
}

// ============================================================================
// 5. GDN Multi-Lane (with optional conv shift) & Vectorized Chunk Prefill
// ============================================================================

// Multi-lane gdn_pre supporting BOTH verify (shift=0) AND joint plain M=1 (shift=1)!
// Entry E[z] = [x, ldx, conv_state, src, y, ldy, ab, ldab, g, beta, M, shift, 0...] (16 int64 fields)
__global__ void __launch_bounds__(256) qwen4_gdn_pre_multi_kernel(
    const int64_t* __restrict__ E,
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ ALOG,
    const float* __restrict__ DTB,
    int C, int nC, int H
) {
    const int64_t* e = E + (size_t)blockIdx.z * 16;
    const int m = blockIdx.y;
    if (m >= (int)e[10]) return;
    const __nv_bfloat16* X = reinterpret_cast<const __nv_bfloat16*>(e[0]);
    const int ldx = (int)e[1];
    __nv_bfloat16* CS = reinterpret_cast<__nv_bfloat16*>(e[2]);
    const int* SRC = reinterpret_cast<const int*>(e[3]);
    __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(e[4]);
    const int ldy = (int)e[5];
    const __nv_bfloat16* AB = reinterpret_cast<const __nv_bfloat16*>(e[6]);
    const int ldab = (int)e[7];
    float* G = reinterpret_cast<float*>(e[8]);
    float* BETA = reinterpret_cast<float*>(e[9]);
    const int shift = (int)e[11];

    if ((int)blockIdx.x == nC) {
        const int h = threadIdx.x;
        if (h >= H) return;
        const float a = __bfloat162float(AB[(size_t)m * ldab + h]);
        const float b = __bfloat162float(AB[(size_t)m * ldab + H + h]);
        const float x = a + DTB[h];
        const float sp = x > 20.0f ? x : ::logf(1.0f + ::expf(x));
        G[(size_t)m * H + h] = -::expf(ALOG[h]) * sp;
        BETA[(size_t)m * H + h] = 1.0f / (1.0f + ::expf(-b));
        return;
    }
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    const __nv_bfloat16 x_bf = X[(size_t)m * ldx + c];
    const float x = __bfloat162float(x_bf);
    float tap[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int s = SRC[m * 3 + j];
        tap[j] = s >= 0 ? __bfloat162float(X[(size_t)s * ldx + c]) : __bfloat162float(CS[(size_t)c * 3 + (-1 - s)]);
    }
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) acc = fmaf(tap[j], __bfloat162float(W[(size_t)c * 4 + j]), acc);
    acc = fmaf(x, __bfloat162float(W[(size_t)c * 4 + 3]), acc);
    Y[(size_t)m * ldy + c] = __float2bfloat16_rn(acc / (1.0f + ::expf(-acc)));
    if (shift) {
        const __nv_bfloat16 s1 = CS[(size_t)c * 3 + 1];
        const __nv_bfloat16 s2 = CS[(size_t)c * 3 + 2];
        CS[(size_t)c * 3 + 0] = s1;
        CS[(size_t)c * 3 + 1] = s2;
        CS[(size_t)c * 3 + 2] = x_bf;
    }
}

// Fast sliding-window chunk prefill GDN conv + SiLU + gates + optional fused exact bf16-rounded Q/K L2-norm!
// Grid (nC + 1, ceil(M / 16)), Block 256: 4x less DRAM traffic and 16x fewer CTAs than per-row gdn_pre!
__global__ void __launch_bounds__(256) qwen4_gdn_pre_chunk_kernel(
    const __nv_bfloat16* __restrict__ X,   // [M, ldx]
    __nv_bfloat16* __restrict__ CS,        // [C, 3] (read old state, updated in-place by shift kernel)
    const __nv_bfloat16* __restrict__ W,   // [C, 4]
    __nv_bfloat16* __restrict__ Y,         // [M, C]
    const __nv_bfloat16* __restrict__ AB,  // [M, ldab]
    const float* __restrict__ ALOG,        // [H]
    const float* __restrict__ DTB,         // [H]
    float* __restrict__ G,                 // [M, H]
    float* __restrict__ BETA,              // [M, H]
    int M, int C, int nC, int ldx, int ldab, int H, int l2_limit
) {
    const int m0 = blockIdx.y * 16;
    const int m1 = min(M, m0 + 16);
    if ((int)blockIdx.x == nC) {
        int total = (m1 - m0) * H;
        for (int idx = threadIdx.x; idx < total; idx += 256) {
            int dm = idx / H;
            int h = idx - dm * H;
            int m = m0 + dm;
            float a = __bfloat162float(AB[(size_t)m * ldab + h]);
            float b = __bfloat162float(AB[(size_t)m * ldab + H + h]);
            float x = a + DTB[h];
            float sp = x > 20.0f ? x : ::logf(1.0f + ::expf(x));
            G[(size_t)m * H + h] = -::expf(ALOG[h]) * sp;
            BETA[(size_t)m * H + h] = 1.0f / (1.0f + ::expf(-b));
        }
        return;
    }

    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;

    uint2 wu = *reinterpret_cast<const uint2*>(W + (size_t)c * 4);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wu);
    float2 wf0 = __bfloat1622float2(w2[0]);
    float2 wf1 = __bfloat1622float2(w2[1]);
    float w0 = wf0.x, w1 = wf0.y, w2v = wf1.x, w3 = wf1.y;

    auto load_tap = [&](int row_idx) -> float {
        if (row_idx >= 0) return __bfloat162float(X[(size_t)row_idx * ldx + c]);
        return __bfloat162float(CS[(size_t)c * 3 + (3 + row_idx)]);
    };
    float t0 = load_tap(m0 - 3);
    float t1 = load_tap(m0 - 2);
    float t2 = load_tap(m0 - 1);

    const bool do_l2 = (blockIdx.x * 256 < l2_limit);
    __shared__ float sh_ss[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int half = tid >> 7;  // 0 (warps 0..3 = head 2*bx), 1 (warps 4..7 = head 2*bx+1)

    for (int m = m0; m < m1; ++m) {
        float x = __bfloat162float(X[(size_t)m * ldx + c]);
        float acc = fmaf(x, w3, fmaf(t2, w2v, fmaf(t1, w1, t0 * w0)));
        float y = bfr(acc / (1.0f + ::expf(-acc)));
        if (do_l2) {
            float ss = warp_sum32(y * y);
            if (lane == 0) sh_ss[warp] = ss;
            __syncthreads();
            int hb = half * 4;
            float tot = (sh_ss[hb] + sh_ss[hb + 1]) + (sh_ss[hb + 2] + sh_ss[hb + 3]);
            y *= rsqrtf(tot + 1e-6f);
            __syncthreads();
        }
        Y[(size_t)m * C + c] = __float2bfloat16_rn(y);
        t0 = t1;
        t1 = t2;
        t2 = x;
    }
}

__global__ void qwen4_gdn_conv_shift_chunk_kernel(
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ CS,
    int M, int C, int ldx
) {
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    __nv_bfloat16 old[3] = { CS[(size_t)c * 3 + 0], CS[(size_t)c * 3 + 1], CS[(size_t)c * 3 + 2] };
    __nv_bfloat16 nv[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        int pos = M - 3 + j;
        nv[j] = (pos >= 0) ? X[(size_t)pos * ldx + c] : old[3 + pos];
    }
    CS[(size_t)c * 3 + 0] = nv[0];
    CS[(size_t)c * 3 + 1] = nv[1];
    CS[(size_t)c * 3 + 2] = nv[2];
}

// ============================================================================
// 6. QSA Prefill Cliff Crushers & Cooperative Decode Scorer
// ============================================================================

// Single-launch QSA chunk prep:
//   - Q_raw -> RMSNorm(1+qw) -> partial/M-RoPE -> Q [M, Hq, 256]
//   - K_raw -> RMSNorm(1+kw) -> partial/M-RoPE -> KC[:, L:L+M, :]
//   - V_raw -> VC[:, L:L+M, :]
//   - IK_raw -> IKC[L:L+M, :]
//   - If n_sp > 0 (dense_end < M): IQ_raw[dense_end:] -> RMSNorm(1+qln) -> partial/M-RoPE -> IQ [n_sp, nhi, 128]
// Supports BOTH 1D pos-indexed cos/sin (mrope=false) AND 3D M-RoPE per-row cos_r/sin_r [M, ROT] (mrope=true)!
__global__ void __launch_bounds__(256) qwen4_qsa_prep_chunk_kernel(
    const __nv_bfloat16* __restrict__ QKV,  // [M, ldq]
    const __nv_bfloat16* __restrict__ IQK,  // [M, ldi] (can alias QKV + qkv_dim!)
    const __nv_bfloat16* __restrict__ QW,   // [256]
    const __nv_bfloat16* __restrict__ KW,   // [256]
    const __nv_bfloat16* __restrict__ QLN,  // [128]
    const __nv_bfloat16* __restrict__ COS,  // [max_len, ROT] or [M, ROT]
    const __nv_bfloat16* __restrict__ SIN,  // [max_len, ROT] or [M, ROT]
    __nv_bfloat16* __restrict__ Q_out,      // [M, Hq, 256]
    __nv_bfloat16* __restrict__ KC,         // [Hk, cap, 256]
    __nv_bfloat16* __restrict__ VC,         // [Hk, cap, 256]
    __nv_bfloat16* __restrict__ IKC,        // [cap, 128]
    __nv_bfloat16* __restrict__ IQ_out,     // [n_sp, nhi, 128] (optional)
    int M, int L, int delta, int cap, int ldq, int ldi, int ioff,
    int Hq, int Hk, int nhi, int ROT, int dense_end, float eps, bool mrope
) {
    __shared__ float sh_w[8];
    __shared__ float nv[256];
    int b = blockIdx.x;
    int m = blockIdx.y;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int slot = L + m;
    int pos = mrope ? m : (L + m + delta);
    const __nv_bfloat16* qkv = QKV + (size_t)m * ldq;

    if (b > Hq + 2 * Hk) {
        if (m < dense_end || IQ_out == nullptr) return;
        int ih = b - Hq - 2 * Hk - 1;
        float x = (t < 128) ? __bfloat162float(IQK[(size_t)m * ldi + ih * 128 + t]) : 0.0f;
        float ss = warp_sum32(x * x);
        if (lane == 0) sh_w[warp] = ss;
        __syncthreads();
        float tot = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3];
        if (t >= 128) return;
        float r = rsqrtf(tot * (1.0f / 128.0f) + eps);
        float n = bfr(x * r * (1.0f + __bfloat162float(QLN[t])));
        nv[t] = n;
        __syncthreads();
        float o = n;
        if (t < ROT) {
            float c = __bfloat162float(COS[(size_t)pos * ROT + t]);
            float s = __bfloat162float(SIN[(size_t)pos * ROT + t]);
            float rh = (t < ROT / 2) ? -nv[t + ROT / 2] : nv[t - ROT / 2];
            o = bfr(bfr(n * c) + bfr(rh * s));
        }
        IQ_out[((size_t)(m - dense_end) * nhi + ih) * 128 + t] = __float2bfloat16_rn(o);
        return;
    }
    if (b >= Hq + Hk) {
        if (b < Hq + 2 * Hk) {
            int vh = b - Hq - Hk;
            VC[((size_t)vh * cap + slot) * 256 + t] = qkv[(size_t)Hq * 512 + (size_t)Hk * 256 + vh * 256 + t];
        } else if (t < 128) {
            IKC[(size_t)slot * 128 + t] = IQK[(size_t)m * ldi + ioff + t];
        }
        return;
    }
    bool isq = (b < Hq);
    float x = __bfloat162float(isq ? qkv[(size_t)b * 512 + t] : qkv[(size_t)Hq * 512 + (b - Hq) * 256 + t]);
    float ss = warp_sum32(x * x);
    if (lane == 0) sh_w[warp] = ss;
    __syncthreads();
    float tot = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3] + sh_w[4] + sh_w[5] + sh_w[6] + sh_w[7];
    float r = rsqrtf(tot * (1.0f / 256.0f) + eps);
    float n = bfr(x * r * (1.0f + __bfloat162float((isq ? QW : KW)[t])));
    nv[t] = n;
    __syncthreads();
    float o = n;
    if (t < ROT) {
        float c = __bfloat162float(COS[(size_t)pos * ROT + t]);
        float s = __bfloat162float(SIN[(size_t)pos * ROT + t]);
        float rh = (t < ROT / 2) ? -nv[t + ROT / 2] : nv[t - ROT / 2];
        o = bfr(bfr(n * c) + bfr(rh * s));
    }
    if (isq) Q_out[((size_t)m * Hq + b) * 256 + t] = __float2bfloat16_rn(o);
    else KC[((size_t)(b - Hq) * cap + slot) * 256 + t] = __float2bfloat16_rn(o);
}

// SM121a BF16-TC Fused QSA Prefill Indexer Score Kernel:
//   IQ [nt, 4, 128] bf16, POOL [b_new, 128] bf16, COMP_BLK [nt] int32 -> SC [nt, b_new] fp32!
//   Grid (ceil(nt / 32), ceil(b_new / 64)), Block 256 (8 warps, 4 query rows x 4 heads = 16 A-rows per warp!).
//   Zero [nt, 4, b_new] materialization, zero SMEM for head reduction (2 warp shuffles!), early causal skip!
__global__ void __launch_bounds__(256) qwen4_qsa_score_prefill_kernel(
    const __nv_bfloat16* __restrict__ IQ,       // [nt, 4, 128]
    const __nv_bfloat16* __restrict__ POOL,     // [b_new, 128]
    const int32_t* __restrict__ COMP_BLK,       // [nt]
    float* __restrict__ SC,                     // [nt, b_new]
    int nt, int b_new, float scale
) {
    constexpr int GK_STRIDE_U32 = 68;  // 136 bf16 (16B aligned, bank-conflict free)
    __shared__ uint32_t gk_smem[64 * GK_STRIDE_U32];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int m0 = blockIdx.x * 32;
    const int j0 = blockIdx.y * 64;

    // Early causal skip: COMP_BLK is non-decreasing across m -> max_cb is at min(m0 + 31, nt - 1)
    const int m_last = min(m0 + 31, nt - 1);
    const int max_cb = COMP_BLK[m_last];
    if (j0 >= max_cb) {
        // Fill -inf for valid (m, j) pairs in this tile without touching POOL or MMA!
        int rows_tile = min(32, nt - m0);
        int cols_tile = min(64, b_new - j0);
        int total = rows_tile * cols_tile;
        for (int e = tid; e < total; e += 256) {
            int dm = e / cols_tile;
            int dc = e - dm * cols_tile;
            SC[(size_t)(m0 + dm) * b_new + (j0 + dc)] = -INFINITY;
        }
        return;
    }

    // Cooperative load of POOL[j0..j0+63, 0..127] (1024 uint4 / 256 threads = 4 uint4/thread)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 256;
        const int jj = idx >> 4;   // 0..63
        const int qq = idx & 15;   // 0..15 (each uint4 = 8 bf16)
        uint4* dst = reinterpret_cast<uint4*>(gk_smem + jj * GK_STRIDE_U32) + qq;
        if (j0 + jj < b_new) {
            *dst = *reinterpret_cast<const uint4*>(POOL + (size_t)(j0 + jj) * 128 + qq * 8);
        } else {
            *dst = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    const int m_base = m0 + warp * 4;
    if (m_base >= nt) return;

    const int dr_lo = g >> 2;       // 0 or 1
    const int dr_hi = dr_lo + 2;    // 2 or 3
    const int h_idx = g & 3;        // 0..3
    const int m_lo = m_base + dr_lo;
    const int m_hi = m_base + dr_hi;
    const bool ok_lo = (m_lo < nt);
    const bool ok_hi = (m_hi < nt);

    float acc[8][4];
#pragma unroll
    for (int jn = 0; jn < 8; ++jn)
        acc[jn][0] = acc[jn][1] = acc[jn][2] = acc[jn][3] = 0.0f;

    const __nv_bfloat16* qi_lo = IQ + ((size_t)(ok_lo ? m_lo : 0) * 4 + h_idx) * 128;
    const __nv_bfloat16* qi_hi = IQ + ((size_t)(ok_hi ? m_hi : 0) * 4 + h_idx) * 128;

#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const int kin = kt * 16;
        const uint32_t* alo = reinterpret_cast<const uint32_t*>(qi_lo + kin);
        const uint32_t* ahi = reinterpret_cast<const uint32_t*>(qi_hi + kin);
        const uint32_t a0 = ok_lo ? __ldg(alo + t) : 0u;
        const uint32_t a1 = ok_hi ? __ldg(ahi + t) : 0u;
        const uint32_t a2 = ok_lo ? __ldg(alo + t + 4) : 0u;
        const uint32_t a3 = ok_hi ? __ldg(ahi + t + 4) : 0u;
        const int k_u32 = kin >> 1;
#pragma unroll
        for (int jn = 0; jn < 8; ++jn) {
            const uint32_t* bk_p = gk_smem + (jn * 8 + g) * GK_STRIDE_U32 + k_u32;
            mma_bf16_m16n8k16(acc[jn][0], acc[jn][1], acc[jn][2], acc[jn][3], a0, a1, a2, a3, bk_p[t], bk_p[t + 4]);
        }
    }

    const int cb_lo = ok_lo ? COMP_BLK[m_lo] : 0;
    const int cb_hi = ok_hi ? COMP_BLK[m_hi] : 0;

    // Zero-SMEM ReLU + 4-head sum via 2 warp shuffles!
    // lane ^ 4 flips g bit 0, lane ^ 8 flips g bit 1 -> g=0 holds dr=0/2 sum, g=4 holds dr=1/3 sum!
#pragma unroll
    for (int jn = 0; jn < 8; ++jn) {
        float r0 = fmaxf(acc[jn][0], 0.0f);
        float r1 = fmaxf(acc[jn][1], 0.0f);
        float r2 = fmaxf(acc[jn][2], 0.0f);
        float r3 = fmaxf(acc[jn][3], 0.0f);
        r0 += __shfl_xor_sync(0xFFFFFFFFu, r0, 4);
        r1 += __shfl_xor_sync(0xFFFFFFFFu, r1, 4);
        r2 += __shfl_xor_sync(0xFFFFFFFFu, r2, 4);
        r3 += __shfl_xor_sync(0xFFFFFFFFu, r3, 4);
        r0 += __shfl_xor_sync(0xFFFFFFFFu, r0, 8);
        r1 += __shfl_xor_sync(0xFFFFFFFFu, r1, 8);
        r2 += __shfl_xor_sync(0xFFFFFFFFu, r2, 8);
        r3 += __shfl_xor_sync(0xFFFFFFFFu, r3, 8);

        if (h_idx == 0) {
            const int c0 = j0 + jn * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (ok_lo) {
                float v0 = (c0 < cb_lo) ? (r0 * scale) : -INFINITY;
                float v1 = (c1 < cb_lo) ? (r1 * scale) : -INFINITY;
                float* dst = SC + (size_t)m_lo * b_new;
                if (c0 < b_new) dst[c0] = v0;
                if (c1 < b_new) dst[c1] = v1;
            }
            if (ok_hi) {
                float v2 = (c0 < cb_hi) ? (r2 * scale) : -INFINITY;
                float v3 = (c1 < cb_hi) ? (r3 * scale) : -INFINITY;
                float* dst = SC + (size_t)m_hi * b_new;
                if (c0 < b_new) dst[c0] = v2;
                if (c1 < b_new) dst[c1] = v3;
            }
        }
    }
}

// Fast 2-pass 11-bit radix + SMEM bitonic top-512 block selector for QSA prefill!
// Pass 1 (11-bit top bits [31..21], 2048 bins = 8KB SMEM) finds exact threshold bin B_th in 1 read.
// Pass 2 collects strictly-better (< B_th) directly into blk[] and equal-bin (== B_th) into cand[] (up to 4096 in SMEM)
// and finishes in SMEM with ZERO extra global passes! Falls back cleanly to 11+10-bit sub-radix if n_eq > 4096.
__global__ void __launch_bounds__(512) qwen4_qsa_topk_blocks_kernel(
    const float* __restrict__ SC,       // [M, NB]
    const int32_t* __restrict__ COMP,   // [M] optional
    int32_t* __restrict__ SEL_BLK,      // [M, 512]
    int NB
) {
    constexpr int TOPK = 512;
    constexpr int MAX_EQ = 4096;
    __shared__ unsigned blk[TOPK];
    __shared__ unsigned hist[2048];
    __shared__ unsigned long long cand[MAX_EQ];
    __shared__ unsigned s_bth, s_need_eq, s_cnt_lt, s_cnt_eq;
    __shared__ unsigned wsum[32];
    __shared__ unsigned s_prefix, s_mask, s_need;

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* row = SC + (size_t)t * NB;
    const int lim = (COMP != nullptr) ? min(NB, COMP[t]) : NB;

    if (lim <= TOPK) {
        if (tid < TOPK) SEL_BLK[(size_t)t * TOPK + tid] = (tid < lim) ? tid : 0;
        return;
    }

    // Pass 1: 11-bit top-bits histogram (2048 bins)
    for (int i = tid; i < 2048; i += 512) hist[i] = 0u;
    if (tid == 0) { s_bth = 0; s_need_eq = TOPK; s_cnt_lt = 0; s_cnt_eq = 0; }
    __syncthreads();

    for (int i0 = 0; i0 < lim; i0 += 512) {
        int i = i0 + tid;
        bool ok = (i < lim);
        unsigned bin = ok ? ((~ord_f_u32(row[i])) >> 21) : 2048u;
        unsigned act = __ballot_sync(0xFFFFFFFFu, ok);
        if (act) {
            unsigned same = __match_any_sync(act, bin) & act;
            if (ok && (lane == (__ffs(same) - 1))) {
                atomicAdd(&hist[bin], (unsigned)__popc(same));
            }
        }
    }
    __syncthreads();

    // Parallel prefix scan over 2048 bins using 16 warps (4 bins/thread in tid < 512 -> 128 bins/warp)
    unsigned my_sum = hist[tid * 4] + hist[tid * 4 + 1] + hist[tid * 4 + 2] + hist[tid * 4 + 3];
    unsigned inc = my_sum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        unsigned v = __shfl_up_sync(0xFFFFFFFFu, inc, o);
        if (lane >= o) inc += v;
    }
    if (lane == 31) wsum[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        unsigned w = (lane < 16) ? wsum[lane] : 0u;
        unsigned wi = w;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            unsigned v = __shfl_up_sync(0xFFFFFFFFu, wi, o);
            if (lane >= o) wi += v;
        }
        if (lane < 16) wsum[lane] = wi - w;
    }
    __syncthreads();
    unsigned before4 = wsum[warp] + inc - my_sum;
    unsigned after4 = before4 + my_sum;
    if (before4 < (unsigned)TOPK && (unsigned)TOPK <= after4) {
        unsigned c = before4;
        for (int j = 0; j < 4; ++j) {
            unsigned h = hist[tid * 4 + j];
            if (c + h >= (unsigned)TOPK) {
                s_bth = (unsigned)(tid * 4 + j);
                s_need_eq = (unsigned)TOPK - c;
                break;
            }
            c += h;
        }
    }
    __syncthreads();

    const unsigned bth = s_bth;
    const unsigned need_eq = s_need_eq;
    const unsigned total_eq = hist[bth];

    if (total_eq <= (unsigned)MAX_EQ) {
        // Fast path (99.99%): Pass 2 collects < bth into blk[] and == bth into cand[] in SMEM!
        for (int i = tid; i < lim; i += 512) {
            unsigned k = ~ord_f_u32(row[i]);
            unsigned b = k >> 21;
            if (b < bth) {
                blk[atomicAdd(&s_cnt_lt, 1u)] = (unsigned)i;
            } else if (b == bth) {
                unsigned pos = atomicAdd(&s_cnt_eq, 1u);
                cand[pos] = ((unsigned long long)(k & 0x1FFFFFu) << 32) | (unsigned)i;
            }
        }
        __syncthreads();

        unsigned n_eq = s_cnt_eq;
        unsigned nb_pow2 = 1u;
        while (nb_pow2 < n_eq) nb_pow2 <<= 1;
        for (unsigned i = tid + n_eq; i < nb_pow2; i += 512) cand[i] = 0xFFFFFFFFFFFFFFFFull;
        __syncthreads();

        for (unsigned k = 2u; k <= nb_pow2; k <<= 1) {
            for (unsigned j = k >> 1; j > 0u; j >>= 1) {
                for (unsigned i = tid; i < nb_pow2; i += 512) {
                    unsigned ixj = i ^ j;
                    if (ixj > i) {
                        unsigned long long a = cand[i], b = cand[ixj];
                        if (((i & k) == 0u) == (a > b)) { cand[i] = b; cand[ixj] = a; }
                    }
                }
                __syncthreads();
            }
        }
        unsigned base_lt = s_cnt_lt;
        if ((unsigned)tid < need_eq) {
            blk[base_lt + tid] = (unsigned)(cand[tid] & 0xFFFFFFFFu);
        }
        __syncthreads();
    } else {
        // Exact fallback for >4096 elements in threshold bin (e.g. massive 0.0 tie): 2 more passes (11-bit + 10-bit)
        if (tid == 0) {
            s_prefix = bth << 21;
            s_mask = 0xFFE00000u;
            s_need = need_eq;
        }
        __syncthreads();
        const int shifts[2] = {10, 0};
        const unsigned masks[2] = {0x7FFu, 0x3FFu};
        const int nbins_arr[2] = {2048, 1024};
        for (int p = 0; p < 2; ++p) {
            int sh = shifts[p];
            unsigned bm = masks[p];
            int nbins = nbins_arr[p];
            for (int i = tid; i < nbins; i += 512) hist[i] = 0u;
            __syncthreads();
            unsigned prefix = s_prefix, mask = s_mask, need = s_need;
            for (int i0 = 0; i0 < lim; i0 += 512) {
                int i = i0 + tid;
                bool match = false;
                unsigned bin = 2048u;
                if (i < lim) {
                    unsigned k = ~ord_f_u32(row[i]);
                    if ((k & mask) == prefix) { match = true; bin = (k >> sh) & bm; }
                }
                unsigned act = __ballot_sync(0xFFFFFFFFu, match);
                if (act) {
                    unsigned same = __match_any_sync(act, bin) & act;
                    if (match && (lane == (__ffs(same) - 1))) atomicAdd(&hist[bin], (unsigned)__popc(same));
                }
            }
            __syncthreads();
            int per_t = nbins / 512;  // 4 or 2
            unsigned ms = 0u;
            for (int j = 0; j < per_t; ++j) ms += hist[tid * per_t + j];
            unsigned inc2 = ms;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) { unsigned v = __shfl_up_sync(0xFFFFFFFFu, inc2, o); if (lane >= o) inc2 += v; }
            if (lane == 31) wsum[warp] = inc2;
            __syncthreads();
            if (warp == 0) {
                unsigned w = (lane < 16) ? wsum[lane] : 0u;
                unsigned wi = w;
#pragma unroll
                for (int o = 1; o < 16; o <<= 1) { unsigned v = __shfl_up_sync(0xFFFFFFFFu, wi, o); if (lane >= o) wi += v; }
                if (lane < 16) wsum[lane] = wi - w;
            }
            __syncthreads();
            unsigned bf = wsum[warp] + inc2 - ms;
            if (bf < need && need <= bf + ms) {
                unsigned c = bf;
                for (int j = 0; j < per_t; ++j) {
                    unsigned h = hist[tid * per_t + j];
                    if (c + h >= need) {
                        s_need = need - c;
                        s_prefix = prefix | ((unsigned)(tid * per_t + j) << sh);
                        s_mask = mask | (bm << sh);
                        break;
                    }
                    c += h;
                }
            }
            __syncthreads();
        }
        unsigned T_key = s_prefix, need_t = s_need;
        int per = (lim + 511) >> 9;
        int i0 = tid * per, i1 = min(i0 + per, lim);
        unsigned eq = 0;
        for (int i = i0; i < i1; ++i) {
            unsigned k = ~ord_f_u32(row[i]);
            if (k < T_key) blk[atomicAdd(&s_cnt_lt, 1u)] = (unsigned)i;
            else if (k == T_key) ++eq;
        }
        unsigned inc3 = eq;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { unsigned v = __shfl_up_sync(0xFFFFFFFFu, inc3, o); if (lane >= o) inc3 += v; }
        if (lane == 31) wsum[warp] = inc3;
        __syncthreads();
        if (warp == 0) {
            unsigned w = (lane < 16) ? wsum[lane] : 0u;
            unsigned wi = w;
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) { unsigned v = __shfl_up_sync(0xFFFFFFFFu, wi, o); if (lane >= o) wi += v; }
            if (lane < 16) wsum[lane] = wi - w;
        }
        __syncthreads();
        unsigned rank = wsum[warp] + inc3 - eq;
        for (int i = i0; i < i1 && rank < need_t; ++i) {
            if (~ord_f_u32(row[i]) == T_key) { blk[atomicAdd(&s_cnt_lt, 1u)] = (unsigned)i; ++rank; }
        }
        __syncthreads();
    }

    // Bitonic sort 512 kept block indices ascending
    for (int k = 2; k <= TOPK; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ixj = tid ^ j;
            if (ixj > tid) {
                unsigned a = blk[tid], b = blk[ixj];
                if (((tid & k) == 0) == (a > b)) { blk[tid] = b; blk[ixj] = a; }
            }
            __syncthreads();
        }
    }
    SEL_BLK[(size_t)t * TOPK + tid] = (int32_t)blk[tid];
}

// 16-way sorted block union merge per 16-row query group!
// Grid (n_groups), Block 32 (1 warp: lanes 0..15 track the 16 sorted lists!).
__global__ void __launch_bounds__(32) qwen4_qsa_group16_union_kernel(
    const int32_t* __restrict__ SEL_BLK,  // [nt, 512] sorted ascending
    int32_t* __restrict__ U_BLK,          // [n_groups, max_u]
    uint16_t* __restrict__ U_MASK,        // [n_groups, max_u]
    int32_t* __restrict__ U_CNT,          // [n_groups]
    int nt, int max_u
) {
    __shared__ int32_t sm_blk[16 * 512];  // 32 KB
    int g = blockIdx.x;
    int lane = threadIdx.x;
    int r0 = g * 16;
    int n_rows = min(16, nt - r0);
    if (n_rows <= 0) return;

    // Coalesced load of n_rows x 512 int32 into SMEM
    int total = n_rows * 512;
    for (int i = lane; i < total; i += 32) {
        sm_blk[i] = SEL_BLK[(size_t)r0 * 512 + i];
    }
    __syncwarp();

    int p = 0;
    int32_t cur = (lane < n_rows) ? sm_blk[lane * 512] : 0x7FFFFFFF;
    int cnt = 0;
    int32_t* ub = U_BLK + (size_t)g * max_u;
    uint16_t* um = U_MASK + (size_t)g * max_u;

    while (true) {
        int32_t mv = cur;
        mv = min(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, 1));
        mv = min(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, 2));
        mv = min(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, 4));
        mv = min(mv, __shfl_xor_sync(0xFFFFFFFFu, mv, 8));
        mv = __shfl_sync(0xFFFFFFFFu, mv, 0);
        if (mv == 0x7FFFFFFF) break;

        uint32_t mask = __ballot_sync(0xFFFFFFFFu, (lane < n_rows) && (cur == mv)) & 0xFFFFu;
        if (lane == 0) {
            ub[cnt] = mv;
            um[cnt] = (uint16_t)mask;
        }
        ++cnt;
        if (lane < n_rows && cur == mv) {
            ++p;
            cur = (p < 512) ? sm_blk[lane * 512 + p] : 0x7FFFFFFF;
        }
    }
    if (lane == 0) U_CNT[g] = cnt;
}

// SM121a BF16-TC Exact Block-4 Group-16 Union FlashAttention Prefill (D=256, Hq=16, Hk=2)!
// Zero-spill Split-D ALL-8-Q-Heads-Shared design: 512 threads (16 warps = ALL 8 query heads x 2 D-halves!).
// Reads every K & V block ONCE per KV head (2x less DRAM!) with 100% double-buffered cp.async K/V overlap
// and hardware ldmatrix.m8n8.x4.trans for V in PV!
__global__ void __launch_bounds__(512, 1) qwen4_qsa_sparse_fa_prefill_kernel(
    const __nv_bfloat16* __restrict__ Q,        // [nt, 16, 256]
    const __nv_bfloat16* __restrict__ KC,       // [2, cap, 256]
    const __nv_bfloat16* __restrict__ VC,       // [2, cap, 256]
    const int32_t* __restrict__ U_BLK,          // [n_groups, max_u]
    const uint16_t* __restrict__ U_MASK,        // [n_groups, max_u]
    const int32_t* __restrict__ U_CNT,          // [n_groups]
    const int32_t* __restrict__ Q_VIS,          // [nt]
    const int32_t* __restrict__ COMP_BLK,       // [nt]
    __nv_bfloat16* __restrict__ OUT,            // [nt, 16, 256]
    int nt, int cap, int max_u, int64_t s_kh, int64_t s_kn, int64_t s_vh, int64_t s_vn,
    float scale_log2
) {
    constexpr int KV_STRIDE = 264;  // 256 + 8 bf16 padding (16B aligned, bank-conflict free!)
    __shared__ __align__(16) __nv_bfloat16 k_smem[32 * KV_STRIDE];  // 16,896 B (K + s_red overlay)
    __shared__ __align__(16) __nv_bfloat16 v_smem[32 * KV_STRIDE];  // 16,896 B (V)
    __shared__ int32_t sh_tok[2][32];
    __shared__ uint16_t sh_mask[2][8];

    const int grp = blockIdx.x;
    const int hk = blockIdx.y;        // 0 or 1
    const int tid = threadIdx.x;
    const int warp = tid >> 5;        // 0..15
    const int qh_loc = warp >> 1;     // 0..7 (ALL 8 query heads of this KV head!)
    const int dh = warp & 1;          // 0 (d=0..127) or 1 (d=128..255)
    const int lane = tid & 31;
    const int g = lane >> 2;          // 0..7
    const int t = lane & 3;           // 0..3

    const int r0 = grp * 16;
    const int n_rows = min(16, nt - r0);
    if (n_rows <= 0) return;

    const int qh = hk * 8 + qh_loc;
    const __nv_bfloat16* K_base = KC + (size_t)hk * s_kh;
    const __nv_bfloat16* V_base = VC + (size_t)hk * s_vh;

    const bool ok_lo = (g < n_rows);
    const bool ok_hi = (g + 8 < n_rows);
    const int d_off = dh * 128;
    const __nv_bfloat16* q_lo_base = Q + ((size_t)(r0 + (ok_lo ? g : 0)) * 16 + qh) * 256 + d_off;
    const __nv_bfloat16* q_hi_base = Q + ((size_t)(r0 + (ok_hi ? (g + 8) : 0)) * 16 + qh) * 256 + d_off;

    float o_acc[16][4];
#pragma unroll
    for (int dn = 0; dn < 16; ++dn)
        o_acc[dn][0] = o_acc[dn][1] = o_acc[dn][2] = o_acc[dn][3] = 0.0f;

    float m_lo = -1e38f, m_hi = -1e38f;
    float l_lo = 0.0f, l_hi = 0.0f;

    const int u_cnt = U_CNT[grp];
    const int32_t* ub = U_BLK + (size_t)grp * max_u;
    const uint16_t* um = U_MASK + (size_t)grp * max_u;

    // For ldmatrix.x4.trans on V[32, 264]:
    const int sub = lane >> 3;   // 0..3
    const int r_in = lane & 7;   // 0..7
    const int v_sub_row = (sub & 1) * 8 + r_in;
    const int v_sub_col = (sub >> 1) * 8;

    const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(k_smem);
    constexpr int KV_U32 = KV_STRIDE >> 1;
    const int kd_u32 = d_off >> 1;

    auto issue_k = [&](int buf_i, int n_valid_tok) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 512;
            int tok_i = idx >> 5;
            int c8 = idx & 31;
            bool vld = (tok_i < n_valid_tok);
            int pos = vld ? sh_tok[buf_i][tok_i] : 0;
            cp_async_16_cg(k_smem + tok_i * KV_STRIDE + c8 * 8, K_base + (size_t)pos * s_kn + c8 * 8, vld);
        }
        cp_async_commit();
    };

    auto issue_v = [&](int buf_i, int n_valid_tok) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 512;
            int tok_i = idx >> 5;
            int c8 = idx & 31;
            bool vld = (tok_i < n_valid_tok);
            int pos = vld ? sh_tok[buf_i][tok_i] : 0;
            cp_async_16_cg(v_smem + tok_i * KV_STRIDE + c8 * 8, V_base + (size_t)pos * s_vn + c8 * 8, vld);
        }
        cp_async_commit();
    };

    auto qk_and_reduce = [&](float S[4][4]) {
#pragma unroll
        for (int jn = 0; jn < 4; ++jn)
            S[jn][0] = S[jn][1] = S[jn][2] = S[jn][3] = 0.0f;

#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int kin = kt * 16;
            const uint32_t* alo = reinterpret_cast<const uint32_t*>(q_lo_base + kin);
            const uint32_t* ahi = reinterpret_cast<const uint32_t*>(q_hi_base + kin);
            const uint32_t a0 = ok_lo ? __ldg(alo + t) : 0u;
            const uint32_t a1 = ok_hi ? __ldg(ahi + t) : 0u;
            const uint32_t a2 = ok_lo ? __ldg(alo + t + 4) : 0u;
            const uint32_t a3 = ok_hi ? __ldg(ahi + t + 4) : 0u;
            const int k_u32_off = kd_u32 + (kin >> 1);
#pragma unroll
            for (int jn = 0; jn < 4; ++jn) {
                const uint32_t* bk = k_u32 + (jn * 8 + g) * KV_U32 + k_u32_off;
                mma_bf16_m16n8k16(S[jn][0], S[jn][1], S[jn][2], S[jn][3], a0, a1, a2, a3, bk[t], bk[t + 4]);
            }
        }
        __syncthreads();

        // Combine dh=0 and dh=1 partial S via 16,384 B overlay on k_smem (fits inside 16,896 B!)
        float* s_red = reinterpret_cast<float*>(k_smem);
        float4* my_s = reinterpret_cast<float4*>(s_red + (qh_loc * 32 + lane) * 16);
        if (dh == 1) {
#pragma unroll
            for (int jn = 0; jn < 4; ++jn)
                my_s[jn] = make_float4(S[jn][0], S[jn][1], S[jn][2], S[jn][3]);
        }
        __syncthreads();
        if (dh == 0) {
#pragma unroll
            for (int jn = 0; jn < 4; ++jn) {
                float4 ov = my_s[jn];
                S[jn][0] += ov.x; S[jn][1] += ov.y; S[jn][2] += ov.z; S[jn][3] += ov.w;
                my_s[jn] = make_float4(S[jn][0], S[jn][1], S[jn][2], S[jn][3]);
            }
        }
        __syncthreads();
        if (dh == 1) {
#pragma unroll
            for (int jn = 0; jn < 4; ++jn) {
                float4 tv = my_s[jn];
                S[jn][0] = tv.x; S[jn][1] = tv.y; S[jn][2] = tv.z; S[jn][3] = tv.w;
            }
        }
        __syncthreads();
    };

    auto softmax_to_pf = [&](float S[4][4], uint32_t pf[2][4], int cur_buf, bool is_tail,
                             int tail_start, int cb_lo, int vis_lo, int cb_hi, int vis_hi) {
        float m_tile_lo = -1e38f, m_tile_hi = -1e38f;
#pragma unroll
        for (int jn = 0; jn < 4; ++jn) {
            if (!is_tail) {
                int blk_i = jn * 2 + (t >> 1);
                uint16_t mk = sh_mask[cur_buf][blk_i];
                bool v_lo = ok_lo && ((mk >> g) & 1);
                bool v_hi = ok_hi && ((mk >> (g + 8)) & 1);
                S[jn][0] = v_lo ? (S[jn][0] * scale_log2) : -1e38f;
                S[jn][1] = v_lo ? (S[jn][1] * scale_log2) : -1e38f;
                S[jn][2] = v_hi ? (S[jn][2] * scale_log2) : -1e38f;
                S[jn][3] = v_hi ? (S[jn][3] * scale_log2) : -1e38f;
            } else {
                int p0 = tail_start + jn * 8 + 2 * t;
                int p1 = p0 + 1;
                bool v_lo0 = ok_lo && (p0 >= cb_lo * 4) && (p0 < vis_lo);
                bool v_lo1 = ok_lo && (p1 >= cb_lo * 4) && (p1 < vis_lo);
                bool v_hi0 = ok_hi && (p0 >= cb_hi * 4) && (p0 < vis_hi);
                bool v_hi1 = ok_hi && (p1 >= cb_hi * 4) && (p1 < vis_hi);
                S[jn][0] = v_lo0 ? (S[jn][0] * scale_log2) : -1e38f;
                S[jn][1] = v_lo1 ? (S[jn][1] * scale_log2) : -1e38f;
                S[jn][2] = v_hi0 ? (S[jn][2] * scale_log2) : -1e38f;
                S[jn][3] = v_hi1 ? (S[jn][3] * scale_log2) : -1e38f;
            }
            m_tile_lo = fmaxf(m_tile_lo, fmaxf(S[jn][0], S[jn][1]));
            m_tile_hi = fmaxf(m_tile_hi, fmaxf(S[jn][2], S[jn][3]));
        }
        m_tile_lo = fmaxf(m_tile_lo, __shfl_xor_sync(0xFFFFFFFFu, m_tile_lo, 1));
        m_tile_lo = fmaxf(m_tile_lo, __shfl_xor_sync(0xFFFFFFFFu, m_tile_lo, 2));
        m_tile_hi = fmaxf(m_tile_hi, __shfl_xor_sync(0xFFFFFFFFu, m_tile_hi, 1));
        m_tile_hi = fmaxf(m_tile_hi, __shfl_xor_sync(0xFFFFFFFFu, m_tile_hi, 2));

        float m_new_lo = fmaxf(m_lo, m_tile_lo);
        float m_new_hi = fmaxf(m_hi, m_tile_hi);
        float alpha_lo = (m_lo > -1e30f) ? exp2f(m_lo - m_new_lo) : 0.0f;
        float alpha_hi = (m_hi > -1e30f) ? exp2f(m_hi - m_new_hi) : 0.0f;

        if (m_lo > -1e30f && alpha_lo != 1.0f) {
#pragma unroll
            for (int dn = 0; dn < 16; ++dn) { o_acc[dn][0] *= alpha_lo; o_acc[dn][1] *= alpha_lo; }
            l_lo *= alpha_lo;
        }
        if (m_hi > -1e30f && alpha_hi != 1.0f) {
#pragma unroll
            for (int dn = 0; dn < 16; ++dn) { o_acc[dn][2] *= alpha_hi; o_acc[dn][3] *= alpha_hi; }
            l_hi *= alpha_hi;
        }

        float l_add_lo = 0.0f, l_add_hi = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int j0_s = ks * 2;
            int j1_s = j0_s + 1;
            float p00 = (S[j0_s][0] > -1e30f) ? exp2f(S[j0_s][0] - m_new_lo) : 0.0f;
            float p01 = (S[j0_s][1] > -1e30f) ? exp2f(S[j0_s][1] - m_new_lo) : 0.0f;
            float p02 = (S[j0_s][2] > -1e30f) ? exp2f(S[j0_s][2] - m_new_hi) : 0.0f;
            float p03 = (S[j0_s][3] > -1e30f) ? exp2f(S[j0_s][3] - m_new_hi) : 0.0f;
            float p10 = (S[j1_s][0] > -1e30f) ? exp2f(S[j1_s][0] - m_new_lo) : 0.0f;
            float p11 = (S[j1_s][1] > -1e30f) ? exp2f(S[j1_s][1] - m_new_lo) : 0.0f;
            float p12 = (S[j1_s][2] > -1e30f) ? exp2f(S[j1_s][2] - m_new_hi) : 0.0f;
            float p13 = (S[j1_s][3] > -1e30f) ? exp2f(S[j1_s][3] - m_new_hi) : 0.0f;
            l_add_lo += (p00 + p01) + (p10 + p11);
            l_add_hi += (p02 + p03) + (p12 + p13);
            __nv_bfloat162 b_a0 = __floats2bfloat162_rn(p00, p01);
            __nv_bfloat162 b_a1 = __floats2bfloat162_rn(p02, p03);
            __nv_bfloat162 b_a2 = __floats2bfloat162_rn(p10, p11);
            __nv_bfloat162 b_a3 = __floats2bfloat162_rn(p12, p13);
            pf[ks][0] = *reinterpret_cast<const uint32_t*>(&b_a0);
            pf[ks][1] = *reinterpret_cast<const uint32_t*>(&b_a1);
            pf[ks][2] = *reinterpret_cast<const uint32_t*>(&b_a2);
            pf[ks][3] = *reinterpret_cast<const uint32_t*>(&b_a3);
        }
        l_add_lo += __shfl_xor_sync(0xFFFFFFFFu, l_add_lo, 1);
        l_add_lo += __shfl_xor_sync(0xFFFFFFFFu, l_add_lo, 2);
        l_add_hi += __shfl_xor_sync(0xFFFFFFFFu, l_add_hi, 1);
        l_add_hi += __shfl_xor_sync(0xFFFFFFFFu, l_add_hi, 2);
        l_lo += l_add_lo;
        l_hi += l_add_hi;
        if (m_new_lo > -1e30f) m_lo = m_new_lo;
        if (m_new_hi > -1e30f) m_hi = m_new_hi;
    };

    auto pv_step = [&](const uint32_t pf[2][4]) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int v_row = ks * 16 + v_sub_row;
            const uint32_t a0 = pf[ks][0], a1 = pf[ks][1], a2 = pf[ks][2], a3 = pf[ks][3];
#pragma unroll
            for (int dn2 = 0; dn2 < 8; ++dn2) {
                const int v_col = d_off + dn2 * 16 + v_sub_col;
                uint32_t b0_0, b1_0, b0_1, b1_1;
                ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1, v_smem + v_row * KV_STRIDE + v_col);
                mma_bf16_m16n8k16(o_acc[dn2 * 2 + 0][0], o_acc[dn2 * 2 + 0][1], o_acc[dn2 * 2 + 0][2], o_acc[dn2 * 2 + 0][3], a0, a1, a2, a3, b0_0, b1_0);
                mma_bf16_m16n8k16(o_acc[dn2 * 2 + 1][0], o_acc[dn2 * 2 + 1][1], o_acc[dn2 * 2 + 1][2], o_acc[dn2 * 2 + 1][3], a0, a1, a2, a3, b0_1, b1_1);
            }
        }
    };

    const int n_tiles = (u_cnt + 7) >> 3;
    if (n_tiles > 0) {
        int nb0 = min(8, u_cnt);
        if (tid < 8) sh_mask[0][tid] = (tid < nb0) ? um[tid] : 0;
        if (tid < 32) {
            int bi = tid >> 2;
            sh_tok[0][tid] = (bi < nb0) ? (ub[bi] * 4 + (tid & 3)) : 0;
        }
        __syncthreads();
        issue_k(0, nb0 * 4);
        issue_v(0, nb0 * 4);
        cp_async_wait<1>();
        __syncthreads();

        for (int ti = 0; ti < n_tiles; ++ti) {
            int cur = ti & 1;
            int nxt = cur ^ 1;
            bool has_nxt = (ti + 1 < n_tiles);
            int nb_nxt = has_nxt ? min(8, u_cnt - (ti + 1) * 8) : 0;

            float S[4][4];
            qk_and_reduce(S);

            if (has_nxt) {
                int u_nxt = (ti + 1) * 8;
                if (tid < 8) sh_mask[nxt][tid] = (tid < nb_nxt) ? um[u_nxt + tid] : 0;
                if (tid < 32) {
                    int bi = tid >> 2;
                    sh_tok[nxt][tid] = (bi < nb_nxt) ? (ub[u_nxt + bi] * 4 + (tid & 3)) : 0;
                }
                __syncthreads();
                issue_k(nxt, nb_nxt * 4);
            }

            uint32_t pf[2][4];
            softmax_to_pf(S, pf, cur, false, 0, 0, 0, 0, 0);

            if (has_nxt) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            pv_step(pf);
            __syncthreads();

            if (has_nxt) {
                issue_v(nxt, nb_nxt * 4);
                cp_async_wait<1>();
                __syncthreads();
            }
        }
    }

    int tail_start = COMP_BLK[r0] * 4;
    int tail_end = Q_VIS[r0 + n_rows - 1];
    int n_tail = min(32, max(0, tail_end - tail_start));
    if (n_tail > 0) {
        if (tid < 32) sh_tok[0][tid] = (tid < n_tail) ? (tail_start + tid) : 0;
        __syncthreads();
        issue_k(0, n_tail);
        issue_v(0, n_tail);
        cp_async_wait<1>();
        __syncthreads();

        float S[4][4];
        qk_and_reduce(S);
        int cb_lo = ok_lo ? COMP_BLK[r0 + g] : 0;
        int vis_lo = ok_lo ? Q_VIS[r0 + g] : 0;
        int cb_hi = ok_hi ? COMP_BLK[r0 + g + 8] : 0;
        int vis_hi = ok_hi ? Q_VIS[r0 + g + 8] : 0;
        uint32_t pf[2][4];
        softmax_to_pf(S, pf, 0, true, tail_start, cb_lo, vis_lo, cb_hi, vis_hi);

        cp_async_wait<0>();
        __syncthreads();
        pv_step(pf);
    }

    float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    if (ok_lo) {
        __nv_bfloat16* o_p = OUT + ((size_t)(r0 + g) * 16 + qh) * 256 + d_off;
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            *reinterpret_cast<__nv_bfloat162*>(o_p + dn * 8 + 2 * t) =
                __float22bfloat162_rn(make_float2(o_acc[dn][0] * inv_lo, o_acc[dn][1] * inv_lo));
        }
    }
    if (ok_hi) {
        __nv_bfloat16* o_p = OUT + ((size_t)(r0 + g + 8) * 16 + qh) * 256 + d_off;
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            *reinterpret_cast<__nv_bfloat162*>(o_p + dn * 8 + 2 * t) =
                __float22bfloat162_rn(make_float2(o_acc[dn][2] * inv_hi, o_acc[dn][3] * inv_hi));
        }
    }
}

// Fast cooperative QSA decode/verify scorer (M <= 32, NH = 4, ihd = 128)!
// Reads POOL [0..own0-1] ONCE across all M verify rows in a lane (up to 8x less DRAM at 64k/128k verify!)
// Matches SK.qsa_scores arithmetic strictly row-invariantly (same 4-lane dot + warp_sum + relu + head sum)!
__global__ void __launch_bounds__(256) qwen4_qsa_scores_decode_kernel(
    const __nv_bfloat16* __restrict__ IQ,     // [M, 4, 128]
    const __nv_bfloat16* __restrict__ POOL,   // [*, 128]
    const __nv_bfloat16* __restrict__ OWN,    // [M, NO, 128]
    const int32_t* __restrict__ QCTL,         // [M, 4] (nblk, own0)
    float* __restrict__ SC,                   // [M, NB]
    int M, int NB, int NO, float inv_sqrt128
) {
    // 8 warps/CTA, 1 warp = 1 block b! Reads POOL[b] ONCE into 4 regs/lane and scores ALL M rows!
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int b = blockIdx.x * 8 + warp;
    if (b >= NB) return;

    const int own0 = QCTL[1];  // shared across all rows of a lane!
    if (b < own0) {
        // Shared committed pool block: read ONCE, score all M rows!
        uint2 ku = *reinterpret_cast<const uint2*>(POOL + (size_t)b * 128 + lane * 4);
        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&ku);
        float2 kf0 = __bfloat1622float2(k2[0]);
        float2 kf1 = __bfloat1622float2(k2[1]);
        float k[4] = {kf0.x, kf0.y, kf1.x, kf1.y};
        for (int t = 0; t < M; ++t) {
            if (b >= QCTL[t * 4]) {
                if (lane == 0) SC[(size_t)t * NB + b] = -INFINITY;
                continue;
            }
            float tot = 0.0f;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                uint2 qu = *reinterpret_cast<const uint2*>(IQ + ((size_t)t * 4 + h) * 128 + lane * 4);
                const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qu);
                float2 qf0 = __bfloat1622float2(q2[0]);
                float2 qf1 = __bfloat1622float2(q2[1]);
                float d = fmaf(qf0.x, k[0], fmaf(qf0.y, k[1], fmaf(qf1.x, k[2], qf1.y * k[3])));
                tot += fmaxf(warp_sum32(d), 0.0f);
            }
            if (lane == 0) SC[(size_t)t * NB + b] = tot * inv_sqrt128;
        }
    } else {
        // Own block (>= own0): each row t has its own pooled block if b < nblk[t]
        for (int t = 0; t < M; ++t) {
            if (b >= QCTL[t * 4]) {
                if (lane == 0) SC[(size_t)t * NB + b] = -INFINITY;
                continue;
            }
            uint2 ku = *reinterpret_cast<const uint2*>(OWN + ((size_t)t * NO + (b - own0)) * 128 + lane * 4);
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&ku);
            float2 kf0 = __bfloat1622float2(k2[0]);
            float2 kf1 = __bfloat1622float2(k2[1]);
            float k[4] = {kf0.x, kf0.y, kf1.x, kf1.y};
            float tot = 0.0f;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                uint2 qu = *reinterpret_cast<const uint2*>(IQ + ((size_t)t * 4 + h) * 128 + lane * 4);
                const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qu);
                float2 qf0 = __bfloat1622float2(q2[0]);
                float2 qf1 = __bfloat1622float2(q2[1]);
                float d = fmaf(qf0.x, k[0], fmaf(qf0.y, k[1], fmaf(qf1.x, k[2], qf1.y * k[3])));
                tot += fmaxf(warp_sum32(d), 0.0f);
            }
            if (lane == 0) SC[(size_t)t * NB + b] = tot * inv_sqrt128;
        }
    }
}

// ============================================================================
// 7. DFlash2 SM121a Kernels (NVFP4 linear, grouped conv, qk_norm_rope, topk16, selector)
// ============================================================================

// Zero-SMEM __ldg NVFP4 dense linear (M <= 64, K % 128 == 0, N % 8 == 0) for DFlash2 lm_head!
template <int M_TILES, int WARP_NT, int N_WARPS>
__global__ void qwen4_nvfp4_linear_ldg_kernel(
    const uint8_t* __restrict__ X_q,
    const uint8_t* __restrict__ X_sf,
    const float* __restrict__ X_rs,
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_sf,
    const float* __restrict__ W_rs,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int N, int K
) {
    constexpr int BN = N_WARPS * WARP_NT * 8;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int t4 = lane & 3;
    int row0 = blockIdx.x * BN + warp * (WARP_NT * 8);
    int k_bytes = K >> 1, k_sf = K >> 4, n_steps = K >> 7;

    float acc[M_TILES][WARP_NT][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        for (int ni = 0; ni < WARP_NT; ++ni)
            acc[mt][ni][0] = acc[mt][ni][1] = acc[mt][ni][2] = acc[mt][ni][3] = 0.0f;

    bool ok0 = (row0 + group) < N;
    bool ok1 = (WARP_NT > 1) && ((row0 + 8 + group) < N);
    const uint8_t* w0_p = W_q + (size_t)(ok0 ? (row0 + group) : 0) * k_bytes + t4 * 16;
    const uint8_t* w1_p = W_q + (size_t)(ok1 ? (row0 + 8 + group) : 0) * k_bytes + t4 * 16;
    const uint8_t* s0_p = W_sf + (size_t)(ok0 ? (row0 + group) : 0) * k_sf;
    const uint8_t* s1_p = W_sf + (size_t)(ok1 ? (row0 + 8 + group) : 0) * k_sf;

    auto run_step = [&](int st, uint4 u0, uint4 u1, uint2 sf0, uint2 sf1) {
        uint32_t b0_0, b1_0, b0_1, b1_1, c0_0 = 0, c1_0 = 0, c0_1 = 0, c1_1 = 0;
        unpack_b64_quad(u0, lane, t4, b0_0, b1_0, b0_1, b1_1);
        if constexpr (WARP_NT > 1) unpack_b64_quad(u1, lane, t4, c0_0, c1_0, c0_1, c1_1);
        int kb = st * 64, ksf = st * 8;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r0 = mt * 16 + group;
            int r1 = r0 + 8;
            bool ok_r0 = (r0 < M);
            bool ok_r1 = (r1 < M);
            const uint8_t* xp0 = X_q + (size_t)(ok_r0 ? r0 : 0) * k_bytes + kb + t4 * 4;
            const uint8_t* xp1 = X_q + (size_t)(ok_r1 ? r1 : 0) * k_bytes + kb + t4 * 4;
            {
                uint32_t a0 = ok_r0 ? __ldg(reinterpret_cast<const uint32_t*>(xp0)) : 0u;
                uint32_t a1 = ok_r1 ? __ldg(reinterpret_cast<const uint32_t*>(xp1)) : 0u;
                uint32_t a2 = ok_r0 ? __ldg(reinterpret_cast<const uint32_t*>(xp0 + 16)) : 0u;
                uint32_t a3 = ok_r1 ? __ldg(reinterpret_cast<const uint32_t*>(xp1 + 16)) : 0u;
                uint32_t sfa = (t4 == 0 && ok_r0) ? __ldg(reinterpret_cast<const uint32_t*>(X_sf + (size_t)r0 * k_sf + ksf))
                             : ((t4 == 1 && ok_r1) ? __ldg(reinterpret_cast<const uint32_t*>(X_sf + (size_t)r1 * k_sf + ksf)) : 0u);
                mma_nvfp4_m16n8k64(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, b0_0, b1_0, sfa, sf0.x);
                if constexpr (WARP_NT > 1)
                    mma_nvfp4_m16n8k64(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, c0_0, c1_0, sfa, sf1.x);
            }
            {
                uint32_t a0 = ok_r0 ? __ldg(reinterpret_cast<const uint32_t*>(xp0 + 32)) : 0u;
                uint32_t a1 = ok_r1 ? __ldg(reinterpret_cast<const uint32_t*>(xp1 + 32)) : 0u;
                uint32_t a2 = ok_r0 ? __ldg(reinterpret_cast<const uint32_t*>(xp0 + 48)) : 0u;
                uint32_t a3 = ok_r1 ? __ldg(reinterpret_cast<const uint32_t*>(xp1 + 48)) : 0u;
                uint32_t sfa = (t4 == 0 && ok_r0) ? __ldg(reinterpret_cast<const uint32_t*>(X_sf + (size_t)r0 * k_sf + ksf + 4))
                             : ((t4 == 1 && ok_r1) ? __ldg(reinterpret_cast<const uint32_t*>(X_sf + (size_t)r1 * k_sf + ksf + 4)) : 0u);
                mma_nvfp4_m16n8k64(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], a0, a1, a2, a3, b0_1, b1_1, sfa, sf0.y);
                if constexpr (WARP_NT > 1)
                    mma_nvfp4_m16n8k64(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], a0, a1, a2, a3, c0_1, c1_1, sfa, sf1.y);
            }
        }
    };

    uint4 u0a = (n_steps > 0 && ok0) ? ld_cs_u4(w0_p) : make_uint4(0, 0, 0, 0);
    uint4 u1a = (n_steps > 0 && ok1) ? ld_cs_u4(w1_p) : make_uint4(0, 0, 0, 0);
    uint2 sf0a = (n_steps > 0 && ok0 && t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p)) : make_uint2(0, 0);
    uint2 sf1a = (n_steps > 0 && ok1 && t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p)) : make_uint2(0, 0);
    uint4 u0b = (n_steps >= 2 && ok0) ? ld_cs_u4(w0_p + 64) : make_uint4(0, 0, 0, 0);
    uint4 u1b = (n_steps >= 2 && ok1) ? ld_cs_u4(w1_p + 64) : make_uint4(0, 0, 0, 0);
    uint2 sf0b = (n_steps >= 2 && ok0 && t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s0_p + 8)) : make_uint2(0, 0);
    uint2 sf1b = (n_steps >= 2 && ok1 && t4 == 0) ? __ldg(reinterpret_cast<const uint2*>(s1_p + 8)) : make_uint2(0, 0);

#pragma unroll 1
    for (int step = 0; step + 1 < n_steps; step += 2) {
        w0_p += 128; w1_p += 128; s0_p += 16; s1_p += 16;
        uint4 u0a_n = make_uint4(0, 0, 0, 0), u1a_n = make_uint4(0, 0, 0, 0);
        uint4 u0b_n = make_uint4(0, 0, 0, 0), u1b_n = make_uint4(0, 0, 0, 0);
        uint2 sf0a_n = make_uint2(0, 0), sf1a_n = make_uint2(0, 0);
        uint2 sf0b_n = make_uint2(0, 0), sf1b_n = make_uint2(0, 0);
        if (step + 2 < n_steps) {
            if (ok0) u0a_n = ld_cs_u4(w0_p);
            if constexpr (WARP_NT > 1) if (ok1) u1a_n = ld_cs_u4(w1_p);
            if (t4 == 0) {
                if (ok0) sf0a_n = __ldg(reinterpret_cast<const uint2*>(s0_p));
                if constexpr (WARP_NT > 1) if (ok1) sf1a_n = __ldg(reinterpret_cast<const uint2*>(s1_p));
            }
        }
        if (step + 3 < n_steps) {
            if (ok0) u0b_n = ld_cs_u4(w0_p + 64);
            if constexpr (WARP_NT > 1) if (ok1) u1b_n = ld_cs_u4(w1_p + 64);
            if (t4 == 0) {
                if (ok0) sf0b_n = __ldg(reinterpret_cast<const uint2*>(s0_p + 8));
                if constexpr (WARP_NT > 1) if (ok1) sf1b_n = __ldg(reinterpret_cast<const uint2*>(s1_p + 8));
            }
        }
        run_step(step, u0a, u1a, sf0a, sf1a);
        run_step(step + 1, u0b, u1b, sf0b, sf1b);
        u0a = u0a_n; u1a = u1a_n; sf0a = sf0a_n; sf1a = sf1a_n;
        u0b = u0b_n; u1b = u1b_n; sf0b = sf0b_n; sf1b = sf1b_n;
    }
    if (n_steps & 1) run_step(n_steps - 1, u0a, u1a, sf0a, sf1a);

#pragma unroll
    for (int ni = 0; ni < WARP_NT; ++ni) {
        int c = row0 + ni * 8 + t4 * 2;
        if (c + 1 >= N) continue;
        float sw0 = W_rs[c], sw1 = W_rs[c + 1];
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r0 = mt * 16 + group;
            int r1 = r0 + 8;
            if (r0 < M) {
                float sx = X_rs[r0];
                *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)r0 * N + c) =
                    __float22bfloat162_rn(make_float2(acc[mt][ni][0] * sx * sw0, acc[mt][ni][1] * sx * sw1));
            }
            if (r1 < M) {
                float sx = X_rs[r1];
                *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)r1 * N + c) =
                    __float22bfloat162_rn(make_float2(acc[mt][ni][2] * sx * sw0, acc[mt][ni][3] * sx * sw1));
            }
        }
    }
}

// DFlash2 fused 2-tap causal grouped conv (+ optional FP8 quant or optional residual add + next plain RMSNorm!)
// H = 2048, groups = 128, group_size = 16, taps = 2, block_size = blk (8).
// Mode PREP (OUT_FP8=true): y[t, c] = (base[0, c] + coef[t, 0, 0, g]) * x[t, c] + (bpos>0 ? (base[1, c] + coef[t, 0, 1, g]) * x[t-1, c] : 0) -> FP8!
// Mode FINISH_ADD_RMS (HAS_ADD_RMS=true): h_new = h_res + conv(x, coef[t, 1]), then x_next = plain_rms(h_new, w_next)!
template <bool OUT_FP8, bool HAS_ADD_RMS>
__global__ void __launch_bounds__(256) dflash2_grouped_conv2_2048_kernel(
    const __nv_bfloat16* __restrict__ X,        // [T, 2048]
    const __nv_bfloat16* __restrict__ COEF,     // [T, 2, 2, 128] or [T, 2, 128]
    const __nv_bfloat16* __restrict__ BASE,     // [2, 2048]
    const __nv_bfloat16* __restrict__ H_RES,    // [T, 2048] (when HAS_ADD_RMS)
    const __nv_bfloat16* __restrict__ W_NORM,   // [2048] (optional when HAS_ADD_RMS)
    __nv_bfloat16* __restrict__ H_OUT,          // [T, 2048] (when HAS_ADD_RMS)
    __nv_bfloat16* __restrict__ Y_BF16,         // [T, 2048]
    uint8_t* __restrict__ Y_FP8,                // [T, 2048] (when OUT_FP8)
    float* __restrict__ S_FP8,                  // [T] (when OUT_FP8)
    int blk, int coef_side_stride, int coef_side_off, float eps
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int bpos = t % blk;
    int off = tid * 8;
    int grp = off >> 4;  // 0..127 (each thread's 8 elems lie inside ONE group of 16!)

    const __nv_bfloat16* c_row = COEF + (size_t)t * coef_side_stride + coef_side_off;
    float d0 = __bfloat162float(c_row[grp]);
    float d1 = (bpos > 0) ? __bfloat162float(c_row[128 + grp]) : 0.0f;

    uint4 x0u = *reinterpret_cast<const uint4*>(X + (size_t)t * 2048 + off);
    uint4 b0u = *reinterpret_cast<const uint4*>(BASE + off);
    const __nv_bfloat162* x0p = reinterpret_cast<const __nv_bfloat162*>(&x0u);
    const __nv_bfloat162* b0p = reinterpret_cast<const __nv_bfloat162*>(&b0u);

    float yv[8];
    if (bpos > 0) {
        uint4 x1u = *reinterpret_cast<const uint4*>(X + (size_t)(t - 1) * 2048 + off);
        uint4 b1u = *reinterpret_cast<const uint4*>(BASE + 2048 + off);
        const __nv_bfloat162* x1p = reinterpret_cast<const __nv_bfloat162*>(&x1u);
        const __nv_bfloat162* b1p = reinterpret_cast<const __nv_bfloat162*>(&b1u);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 xf0 = __bfloat1622float2(x0p[i]);
            float2 bf0 = __bfloat1622float2(b0p[i]);
            float2 xf1 = __bfloat1622float2(x1p[i]);
            float2 bf1 = __bfloat1622float2(b1p[i]);
            float k0x = bfr(bf0.x + d0), k0y = bfr(bf0.y + d0);
            float k1x = bfr(bf1.x + d1), k1y = bfr(bf1.y + d1);
            yv[2 * i]     = bfr(bfr(k0x * xf0.x) + bfr(k1x * xf1.x));
            yv[2 * i + 1] = bfr(bfr(k0y * xf0.y) + bfr(k1y * xf1.y));
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 xf0 = __bfloat1622float2(x0p[i]);
            float2 bf0 = __bfloat1622float2(b0p[i]);
            float k0x = bfr(bf0.x + d0), k0y = bfr(bf0.y + d0);
            yv[2 * i]     = bfr(k0x * xf0.x);
            yv[2 * i + 1] = bfr(k0y * xf0.y);
        }
    }

    __shared__ float sh[8];
    if constexpr (HAS_ADD_RMS) {
        uint4 hru = *reinterpret_cast<const uint4*>(H_RES + (size_t)t * 2048 + off);
        const __nv_bfloat162* hrp = reinterpret_cast<const __nv_bfloat162*>(&hru);
        uint4 hou;
        __nv_bfloat162* hop = reinterpret_cast<__nv_bfloat162*>(&hou);
        float hv[8];
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 hrf = __bfloat1622float2(hrp[i]);
            float h0 = bfr(hrf.x + yv[2 * i]);
            float h1 = bfr(hrf.y + yv[2 * i + 1]);
            hv[2 * i] = h0;
            hv[2 * i + 1] = h1;
            hop[i] = __float22bfloat162_rn(make_float2(h0, h1));
            ss = fmaf(h0, h0, fmaf(h1, h1, ss));
        }
        *reinterpret_cast<uint4*>(H_OUT + (size_t)t * 2048 + off) = hou;
        if (W_NORM != nullptr) {
            ss = warp_sum32(ss);
            if (lane == 0) sh[warp] = ss;
            __syncthreads();
            float tot = (tid < 8) ? sh[tid] : 0.0f;
            if (warp == 0) {
                tot = warp_sum32(tot);
                if (lane == 0) sh[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
            }
            __syncthreads();
            float r = sh[0];
            uint4 wu = *reinterpret_cast<const uint4*>(W_NORM + off);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);
            uint4 nu;
            __nv_bfloat162* np = reinterpret_cast<__nv_bfloat162*>(&nu);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 wf = __bfloat1622float2(wp[i]);
                np[i] = __float22bfloat162_rn(make_float2(
                    bfr(hv[2 * i] * r) * wf.x,
                    bfr(hv[2 * i + 1] * r) * wf.y
                ));
            }
            *reinterpret_cast<uint4*>(Y_BF16 + (size_t)t * 2048 + off) = nu;
        }
        return;
    }

    if constexpr (OUT_FP8) {
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(yv[i]));
        amax = warp_max32(amax);
        if (lane == 0) sh[warp] = amax;
        __syncthreads();
        float ra = (tid < 8) ? sh[tid] : 0.0f;
        if (warp == 0) {
            ra = warp_max32(ra);
            if (lane == 0) sh[0] = fmaxf(ra, 1e-12f);
        }
        __syncthreads();
        float sc = sh[0] * (1.0f / 448.0f);
        float inv_sc = 1.0f / sc;
        uint16_t q4[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q4[i] = quant_e4m3x2(yv[2 * i] * inv_sc, yv[2 * i + 1] * inv_sc);
        }
        *reinterpret_cast<uint2*>(Y_FP8 + (size_t)t * 2048 + off) = *reinterpret_cast<uint2*>(q4);
        if (tid == 0) S_FP8[t] = sc;
    } else {
        uint4 yu;
        __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&yu);
#pragma unroll
        for (int i = 0; i < 4; ++i) yp[i] = __float22bfloat162_rn(make_float2(yv[2 * i], yv[2 * i + 1]));
        *reinterpret_cast<uint4*>(Y_BF16 + (size_t)t * 2048 + off) = yu;
    }
}

// DFlash2 fused plain RMSNorm (H=2048)
__global__ void __launch_bounds__(256) dflash2_rms_2048_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    float eps
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int off = tid * 8;
    uint4 xu = *reinterpret_cast<const uint4*>(X + (size_t)r * 2048 + off);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xu);
    float xv[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(xp[i]);
        xv[2 * i] = f.x; xv[2 * i + 1] = f.y;
        ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
    }
    ss = warp_sum32(ss);
    __shared__ float sh[8];
    if (lane == 0) sh[warp] = ss;
    __syncthreads();
    float tot = (tid < 8) ? sh[tid] : 0.0f;
    if (warp == 0) {
        tot = warp_sum32(tot);
        if (lane == 0) sh[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float inv_r = sh[0];
    uint4 wu = *reinterpret_cast<const uint4*>(W + off);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);
    uint4 yu;
    __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&yu);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 wf = __bfloat1622float2(wp[i]);
        yp[i] = __float22bfloat162_rn(make_float2(
            bfr(xv[2 * i] * inv_r) * wf.x,
            bfr(xv[2 * i + 1] * inv_r) * wf.y
        ));
    }
    *reinterpret_cast<uint4*>(Y + (size_t)r * 2048 + off) = yu;
}

// DFlash2 fused Q/K plain RMSNorm + full 128-dim NeoX RoPE + transpose -> Q [B, nkv, rep, blk, 128], BK/BV [B, nkv, blk, 128]!
__global__ void __launch_bounds__(128) dflash2_qk_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ QKV,     // [B*blk, (Hq + 2*Hk) * 128]
    const __nv_bfloat16* __restrict__ QW,      // [128]
    const __nv_bfloat16* __restrict__ KW,      // [128]
    const __nv_bfloat16* __restrict__ COS,     // [B*blk, 128]
    const __nv_bfloat16* __restrict__ SIN,     // [B*blk, 128]
    __nv_bfloat16* __restrict__ Q_out,         // [B, Hq, blk, 128]
    __nv_bfloat16* __restrict__ BK_out,        // [B, Hk, blk, 128]
    __nv_bfloat16* __restrict__ BV_out,        // [B, Hk, blk, 128]
    int B, int blk, int Hq, int Hk, float eps
) {
    // 1 warp per head (32 lanes x 4 elems = 128!), 4 warps/CTA -> grid(ceil((Hq + 2*Hk)/4), B*blk)!
    int row = blockIdx.y;
    int hh = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int total_h = Hq + 2 * Hk;
    if (row >= B * blk || hh >= total_h) return;

    int b = row / blk;
    int t = row - b * blk;
    const __nv_bfloat16* qkv_r = QKV + (size_t)row * (total_h * 128);

    if (hh >= Hq + Hk) {
        int vh = hh - Hq - Hk;
        const __nv_bfloat16* src = qkv_r + hh * 128 + lane * 4;
        __nv_bfloat16* dst = BV_out + (((size_t)b * Hk + vh) * blk + t) * 128 + lane * 4;
        *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(src);
        return;
    }

    bool isq = (hh < Hq);
    const __nv_bfloat16* src = qkv_r + hh * 128;
    const __nv_bfloat16* wn = isq ? QW : KW;
    // Load pair (d0 = lane*2, d1 = lane*2 + 64) so rotate_half needs ZERO SMEM/shuffle!!
    int d0 = lane * 2;
    int d1 = d0 + 64;
    float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d0));
    float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src + d1));
    float ss = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x1.x, x1.x, x1.y * x1.y)));
    ss = warp_sum32(ss);
    float r = rsqrtf(ss * (1.0f / 128.0f) + eps);
    float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(wn + d0));
    float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(wn + d1));
    float n0x = bfr(bfr(x0.x * r) * w0.x), n0y = bfr(bfr(x0.y * r) * w0.y);
    float n1x = bfr(bfr(x1.x * r) * w1.x), n1y = bfr(bfr(x1.y * r) * w1.y);

    const __nv_bfloat16* cr = COS + (size_t)row * 128;
    const __nv_bfloat16* sr = SIN + (size_t)row * 128;
    float2 c0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(cr + d0));
    float2 c1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(cr + d1));
    float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sr + d0));
    float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sr + d1));

    float o0x = bfr(n0x * c0.x) + bfr((-n1x) * s0.x);
    float o0y = bfr(n0y * c0.y) + bfr((-n1y) * s0.y);
    float o1x = bfr(n1x * c1.x) + bfr(n0x * s1.x);
    float o1y = bfr(n1y * c1.y) + bfr(n0y * s1.y);

    __nv_bfloat16* dst = isq
        ? (Q_out + (((size_t)b * Hq + hh) * blk + t) * 128)
        : (BK_out + (((size_t)b * Hk + (hh - Hq)) * blk + t) * 128);
    *reinterpret_cast<__nv_bfloat162*>(dst + d0) = __float22bfloat162_rn(make_float2(o0x, o0y));
    *reinterpret_cast<__nv_bfloat162*>(dst + d1) = __float22bfloat162_rn(make_float2(o1x, o1y));
}

// Fast 2-stage top-16 over [M, V] BF16 logits (V=248320, M=7..56)!
// Stage 1: grid (n_chunks, M), 256 threads -> each CTA finds top-16 in its chunk via register insertion + warp reduce!
// Stage 2: grid (M), 256 threads -> merges n_chunks * 16 candidates -> final top-16!
__global__ void __launch_bounds__(256) dflash2_topk16_stage1_kernel(
    const __nv_bfloat16* __restrict__ LOGITS,  // [M, V]
    float* __restrict__ PART_V,                // [M, n_chunks, 16]
    int32_t* __restrict__ PART_I,              // [M, n_chunks, 16]
    int M, int V, int n_chunks
) {
    int ch = blockIdx.x;
    int m = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int c0 = ch * 4096;
    int c1 = min(V, c0 + 4096);
    const __nv_bfloat16* row = LOGITS + (size_t)m * V;

    // Maintain per-thread top-2? No: track per-thread best-16? Too many regs; instead track top-2 per thread (8 warps x 32 = 256 threads x 2 = 512) -> wait: could 1 thread hold 3 of the chunk's top-16?
    // Even cleaner & 100% exact: 8 warps, each thread scans 16 elements (`4096 / 256 = 16`!) -> holds ALL 16 elements in registers!
    float v[16];
    int idx[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int col = c0 + i * 256 + tid;
        if (col < c1) {
            v[i] = __bfloat162float(row[col]);
            idx[i] = col;
        } else {
            v[i] = -1e38f;
            idx[i] = -1;
        }
    }

    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    float* pv = PART_V + ((size_t)m * n_chunks + ch) * 16;
    int32_t* pi = PART_I + ((size_t)m * n_chunks + ch) * 16;

    for (int k = 0; k < 16; ++k) {
        float bv = v[0];
        int bi = idx[0];
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (v[i] > bv || (v[i] == bv && idx[i] < bi)) {
                bv = v[i]; bi = idx[i];
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sh_v[warp] = bv; sh_i[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gv = sh_v[0]; int gi = sh_i[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (sh_v[w] > gv || (sh_v[w] == gv && sh_i[w] < gi)) {
                    gv = sh_v[w]; gi = sh_i[w];
                }
            }
            sh_i[0] = gi;
            pv[k] = gv;
            pi[k] = gi;
        }
        __syncthreads();
        int best_id = sh_i[0];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (idx[i] == best_id) v[i] = -1e38f;
        }
    }
}

__global__ void __launch_bounds__(256) dflash2_topk16_stage2_kernel(
    const float* __restrict__ PART_V,    // [M, n_chunks, 16]
    const int32_t* __restrict__ PART_I,  // [M, n_chunks, 16]
    float* __restrict__ OUT_V,           // [M, 16]
    int32_t* __restrict__ OUT_I,         // [M, 16]
    int n_cand                           // n_chunks * 16 (<= 1024 for V=248320!)
) {
    int m = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    const float* pv = PART_V + (size_t)m * n_cand;
    const int32_t* pi = PART_I + (size_t)m * n_cand;

    float v[4];
    int idx[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = i * 256 + tid;
        if (c < n_cand) { v[i] = pv[c]; idx[i] = pi[c]; }
        else { v[i] = -1e38f; idx[i] = -1; }
    }
    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];

    for (int k = 0; k < 16; ++k) {
        float bv = v[0]; int bi = idx[0];
#pragma unroll
        for (int i = 1; i < 4; ++i) {
            if (v[i] > bv || (v[i] == bv && idx[i] < bi)) { bv = v[i]; bi = idx[i]; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sh_v[warp] = bv; sh_i[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gv = sh_v[0]; int gi = sh_i[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (sh_v[w] > gv || (sh_v[w] == gv && sh_i[w] < gi)) {
                    gv = sh_v[w]; gi = sh_i[w];
                }
            }
            sh_i[0] = gi;
            OUT_V[(size_t)m * 16 + k] = gv;
            OUT_I[(size_t)m * 16 + k] = gi;
        }
        __syncthreads();
        int best_id = sh_i[0];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (idx[i] == best_id) v[i] = -1e38f;
        }
    }
}

// Single-launch DFlash2 rank-256 top-16 greedy candidate selector (replaces 7-step Python loop + einsum!)
// Grid (B), Block 256 (8 warps): 1 warp = 2 candidate cols c (for K=16) or 16 threads per row!
// Walks s = 0..S-1 inside 1 CTA with zero intermediate global tensors!
__global__ void __launch_bounds__(256) dflash2_select_greedy_kernel(
    const int64_t* __restrict__ ANCHORS,        // [B]
    const __nv_bfloat16* __restrict__ H_PROJ,   // [B, S, R] (R=256)
    const float* __restrict__ VALS_K,           // [B, S, 16]
    const int32_t* __restrict__ CAND_IDS,       // [B, S, 16]
    const __nv_bfloat16* __restrict__ PRED_CB,  // [V, 256]
    const __nv_bfloat16* __restrict__ SUCC_CB,  // [V, 256]
    float* __restrict__ OUT,                    // [B, S, 4]
    int S, float out_mult, float softcap
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5;  // 0..7
    int lane = tid & 31;  // 0..31

    __shared__ float sh_pred[256];
    __shared__ float sh_sc[16];
    __shared__ int32_t sh_prev_tok;

    if (tid == 0) sh_prev_tok = (int32_t)ANCHORS[b];
    __syncthreads();

    for (int s = 0; s < S; ++s) {
        int prev_tok = sh_prev_tok;
        // Load h_proj[b, s, 0..255] and pred_cb[prev_tok, 0..255] cooperatively (1 elem/thread!)
        float hp = __bfloat162float(H_PROJ[((size_t)b * S + s) * 256 + tid]);
        float pr = __bfloat162float(PRED_CB[(size_t)prev_tok * 256 + tid]);
        sh_pred[tid] = hp * pr;
        __syncthreads();

        // 8 warps compute 16 dot products (2 candidates per warp!) over R=256 (8 elems/lane!)
#pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
            int c = warp * 2 + ci;
            int cand_tok = CAND_IDS[((size_t)b * S + s) * 16 + c];
            const __nv_bfloat16* sc_row = SUCC_CB + (size_t)cand_tok * 256;
            float dot = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                int idx = lane + r * 32;
                dot = fmaf(sh_pred[idx], __bfloat162float(sc_row[idx]), dot);
            }
            dot = warp_sum32(dot);
            if (lane == 0) {
                float u = VALS_K[((size_t)b * S + s) * 16 + c];
                if (out_mult != 1.0f) u *= out_mult;
                if (softcap > 0.0f) u = tanhf(u / softcap) * softcap;
                sh_sc[c] = u + dot;
            }
        }
        __syncthreads();

        // Warp 0 (lanes 0..15): softmax over 16 candidates + top-2 + emit OUT[b, s, 0..3]!
        if (tid < 32) {
            float sc = (lane < 16) ? sh_sc[lane] : -1e38f;
            float mx = sc;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
            float ex = (lane < 16) ? ::expf(sc - mx) : 0.0f;
            float sum = ex;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
            float p = (lane < 16) ? (ex / sum) : -1.0f;

            // Top-1
            float p1 = p; int i1 = lane;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                float op = __shfl_xor_sync(0xFFFFFFFFu, p1, off);
                int oi = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
                if (op > p1 || (op == p1 && oi < i1)) { p1 = op; i1 = oi; }
            }
            // Top-2
            float p_rem = (lane == i1) ? -2.0f : p;
            float p2 = p_rem; int i2 = lane;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                float op = __shfl_xor_sync(0xFFFFFFFFu, p2, off);
                int oi = __shfl_xor_sync(0xFFFFFFFFu, i2, off);
                if (op > p2 || (op == p2 && oi < i2)) { p2 = op; i2 = oi; }
            }
            if (lane == 0) {
                int tok1 = CAND_IDS[((size_t)b * S + s) * 16 + i1];
                int tok2 = CAND_IDS[((size_t)b * S + s) * 16 + i2];
                float* o = OUT + ((size_t)b * S + s) * 4;
                o[0] = (float)tok1;
                o[1] = p1;
                o[2] = (float)tok2;
                o[3] = p2;
                sh_prev_tok = tok1;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 8. C++ Host Entrypoints
// ============================================================================

void quant_fp8_rows_fast_cuda(torch::Tensor x, torch::Tensor x_q, torch::Tensor s_x) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int M = (int)x.size(0), K = (int)x.size(1);
    if (M == 0) return;
    int threads = (K >= 2048) ? 256 : 128;
    quant_fp8_rows_fast_kernel<<<M, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        x_q.data_ptr<uint8_t>(), s_x.data_ptr<float>(), K
    );
}

void quant_2048_fp8_nv4_cuda(
    torch::Tensor x,
    c10::optional<torch::Tensor> x_fp8, c10::optional<torch::Tensor> s_fp8,
    c10::optional<torch::Tensor> x_nv4_q, c10::optional<torch::Tensor> x_nv4_sf, c10::optional<torch::Tensor> x_nv4_rs
) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int M = (int)x.size(0);
    if (M == 0) return;
    bool has_fp8 = x_fp8.has_value() && x_fp8.value().defined();
    bool has_nv4 = x_nv4_q.has_value() && x_nv4_q.value().defined();
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    uint8_t* fp8_p = has_fp8 ? x_fp8.value().data_ptr<uint8_t>() : nullptr;
    float* sfp8_p = has_fp8 ? s_fp8.value().data_ptr<float>() : nullptr;
    uint8_t* nvq_p = has_nv4 ? x_nv4_q.value().data_ptr<uint8_t>() : nullptr;
    uint8_t* nvsf_p = has_nv4 ? x_nv4_sf.value().data_ptr<uint8_t>() : nullptr;
    float* nvrs_p = has_nv4 ? x_nv4_rs.value().data_ptr<float>() : nullptr;
    if (has_fp8 && has_nv4) {
        quant_2048_fp8_nv4_kernel<true, true><<<M, 256, 0, stream>>>(xp, fp8_p, sfp8_p, nvq_p, nvsf_p, nvrs_p);
    } else if (has_fp8) {
        quant_2048_fp8_nv4_kernel<true, false><<<M, 256, 0, stream>>>(xp, fp8_p, sfp8_p, nvq_p, nvsf_p, nvrs_p);
    } else if (has_nv4) {
        quant_2048_fp8_nv4_kernel<false, true><<<M, 256, 0, stream>>>(xp, fp8_p, sfp8_p, nvq_p, nvsf_p, nvrs_p);
    }
}

void silu_mul_quant_fp8_cuda(torch::Tensor gu, torch::Tensor y_fp8, torch::Tensor s_y, bool interleaved) {
    const at::cuda::OptionalCUDAGuard guard(gu.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int M = (int)gu.size(0), I = (int)gu.size(1) / 2;
    if (M == 0) return;
    if (interleaved) {
        silu_mul_quant_fp8_kernel<true><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()),
            y_fp8.data_ptr<uint8_t>(), s_y.data_ptr<float>(), I
        );
    } else {
        silu_mul_quant_fp8_kernel<false><<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()),
            y_fp8.data_ptr<uint8_t>(), s_y.data_ptr<float>(), I
        );
    }
}

void qsa_gate_mul_quant_fp8_cuda(
    torch::Tensor o, torch::Tensor qkv, torch::Tensor y_fp8, torch::Tensor s_y, int64_t hq, int64_t d
) {
    const at::cuda::OptionalCUDAGuard guard(o.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int M = (int)qkv.size(0);
    if (M == 0) return;
    qsa_gate_mul_quant_fp8_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(o.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
        y_fp8.data_ptr<uint8_t>(), s_y.data_ptr<float>(),
        (int)qkv.stride(0), (int)hq, (int)d
    );
}

void gdn_gated_norm_quant_fp8_cuda(
    torch::Tensor o, torch::Tensor z, torch::Tensor w,
    torch::Tensor y_fp8, torch::Tensor s_y,
    int64_t z_off, int64_t H, double eps, bool sig
) {
    const at::cuda::OptionalCUDAGuard guard(o.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int M = (int)z.size(0);
    if (M == 0) return;
    gdn_gated_norm_quant_fp8_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(o.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(z.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
        y_fp8.data_ptr<uint8_t>(), s_y.data_ptr<float>(),
        (int)z.stride(0), (int)z_off, (int)H, (float)eps, sig ? 1 : 0
    );
}

void fp8_mma_prequant_cuda(
    torch::Tensor x_q, torch::Tensor s_x,
    torch::Tensor w_u8, torch::Tensor scale_w,
    torch::Tensor out, c10::optional<torch::Tensor> add_in,
    bool f32, bool silu_inter
) {
    const at::cuda::OptionalCUDAGuard guard(x_q.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int M = (int)x_q.size(0), K = (int)x_q.size(1), N = (int)w_u8.size(0);
    if (M == 0 || N == 0) return;
    TORCH_CHECK(M <= 64 && (K % 64) == 0, "fp8_mma_prequant_cuda: M<=64, K%64==0");
    bool has_add = add_in.has_value() && add_in.value().defined();
    const uint8_t* xqp = x_q.data_ptr<uint8_t>();
    const float* sxp = s_x.data_ptr<float>();
    const uint8_t* wqp = w_u8.data_ptr<uint8_t>();
    const float* swp = scale_w.data_ptr<float>();
    const __nv_bfloat16* addp = has_add ? reinterpret_cast<const __nv_bfloat16*>(add_in.value().data_ptr()) : nullptr;
    __nv_bfloat16* obf = f32 ? nullptr : reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    float* of32 = f32 ? out.data_ptr<float>() : nullptr;

#define LAUNCH_LDGX(MAXM, WNT, NW, SI, ADD) \
    fp8_mma_ldgx_kernel<MAXM, WNT, NW, SI, ADD><<<(N + (NW * WNT * 8) - 1) / (NW * WNT * 8), NW * 32, 0, stream>>>( \
        xqp, sxp, wqp, swp, addp, obf, of32, M, N, K)
#define LAUNCH_MT(MT, WNT, NW, SI, ADD) \
    fp8_mma_mt_ldgx_kernel<MT, WNT, NW, SI, ADD><<<(N + (NW * WNT * 8) - 1) / (NW * WNT * 8), NW * 32, 0, stream>>>( \
        xqp, sxp, wqp, swp, addp, obf, of32, M, N, K)

    if (M <= 8) {
        if (silu_inter) {
            if (N <= 16384) { LAUNCH_LDGX(8, 1, 1, true, false); }
            else { LAUNCH_LDGX(8, 1, 4, true, false); }
        } else if (has_add) {
            if (N <= 16384) { LAUNCH_LDGX(8, 1, 1, false, true); }
            else { LAUNCH_LDGX(8, 1, 4, false, true); }
        } else {
            if (N <= 16384) { LAUNCH_LDGX(8, 1, 1, false, false); }
            else { LAUNCH_LDGX(8, 1, 4, false, false); }
        }
    } else if (M <= 16) {
        if (silu_inter) {
            if (N <= 16384) { LAUNCH_LDGX(16, 1, 1, true, false); }
            else { LAUNCH_LDGX(16, 1, 4, true, false); }
        } else if (has_add) {
            if (N <= 16384) { LAUNCH_LDGX(16, 1, 1, false, true); }
            else { LAUNCH_LDGX(16, 1, 4, false, true); }
        } else {
            if (N <= 16384) { LAUNCH_LDGX(16, 1, 1, false, false); }
            else { LAUNCH_LDGX(16, 1, 4, false, false); }
        }
    } else if (M <= 32) {
        if (silu_inter) {
            if (N <= 1024) { LAUNCH_MT(2, 1, 2, true, false); }
            else if (N <= 2048) { LAUNCH_MT(2, 2, 2, true, false); }
            else { LAUNCH_MT(2, 2, 4, true, false); }
        } else if (has_add) {
            if (N <= 1024) { LAUNCH_MT(2, 1, 2, false, true); }
            else if (N <= 2048) { LAUNCH_MT(2, 2, 2, false, true); }
            else { LAUNCH_MT(2, 2, 4, false, true); }
        } else {
            if (N <= 1024) { LAUNCH_MT(2, 1, 2, false, false); }
            else if (N <= 2048) { LAUNCH_MT(2, 2, 2, false, false); }
            else { LAUNCH_MT(2, 2, 4, false, false); }
        }
    } else {
        if (silu_inter) { LAUNCH_MT(4, 1, 4, true, false); }
        else if (has_add) { LAUNCH_MT(4, 1, 4, false, true); }
        else { LAUNCH_MT(4, 1, 4, false, false); }
    }
#undef LAUNCH_LDGX
#undef LAUNCH_MT
}

void qwen4_hc_norm_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor y, int64_t G, double eps) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int M = (int)x.size(0), N = (int)x.size(1);
    if (M == 0) return;
    dim3 grid(M, N / (int)G);
    qwen4_hc_norm_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
        (int)x.stride(0), (int)y.stride(0), (int)G, (float)eps
    );
}

void qwen4_inject_norm_cuda(
    torch::Tensor h0, torch::Tensor out, torch::Tensor d, int64_t R,
    c10::optional<torch::Tensor> w_next,
    torch::Tensor hn, c10::optional<torch::Tensor> nn,
    int64_t hc, double eps
) {
    const at::cuda::OptionalCUDAGuard guard(h0.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int M = (int)h0.size(0), N = (int)h0.size(1), G = N / (int)hc;
    if (M == 0) return;
    bool has_norm = w_next.has_value() && w_next.value().defined();
    bool d_f32 = (d.dtype() == torch::kFloat);
    float inv_hc = 1.0f / (float)hc;
    dim3 grid(M, (int)hc);
    const auto* h0p = reinterpret_cast<const __nv_bfloat16*>(h0.data_ptr());
    const auto* op = reinterpret_cast<const __nv_bfloat16*>(out.data_ptr());
    const void* dp = d.data_ptr();
    const auto* wp = has_norm ? reinterpret_cast<const __nv_bfloat16*>(w_next.value().data_ptr()) : nullptr;
    auto* hnp = reinterpret_cast<__nv_bfloat16*>(hn.data_ptr());
    auto* nnp = has_norm ? reinterpret_cast<__nv_bfloat16*>(nn.value().data_ptr()) : nullptr;

    bool stream_nn = (M >= 512);
    if (d_f32 && has_norm) {
        if (stream_nn) {
            qwen4_inject_norm_kernel<true, true, true><<<grid, 256, 0, stream>>>(
                h0p, op, dp, wp, hnp, nnp, (int)h0.stride(0), (int)out.stride(0), (int)d.stride(0), (int)R, G, inv_hc, (float)eps);
        } else {
            qwen4_inject_norm_kernel<true, true, false><<<grid, 256, 0, stream>>>(
                h0p, op, dp, wp, hnp, nnp, (int)h0.stride(0), (int)out.stride(0), (int)d.stride(0), (int)R, G, inv_hc, (float)eps);
        }
    } else if (d_f32 && !has_norm) {
        qwen4_inject_norm_kernel<true, false, false><<<grid, 256, 0, stream>>>(
            h0p, op, dp, wp, hnp, nnp, (int)h0.stride(0), (int)out.stride(0), (int)d.stride(0), (int)R, G, inv_hc, (float)eps);
    } else if (!d_f32 && has_norm) {
        if (stream_nn) {
            qwen4_inject_norm_kernel<false, true, true><<<grid, 256, 0, stream>>>(
                h0p, op, dp, wp, hnp, nnp, (int)h0.stride(0), (int)out.stride(0), (int)d.stride(0), (int)R, G, inv_hc, (float)eps);
        } else {
            qwen4_inject_norm_kernel<false, true, false><<<grid, 256, 0, stream>>>(
                h0p, op, dp, wp, hnp, nnp, (int)h0.stride(0), (int)out.stride(0), (int)d.stride(0), (int)R, G, inv_hc, (float)eps);
        }
    } else {
        qwen4_inject_norm_kernel<false, false, false><<<grid, 256, 0, stream>>>(
            h0p, op, dp, wp, hnp, nnp, (int)h0.stride(0), (int)out.stride(0), (int)d.stride(0), (int)R, G, inv_hc, (float)eps);
    }
}

void qwen4_hc_silu_bf16_cuda(torch::Tensor d, torch::Tensor a, int64_t hc) {
    const at::cuda::OptionalCUDAGuard guard(d.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int M = (int)d.size(0), N = (int)d.size(1), R = (int)a.size(1);
    if (M == 0) return;
    int total = M * (R >> 2);
    qwen4_hc_silu_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(d.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(a.data_ptr()),
        M, N, R, 1.0f / (float)hc
    );
}

void qwen4_hc_down_mma_cuda(
    torch::Tensor x, torch::Tensor w, torch::Tensor p_ws, torch::Tensor cnt_ws,
    torch::Tensor d_out, torch::Tensor a_out, int64_t hc
) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int M = (int)x.size(0), K = (int)x.size(1), N = (int)w.size(0), R = (int)a_out.size(1);
    if (M == 0) return;
    TORCH_CHECK(M <= 64 && (K % 64) == 0, "qwen4_hc_down_mma_cuda: M<=64, K%64==0");
    int nb = (N + 31) / 32;
    float inv_hc = 1.0f / (float)hc;
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
    float* pp = p_ws.data_ptr<float>();
    int32_t* cp = cnt_ws.data_ptr<int32_t>();
    float* dp = d_out.data_ptr<float>();
    auto* ap = reinterpret_cast<__nv_bfloat16*>(a_out.data_ptr());
    bool split16 = (K >= 2048 && (K % 1024) == 0);
    if (split16) {
        dim3 g(nb, 16);
        if (M <= 8) qwen4_hc_down_mma_kernel<8, 16><<<g, 128, 0, stream>>>(xp, wp, pp, cp, dp, ap, M, N, K, R, inv_hc);
        else if (M <= 16) qwen4_hc_down_mma_kernel<16, 16><<<g, 128, 0, stream>>>(xp, wp, pp, cp, dp, ap, M, N, K, R, inv_hc);
        else if (M <= 32) qwen4_hc_down_mma_kernel<32, 16><<<g, 128, 0, stream>>>(xp, wp, pp, cp, dp, ap, M, N, K, R, inv_hc);
        else qwen4_hc_down_mma_kernel<64, 16><<<g, 128, 0, stream>>>(xp, wp, pp, cp, dp, ap, M, N, K, R, inv_hc);
    } else {
        dim3 g(nb, 1);
        if (M <= 8) qwen4_hc_down_mma_kernel<8, 1><<<g, 128, 0, stream>>>(xp, wp, pp, cp, dp, ap, M, N, K, R, inv_hc);
        else if (M <= 16) qwen4_hc_down_mma_kernel<16, 1><<<g, 128, 0, stream>>>(xp, wp, pp, cp, dp, ap, M, N, K, R, inv_hc);
        else if (M <= 32) qwen4_hc_down_mma_kernel<32, 1><<<g, 128, 0, stream>>>(xp, wp, pp, cp, dp, ap, M, N, K, R, inv_hc);
        else qwen4_hc_down_mma_kernel<64, 1><<<g, 128, 0, stream>>>(xp, wp, pp, cp, dp, ap, M, N, K, R, inv_hc);
    }
}

void qwen4_hc_up_mma_cuda(
    torch::Tensor a, torch::Tensor n, torch::Tensor w, torch::Tensor x_out, int64_t hc
) {
    const at::cuda::OptionalCUDAGuard guard(a.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int M = (int)a.size(0), R = (int)a.size(1), H = (int)x_out.size(1);
    if (M == 0) return;
    TORCH_CHECK(M <= 64 && hc == 4 && (H % 8) == 0 && (R % 32) == 0, "qwen4_hc_up_mma_cuda shapes");
    size_t smem = (size_t)4 * M * 8 * sizeof(float);
    int grid = H / 8;
    float inv_hc = 1.0f / (float)hc;
    const auto* ap = reinterpret_cast<const __nv_bfloat16*>(a.data_ptr());
    const auto* np = reinterpret_cast<const __nv_bfloat16*>(n.data_ptr());
    const auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
    auto* xp = reinterpret_cast<__nv_bfloat16*>(x_out.data_ptr());
    if (M <= 8) qwen4_hc_up_mma_kernel<8><<<grid, 128, smem, stream>>>(ap, np, wp, xp, M, H, R, inv_hc);
    else if (M <= 16) qwen4_hc_up_mma_kernel<16><<<grid, 128, smem, stream>>>(ap, np, wp, xp, M, H, R, inv_hc);
    else if (M <= 32) qwen4_hc_up_mma_kernel<32><<<grid, 128, smem, stream>>>(ap, np, wp, xp, M, H, R, inv_hc);
    else qwen4_hc_up_mma_kernel<64><<<grid, 128, smem, stream>>>(ap, np, wp, xp, M, H, R, inv_hc);
}

void qwen4_bf16_gemv_rows_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor out, bool out_f32) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int M = (int)x.size(0), K = (int)x.size(1), N = (int)w.size(0);
    if (M == 0 || N == 0) return;
    dim3 g((N + 3) / 4, (M + 7) / 8);
    if (out_f32) {
        qwen4_bf16_gemv_rows_kernel<true><<<g, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
            out.data_ptr(), M, N, K
        );
    } else {
        qwen4_bf16_gemv_rows_kernel<false><<<g, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
            out.data_ptr(), M, N, K
        );
    }
}

void qwen4_softmax_topk8_shgate_cuda(
    torch::Tensor lg, torch::Tensor ids, torch::Tensor wts, torch::Tensor shg, int64_t E, bool norm_topk
) {
    const at::cuda::OptionalCUDAGuard guard(lg.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int M = (int)lg.size(0), ldl = (int)lg.stride(0);
    if (M == 0) return;
    int grid = (M + 3) / 4;
    if (lg.dtype() == torch::kFloat) {
        qwen4_softmax_topk8_shgate_kernel<true><<<grid, 128, 0, stream>>>(
            lg.data_ptr(), ids.data_ptr<int32_t>(), wts.data_ptr<float>(), shg.data_ptr<float>(), M, (int)E, ldl, norm_topk
        );
    } else {
        qwen4_softmax_topk8_shgate_kernel<false><<<grid, 128, 0, stream>>>(
            lg.data_ptr(), ids.data_ptr<int32_t>(), wts.data_ptr<float>(), shg.data_ptr<float>(), M, (int)E, ldl, norm_topk
        );
    }
}

void qwen4_nvfp4_moe_decode_cuda(
    torch::Tensor x_q, torch::Tensor x_sf, torch::Tensor x_rs,
    torch::Tensor topk_idx, torch::Tensor topk_w,
    torch::Tensor w13, torch::Tensor w13_sf, torch::Tensor w13_outer,
    torch::Tensor w2, torch::Tensor w2_sf, torch::Tensor w2_outer,
    torch::Tensor ex_cnt, torch::Tensor ex_tok, torch::Tensor ex_ms,
    torch::Tensor active_ex, torch::Tensor active_n,
    torch::Tensor act_bf16, torch::Tensor act_q, torch::Tensor act_sf, torch::Tensor act_rs,
    torch::Tensor down_bf16,
    c10::optional<torch::Tensor> shared_out, c10::optional<torch::Tensor> shg,
    torch::Tensor out
) {
    const at::cuda::OptionalCUDAGuard guard(x_q.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int M = (int)x_q.size(0);
    int K_top = (int)topk_idx.size(1);
    int E = (int)w13.size(0);
    int I = (int)w13.size(1) / 2;
    int H = (int)w2.size(1);
    int CAP = (int)ex_tok.size(1);
    int n_pairs = M * K_top;
    if (M == 0) return;

    int max_active = (n_pairs < E) ? n_pairs : E;
    const uint8_t* xqp = x_q.data_ptr<uint8_t>();
    const uint8_t* xsfp = x_sf.data_ptr<uint8_t>();
    const float* xrsp = x_rs.data_ptr<float>();
    const int32_t* idp = topk_idx.data_ptr<int32_t>();
    const float* wp = topk_w.data_ptr<float>();
    const uint8_t* w13p = w13.data_ptr<uint8_t>();
    const uint8_t* w13sfp = reinterpret_cast<const uint8_t*>(w13_sf.data_ptr());
    const float* w13op = w13_outer.data_ptr<float>();
    const uint8_t* w2p = w2.data_ptr<uint8_t>();
    const uint8_t* w2sfp = reinterpret_cast<const uint8_t*>(w2_sf.data_ptr());
    const float* w2op = w2_outer.data_ptr<float>();
    int32_t* cntp = ex_cnt.data_ptr<int32_t>();
    int32_t* tokp = ex_tok.data_ptr<int32_t>();
    int32_t* msp = ex_ms.data_ptr<int32_t>();
    int32_t* aexp = active_ex.data_ptr<int32_t>();
    int32_t* anp = active_n.data_ptr<int32_t>();
    auto* actbp = reinterpret_cast<__nv_bfloat16*>(act_bf16.data_ptr());
    uint8_t* actqp = act_q.data_ptr<uint8_t>();
    uint8_t* actsfp = act_sf.data_ptr<uint8_t>();
    float* actrsp = act_rs.data_ptr<float>();
    auto* downp = reinterpret_cast<__nv_bfloat16*>(down_bf16.data_ptr());

    if (M == 1) {
        dim3 g1((I + 15) / 16, K_top);
        qwen4_nvfp4_fc1_ldg_kernel<true><<<g1, 64, 0, stream>>>(
            xqp, xsfp, xrsp, idp, cntp, tokp, msp, aexp, anp, w13p, w13sfp, w13op, actbp, I, H, CAP
        );
        quant_nvfp4_512_46_kernel<<<n_pairs, 32, 0, stream>>>(actbp, actqp, actsfp, actrsp, n_pairs);
        dim3 g2((H + 31) / 32, K_top);
        qwen4_nvfp4_fc2_ldg_kernel<true><<<g2, 64, 0, stream>>>(
            actqp, actsfp, actrsp, idp, cntp, msp, aexp, anp, w2p, w2sfp, w2op, downp, H, I, CAP
        );
    } else if (M <= 8) {
        build_expert_map_active_kernel<<<1, 256, 0, stream>>>(idp, cntp, tokp, msp, aexp, anp, M, K_top, E, CAP);
        dim3 g1((I + 15) / 16, max_active);
        qwen4_nvfp4_fc1_ldg_kernel<false><<<g1, 64, 0, stream>>>(
            xqp, xsfp, xrsp, idp, cntp, tokp, msp, aexp, anp, w13p, w13sfp, w13op, actbp, I, H, CAP
        );
        quant_nvfp4_512_46_kernel<<<n_pairs, 32, 0, stream>>>(actbp, actqp, actsfp, actrsp, n_pairs);
        dim3 g2((H + 31) / 32, max_active);
        qwen4_nvfp4_fc2_ldg_kernel<false><<<g2, 64, 0, stream>>>(
            actqp, actsfp, actrsp, idp, cntp, msp, aexp, anp, w2p, w2sfp, w2op, downp, H, I, CAP
        );
    } else {
        build_expert_map_active_kernel<<<1, 256, 0, stream>>>(idp, cntp, tokp, msp, aexp, anp, M, K_top, E, CAP);
        int max_c = (M <= 16) ? 16 : 32;
        size_t sm1 = (size_t)max_c * ((H / 2) + 16 + (H / 16));
        size_t sm2 = (size_t)max_c * ((I / 2) + 16 + (I / 16));
        dim3 g1((I + 31) / 32, max_active);
        dim3 g2((H + 63) / 64, max_active);
        if (max_c == 16) {
            qwen4_nvfp4_fc1_bf16_kernel<16, true><<<g1, 128, sm1, stream>>>(
                xqp, xsfp, xrsp, cntp, tokp, msp, aexp, anp, w13p, w13sfp, w13op, actbp, I, H, CAP
            );
            quant_nvfp4_512_46_kernel<<<n_pairs, 32, 0, stream>>>(actbp, actqp, actsfp, actrsp, n_pairs);
            qwen4_nvfp4_fc2_kernel<16, true><<<g2, 128, sm2, stream>>>(
                actqp, actsfp, actrsp, cntp, msp, aexp, anp, w2p, w2sfp, w2op, downp, H, I, CAP
            );
        } else {
            qwen4_nvfp4_fc1_bf16_kernel<32, false><<<g1, 128, sm1, stream>>>(
                xqp, xsfp, xrsp, cntp, tokp, msp, aexp, anp, w13p, w13sfp, w13op, actbp, I, H, CAP
            );
            quant_nvfp4_512_46_kernel<<<n_pairs, 32, 0, stream>>>(actbp, actqp, actsfp, actrsp, n_pairs);
            qwen4_nvfp4_fc2_kernel<32, false><<<g2, 128, sm2, stream>>>(
                actqp, actsfp, actrsp, cntp, msp, aexp, anp, w2p, w2sfp, w2op, downp, H, I, CAP
            );
        }
    }

    bool has_sh = shared_out.has_value() && shared_out.value().defined() && shg.has_value() && shg.value().defined();
    dim3 gr(M, (H + 255) / 256);
    if (has_sh) {
        qwen4_moe_weighted_reduce_gated_shared_kernel<true><<<gr, 32, 0, stream>>>(
            downp, idp, wp,
            reinterpret_cast<const __nv_bfloat16*>(shared_out.value().data_ptr()),
            shg.value().data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), H, K_top
        );
    } else {
        qwen4_moe_weighted_reduce_gated_shared_kernel<false><<<gr, 32, 0, stream>>>(
            downp, idp, wp, nullptr, nullptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), H, K_top
        );
    }
}

void qwen4_fi_gather_reduce_gated_shared_cuda(
    torch::Tensor down_sorted, torch::Tensor pair_to_dst, torch::Tensor topk_w,
    torch::Tensor shared_out, torch::Tensor shg, torch::Tensor out, int64_t K_top
) {
    const at::cuda::OptionalCUDAGuard guard(down_sorted.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int M = (int)out.size(0), H = (int)out.size(1);
    if (M == 0) return;
    qwen4_fi_gather_reduce_gated_shared_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(down_sorted.data_ptr()),
        pair_to_dst.data_ptr<int32_t>(), topk_w.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(shared_out.data_ptr()),
        shg.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, H, (int)K_top
    );
}

void qwen4_gdn_pre_multi_cuda(
    torch::Tensor entries, torch::Tensor conv_w, torch::Tensor a_log, torch::Tensor dt_bias, int64_t rows_max
) {
    const at::cuda::OptionalCUDAGuard guard(entries.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int n_ent = (int)entries.size(0);
    if (n_ent == 0 || rows_max <= 0) return;
    int C = (int)conv_w.size(0), H = (int)a_log.numel();
    int nC = (C + 255) / 256;
    dim3 g(nC + 1, (int)rows_max, n_ent);
    qwen4_gdn_pre_multi_kernel<<<g, 256, 0, stream>>>(
        entries.data_ptr<int64_t>(),
        reinterpret_cast<const __nv_bfloat16*>(conv_w.data_ptr()),
        a_log.data_ptr<float>(), dt_bias.data_ptr<float>(), C, nC, H
    );
}

void qwen4_gdn_pre_chunk_cuda(
    torch::Tensor x, torch::Tensor cs, torch::Tensor w, torch::Tensor y,
    torch::Tensor ab, torch::Tensor alog, torch::Tensor dtb, torch::Tensor g, torch::Tensor beta,
    int64_t l2_limit
) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int M = (int)x.size(0), C = (int)w.size(0), H = (int)alog.numel();
    if (M == 0) return;
    int nC = (C + 255) / 256;
    dim3 gr(nC + 1, (M + 15) / 16);
    qwen4_gdn_pre_chunk_kernel<<<gr, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(cs.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(ab.data_ptr()),
        alog.data_ptr<float>(), dtb.data_ptr<float>(),
        g.data_ptr<float>(), beta.data_ptr<float>(),
        M, C, nC, (int)x.stride(0), (int)ab.stride(0), H, (int)l2_limit
    );
    qwen4_gdn_conv_shift_chunk_kernel<<<nC, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(cs.data_ptr()),
        M, C, (int)x.stride(0)
    );
}

void qwen4_qsa_prep_chunk_cuda(
    torch::Tensor qkv, torch::Tensor iqk,
    torch::Tensor qw, torch::Tensor kw, torch::Tensor qln,
    torch::Tensor cos, torch::Tensor sin,
    torch::Tensor q_out, torch::Tensor kc, torch::Tensor vc, torch::Tensor ikc,
    c10::optional<torch::Tensor> iq_out,
    int64_t L, int64_t delta, int64_t ioff, int64_t hq, int64_t hk, int64_t nhi, int64_t dense_end,
    double eps, bool mrope
) {
    const at::cuda::OptionalCUDAGuard guard(qkv.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int M = (int)qkv.size(0);
    if (M == 0) return;
    bool has_iq = iq_out.has_value() && iq_out.value().defined() && dense_end < M;
    int blocks_x = (int)(hq + 2 * hk + 1 + (has_iq ? nhi : 0));
    dim3 g(blocks_x, M);
    qwen4_qsa_prep_chunk_kernel<<<g, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(iqk.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(qw.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(kw.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(qln.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(cos.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(sin.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(kc.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(vc.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(ikc.data_ptr()),
        has_iq ? reinterpret_cast<__nv_bfloat16*>(iq_out.value().data_ptr()) : nullptr,
        M, (int)L, (int)delta, (int)kc.size(1), (int)qkv.stride(0), (int)iqk.stride(0), (int)ioff,
        (int)hq, (int)hk, (int)nhi, (int)cos.size(1), (int)dense_end, (float)eps, mrope
    );
}

void qwen4_qsa_score_prefill_cuda(
    torch::Tensor iq, torch::Tensor pool, torch::Tensor comp_blk, torch::Tensor sc
) {
    const at::cuda::OptionalCUDAGuard guard(iq.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int nt = (int)iq.size(0), b_new = (int)sc.size(1);
    if (nt == 0 || b_new == 0) return;
    dim3 g((nt + 31) / 32, (b_new + 63) / 64);
    float scale = 1.0f / std::sqrt(128.0f);
    qwen4_qsa_score_prefill_kernel<<<g, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(iq.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(pool.data_ptr()),
        comp_blk.data_ptr<int32_t>(),
        sc.data_ptr<float>(),
        nt, b_new, scale
    );
}

void qwen4_qsa_topk_blocks_cuda(
    torch::Tensor sc, c10::optional<torch::Tensor> comp_blk, torch::Tensor sel_blk
) {
    const at::cuda::OptionalCUDAGuard guard(sc.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int M = (int)sc.size(0), NB = (int)sc.size(1);
    if (M == 0) return;
    const int32_t* cp = (comp_blk.has_value() && comp_blk.value().defined()) ? comp_blk.value().data_ptr<int32_t>() : nullptr;
    qwen4_qsa_topk_blocks_kernel<<<M, 512, 0, stream>>>(
        sc.data_ptr<float>(), cp, sel_blk.data_ptr<int32_t>(), NB
    );
}

void qwen4_qsa_sparse_fa_prefill_cuda(
    torch::Tensor q, torch::Tensor kc, torch::Tensor vc,
    torch::Tensor sel_blk, torch::Tensor q_vis, torch::Tensor comp_blk,
    torch::Tensor u_blk, torch::Tensor u_mask, torch::Tensor u_cnt,
    torch::Tensor out
) {
    const at::cuda::OptionalCUDAGuard guard(q.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int nt = (int)q.size(0);
    if (nt == 0) return;
    int n_groups = (nt + 15) / 16;
    int max_u = (int)u_blk.size(1);

    qwen4_qsa_group16_union_kernel<<<n_groups, 32, 0, stream>>>(
        sel_blk.data_ptr<int32_t>(), u_blk.data_ptr<int32_t>(),
        reinterpret_cast<uint16_t*>(u_mask.data_ptr()), u_cnt.data_ptr<int32_t>(),
        nt, max_u
    );

    dim3 g(n_groups, 2);
    float scale_log2 = (1.0f / std::sqrt(256.0f)) * 1.4426950408889634f;
    qwen4_qsa_sparse_fa_prefill_kernel<<<g, 512, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(kc.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(vc.data_ptr()),
        u_blk.data_ptr<int32_t>(), reinterpret_cast<const uint16_t*>(u_mask.data_ptr()), u_cnt.data_ptr<int32_t>(),
        q_vis.data_ptr<int32_t>(), comp_blk.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        nt, (int)kc.size(1), max_u, kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1),
        scale_log2
    );
}

void qwen4_qsa_scores_decode_cuda(
    torch::Tensor iq, torch::Tensor pool, torch::Tensor own, torch::Tensor qctl, torch::Tensor sc
) {
    const at::cuda::OptionalCUDAGuard guard(iq.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int M = (int)iq.size(0), NB = (int)sc.size(1), NO = (int)own.size(1);
    if (M == 0 || NB == 0) return;
    float inv_sqrt128 = 1.0f / std::sqrt(128.0f);
    qwen4_qsa_scores_decode_kernel<<<(NB + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(iq.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(pool.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(own.data_ptr()),
        qctl.data_ptr<int32_t>(), sc.data_ptr<float>(),
        M, NB, NO, inv_sqrt128
    );
}

void qwen4_nvfp4_linear_ldg_cuda(
    torch::Tensor x_q, torch::Tensor x_sf, torch::Tensor x_rs,
    torch::Tensor w_q, torch::Tensor w_sf, torch::Tensor w_rs,
    torch::Tensor out
) {
    const at::cuda::OptionalCUDAGuard guard(x_q.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int M = (int)x_q.size(0), N = (int)w_q.size(0), K = (int)x_q.size(1) * 2;
    if (M == 0 || N == 0) return;
    TORCH_CHECK(M <= 64 && (K % 128) == 0, "qwen4_nvfp4_linear_ldg_cuda: M<=64, K%128==0");
    const uint8_t* xqp = x_q.data_ptr<uint8_t>();
    const uint8_t* xsfp = x_sf.data_ptr<uint8_t>();
    const float* xrsp = x_rs.data_ptr<float>();
    const uint8_t* wqp = w_q.data_ptr<uint8_t>();
    const uint8_t* wsfp = reinterpret_cast<const uint8_t*>(w_sf.data_ptr());
    const float* wrsp = w_rs.data_ptr<float>();
    auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    int grid = (N + 63) / 64;
    if (M <= 16) qwen4_nvfp4_linear_ldg_kernel<1, 2, 4><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, op, M, N, K);
    else if (M <= 32) qwen4_nvfp4_linear_ldg_kernel<2, 2, 4><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, op, M, N, K);
    else qwen4_nvfp4_linear_ldg_kernel<4, 2, 4><<<grid, 128, 0, stream>>>(xqp, xsfp, xrsp, wqp, wsfp, wrsp, op, M, N, K);
}

void dflash2_conv_prep_fp8_cuda(
    torch::Tensor x, torch::Tensor coef, torch::Tensor base,
    torch::Tensor y_fp8, torch::Tensor s_fp8, int64_t blk
) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int T = (int)x.size(0);
    if (T == 0) return;
    dflash2_grouped_conv2_2048_kernel<true, false><<<T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(coef.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(base.data_ptr()),
        nullptr, nullptr, nullptr, nullptr,
        y_fp8.data_ptr<uint8_t>(), s_fp8.data_ptr<float>(),
        (int)blk, (int)coef.stride(0), 0, 0.0f
    );
}

void dflash2_conv_finish_add_rms_cuda(
    torch::Tensor x, torch::Tensor coef, torch::Tensor base,
    torch::Tensor h_res, c10::optional<torch::Tensor> w_norm,
    torch::Tensor h_out, c10::optional<torch::Tensor> y_norm,
    int64_t blk, double eps
) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int T = (int)x.size(0);
    if (T == 0) return;
    bool has_n = w_norm.has_value() && w_norm.value().defined();
    dflash2_grouped_conv2_2048_kernel<false, true><<<T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(coef.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(base.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(h_res.data_ptr()),
        has_n ? reinterpret_cast<const __nv_bfloat16*>(w_norm.value().data_ptr()) : nullptr,
        reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr()),
        has_n ? reinterpret_cast<__nv_bfloat16*>(y_norm.value().data_ptr()) : nullptr,
        nullptr, nullptr,
        (int)blk, (int)coef.stride(0), 256, (float)eps
    );
}

void dflash2_rms_2048_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor y, double eps) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int T = (int)x.size(0);
    if (T == 0) return;
    dflash2_rms_2048_kernel<<<T, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), (float)eps
    );
}

void dflash2_qk_norm_rope_cuda(
    torch::Tensor qkv, torch::Tensor qw, torch::Tensor kw,
    torch::Tensor cos, torch::Tensor sin,
    torch::Tensor q_out, torch::Tensor bk_out, torch::Tensor bv_out,
    int64_t B, int64_t blk, int64_t Hq, int64_t Hk, double eps
) {
    const at::cuda::OptionalCUDAGuard guard(qkv.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int T = (int)(B * blk);
    if (T == 0) return;
    dim3 g(((int)(Hq + 2 * Hk) + 3) / 4, T);
    dflash2_qk_norm_rope_kernel<<<g, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(qw.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(kw.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(cos.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(sin.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(bk_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(bv_out.data_ptr()),
        (int)B, (int)blk, (int)Hq, (int)Hk, (float)eps
    );
}

void dflash2_topk16_select_greedy_cuda(
    torch::Tensor logits, torch::Tensor anchors, torch::Tensor h_proj,
    torch::Tensor pred_cb, torch::Tensor succ_cb,
    torch::Tensor part_v, torch::Tensor part_i, torch::Tensor vals_k, torch::Tensor cand_ids,
    torch::Tensor out, int64_t B, int64_t S, double out_mult, double softcap
) {
    const at::cuda::OptionalCUDAGuard guard(logits.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int M = (int)logits.size(0), V = (int)logits.size(1);
    int n_chunks = (V + 4095) / 4096;
    dim3 g1(n_chunks, M);
    dflash2_topk16_stage1_kernel<<<g1, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()),
        part_v.data_ptr<float>(), part_i.data_ptr<int32_t>(), M, V, n_chunks
    );
    dflash2_topk16_stage2_kernel<<<M, 256, 0, stream>>>(
        part_v.data_ptr<float>(), part_i.data_ptr<int32_t>(),
        vals_k.data_ptr<float>(), cand_ids.data_ptr<int32_t>(), n_chunks * 16
    );
    dflash2_select_greedy_kernel<<<(int)B, 256, 0, stream>>>(
        anchors.data_ptr<int64_t>(),
        reinterpret_cast<const __nv_bfloat16*>(h_proj.data_ptr()),
        vals_k.data_ptr<float>(), cand_ids.data_ptr<int32_t>(),
        reinterpret_cast<const __nv_bfloat16*>(pred_cb.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(succ_cb.data_ptr()),
        out.data_ptr<float>(), (int)S, (float)out_mult, (float)softcap
    );
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quant_fp8_rows_fast_cuda", &quant_fp8_rows_fast_cuda);
    m.def("quant_2048_fp8_nv4_cuda", &quant_2048_fp8_nv4_cuda);
    m.def("silu_mul_quant_fp8_cuda", &silu_mul_quant_fp8_cuda);
    m.def("qsa_gate_mul_quant_fp8_cuda", &qsa_gate_mul_quant_fp8_cuda);
    m.def("gdn_gated_norm_quant_fp8_cuda", &gdn_gated_norm_quant_fp8_cuda);
    m.def("fp8_mma_prequant_cuda", &fp8_mma_prequant_cuda);
    m.def("qwen4_hc_norm_cuda", &qwen4_hc_norm_cuda);
    m.def("qwen4_inject_norm_cuda", &qwen4_inject_norm_cuda);
    m.def("qwen4_hc_silu_bf16_cuda", &qwen4_hc_silu_bf16_cuda);
    m.def("qwen4_hc_down_mma_cuda", &qwen4_hc_down_mma_cuda);
    m.def("qwen4_hc_up_mma_cuda", &qwen4_hc_up_mma_cuda);
    m.def("qwen4_bf16_gemv_rows_cuda", &qwen4_bf16_gemv_rows_cuda);
    m.def("qwen4_softmax_topk8_shgate_cuda", &qwen4_softmax_topk8_shgate_cuda);
    m.def("qwen4_nvfp4_moe_decode_cuda", &qwen4_nvfp4_moe_decode_cuda);
    m.def("qwen4_fi_gather_reduce_gated_shared_cuda", &qwen4_fi_gather_reduce_gated_shared_cuda);
    m.def("qwen4_gdn_pre_multi_cuda", &qwen4_gdn_pre_multi_cuda);
    m.def("qwen4_gdn_pre_chunk_cuda", &qwen4_gdn_pre_chunk_cuda);
    m.def("qwen4_qsa_prep_chunk_cuda", &qwen4_qsa_prep_chunk_cuda);
    m.def("qwen4_qsa_score_prefill_cuda", &qwen4_qsa_score_prefill_cuda);
    m.def("qwen4_qsa_topk_blocks_cuda", &qwen4_qsa_topk_blocks_cuda);
    m.def("qwen4_qsa_sparse_fa_prefill_cuda", &qwen4_qsa_sparse_fa_prefill_cuda);
    m.def("qwen4_qsa_scores_decode_cuda", &qwen4_qsa_scores_decode_cuda);
    m.def("qwen4_nvfp4_linear_ldg_cuda", &qwen4_nvfp4_linear_ldg_cuda);
    m.def("dflash2_conv_prep_fp8_cuda", &dflash2_conv_prep_fp8_cuda);
    m.def("dflash2_conv_finish_add_rms_cuda", &dflash2_conv_finish_add_rms_cuda);
    m.def("dflash2_rms_2048_cuda", &dflash2_rms_2048_cuda);
    m.def("dflash2_qk_norm_rope_cuda", &dflash2_qk_norm_rope_cuda);
    m.def("dflash2_topk16_select_greedy_cuda", &dflash2_topk16_select_greedy_cuda);
}
