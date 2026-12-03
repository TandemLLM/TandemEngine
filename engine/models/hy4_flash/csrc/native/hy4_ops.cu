// Wave 3 Batch 2: Exact 0-bit-diff CUDA kernels for Hy4-flash decode/verify hot ops:
//   1. hy4_gemv_exact_cuda  : Exact K_._gemv(KB=4096, num_warps=8) PTX tree with TN=4 register reuse & 3 barriers
//                             (router [512, 3072] fp16 + sig, tok_key [128, 3072] bf16, hw [16, 3072] bf16)
//   2. hy4_router_topk_cuda : Exact K_._router_topk(EB=512, KK=16) register-resident top-k
//   3. hy4_grp_key_fused    : 1-launch gather + KB=128 exact val/gat + APE + 4-row softmax pool + norm + grope rot
//   4. hy4_idx_topk_select  : 1-launch bitonic (N<=8192) / 4-pass radix (N>8192) topk_stable + remap + sort + pq/valid/pick
//   5. hy4_ckv_norm_rot_store / hy4_add_rms_norm : Exact K_._norm + K_._rot fusions

namespace {

__device__ __forceinline__ float hy4_triton_exp(float x) {
    float y = __fmul_rn(x, 1.44269504088896340736f);
    float r;
    asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(y));
    return r;
}

__device__ __forceinline__ float hy4_triton_div(float a, float b) {
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float hy4_triton_sqrt(float a) {
    float r;
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ float hy4_triton_sigmoid(float x) {
    return hy4_triton_div(1.0f, __fadd_rn(1.0f, hy4_triton_exp(-x)));
}

__device__ __forceinline__ float hy4_bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}

__device__ __forceinline__ float hy4_f16_to_f32(uint16_t h) {
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

template <bool W_FP16>
__device__ __forceinline__ void hy4_unpack8(uint4 v, float out[8]) {
    const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint16_t lo = (uint16_t)(words[i] & 0xffffu);
        const uint16_t hi = (uint16_t)(words[i] >> 16);
        if constexpr (W_FP16) {
            out[2 * i]     = hy4_f16_to_f32(lo);
            out[2 * i + 1] = hy4_f16_to_f32(hi);
        } else {
            out[2 * i]     = hy4_bf16_to_f32(lo);
            out[2 * i + 1] = hy4_bf16_to_f32(hi);
        }
    }
}

// Exact per-thread 16-element dot matching K_._gemv(KB=4096, num_warps=8) PTX (fma on 0..9, mul+add on 10..15).
__device__ __forceinline__ float hy4_dot16_gemv_exact(const float x[16], const float w[16]) {
    float acc = __fmul_rn(x[1], w[1]);
    acc = fmaf(x[0], w[0], acc);
    acc = fmaf(x[2], w[2], acc);
    acc = fmaf(x[3], w[3], acc);
    acc = fmaf(x[4], w[4], acc);
    acc = fmaf(x[5], w[5], acc);
    acc = fmaf(x[6], w[6], acc);
    acc = fmaf(x[7], w[7], acc);
    acc = fmaf(x[8], w[8], acc);
    acc = fmaf(x[9], w[9], acc);
    acc = __fadd_rn(__fmul_rn(x[10], w[10]), acc);
    acc = __fadd_rn(__fmul_rn(x[11], w[11]), acc);
    acc = __fadd_rn(__fmul_rn(x[12], w[12]), acc);
    acc = __fadd_rn(__fmul_rn(x[13], w[13]), acc);
    acc = __fadd_rn(__fmul_rn(x[14], w[14]), acc);
    acc = __fadd_rn(__fmul_rn(x[15], w[15]), acc);
    return acc;
}

__device__ __forceinline__ float hy4_dot8_lo_gemv_exact(const float x[8], const float w[8]) {
    float acc = __fmul_rn(x[1], w[1]);
    acc = fmaf(x[0], w[0], acc);
    acc = fmaf(x[2], w[2], acc);
    acc = fmaf(x[3], w[3], acc);
    acc = fmaf(x[4], w[4], acc);
    acc = fmaf(x[5], w[5], acc);
    acc = fmaf(x[6], w[6], acc);
    acc = fmaf(x[7], w[7], acc);
    return __fadd_rn(0.f, acc);  // exact match to trailing +0.f fma/add on -0.0
}

__device__ __forceinline__ float hy4_warp_sum_bfly(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

// ------------------------------------------------------------------- 1. hy4_gemv_exact_cuda
// Exact 0-bit diff with K_._gemv(KB=4096, num_warps=8) for 2048 < K <= 4096 (K % 8 == 0).
// TN=2 with pre-unpacked fp32 weights in registers (zero fp16->fp32 inside M loop!) + fast pb==false 8-FMA path -> 3 CTAs/SM!
template <bool W_FP16, bool SIG, bool OUT_BF16>
__global__ void __launch_bounds__(256, 3) hy4_gemv_exact_kb4096_kernel(
        const __nv_bfloat16* __restrict__ X, int64_t sx,
        const void* __restrict__ W, int64_t sw,
        void* __restrict__ OUT, int M, int N, int K) {
    constexpr int TN = 2;
    constexpr int TM_B = 16;
    __shared__ float s_wsum[TM_B * TN][8];

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int j0 = (int)blockIdx.x * TN;
    const int ka = tid * 8;
    const int kb = ka + 2048;
    const bool pa = ka < K;
    const bool pb = kb < K;

    // Load & unpack TN=2 rows of W ONCE into fp32 registers (32 regs total; zero fp16->fp32 inside M loop!)
    float wf[TN][16];
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(W);
#pragma unroll
    for (int jj = 0; jj < TN; ++jj) {
        const int j = j0 + jj;
        if (j < N && pa) {
            hy4_unpack8<W_FP16>(*reinterpret_cast<const uint4*>(wp + (int64_t)j * sw + ka), wf[jj]);
        } else {
#pragma unroll
            for (int q = 0; q < 8; ++q) wf[jj][q] = 0.f;
        }
        if (j < N && pb) {
            hy4_unpack8<W_FP16>(*reinterpret_cast<const uint4*>(wp + (int64_t)j * sw + kb), wf[jj] + 8);
        } else {
#pragma unroll
            for (int q = 8; q < 16; ++q) wf[jj][q] = 0.f;
        }
    }

    for (int m0 = 0; m0 < M; m0 += TM_B) {
        const int mb = min(TM_B, M - m0);
        for (int dm = 0; dm < mb; ++dm) {
            const int m = m0 + dm;
            const uint16_t* xp = reinterpret_cast<const uint16_t*>(X + (int64_t)m * sx);
            float xf[16];
            if (pa) {
                hy4_unpack8<false>(*reinterpret_cast<const uint4*>(xp + ka), xf);
            } else {
#pragma unroll
                for (int q = 0; q < 8; ++q) xf[q] = 0.f;
            }
            if (pb) {
                hy4_unpack8<false>(*reinterpret_cast<const uint4*>(xp + kb), xf + 8);
#pragma unroll
                for (int jj = 0; jj < TN; ++jj) {
                    const float ws = hy4_warp_sum_bfly(hy4_dot16_gemv_exact(xf, wf[jj]));
                    if (lane == 0) s_wsum[dm * TN + jj][warp] = ws;
                }
            } else {
#pragma unroll
                for (int jj = 0; jj < TN; ++jj) {
                    const float ws = hy4_warp_sum_bfly(hy4_dot8_lo_gemv_exact(xf, wf[jj]));
                    if (lane == 0) s_wsum[dm * TN + jj][warp] = ws;
                }
            }
        }
        __syncthreads();
        // Reduce all mb * TN <= 64 slots across 8 warps in parallel (32 slots per pass, exact shfl_xor 4,2,1!)
        const int nslots = mb * TN;
        const int w_idx = tid & 7;
        for (int s = tid >> 3; s < nslots; s += 32) {
            float v = s_wsum[s][w_idx];
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
            if (w_idx == 0) {
                if constexpr (SIG) v = hy4_triton_sigmoid(v);
                const int dm = s / TN;
                const int jj = s % TN;
                const int j = j0 + jj;
                if (j < N) {
                    const int64_t idx = (int64_t)(m0 + dm) * N + j;
                    if constexpr (OUT_BF16) {
                        reinterpret_cast<__nv_bfloat16*>(OUT)[idx] = __float2bfloat16_rn(v);
                    } else {
                        reinterpret_cast<float*>(OUT)[idx] = v;
                    }
                }
            }
        }
        if (m0 + TM_B < M) __syncthreads();
    }
}

// Fused dual bf16 GEMV for sparse indexer: computes BOTH tok_key_raw [M, N1] AND hw [M, N2] (optional) in 1 launch!
__global__ void __launch_bounds__(256, 2) hy4_idx_tk_hw_gemv_kernel(
        const __nv_bfloat16* __restrict__ X, int64_t sx,
        const __nv_bfloat16* __restrict__ W1, int64_t sw1, __nv_bfloat16* __restrict__ OUT1, int N1,
        const __nv_bfloat16* __restrict__ W2, int64_t sw2, __nv_bfloat16* __restrict__ OUT2, int N2,
        int M, int K, int blk1) {
    constexpr int TN = 4;
    constexpr int TM_B = 16;
    __shared__ float s_wsum[TM_B * TN][8];

    const bool is_w2 = ((int)blockIdx.x >= blk1);
    const int j0 = is_w2 ? (((int)blockIdx.x - blk1) * TN) : ((int)blockIdx.x * TN);
    const int N = is_w2 ? N2 : N1;
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(is_w2 ? W2 : W1);
    const int64_t sw = is_w2 ? sw2 : sw1;
    __nv_bfloat16* out_p = is_w2 ? OUT2 : OUT1;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int ka = tid * 8;
    const int kb = ka + 2048;
    const bool pa = ka < K;
    const bool pb = kb < K;

    uint4 wa[TN], wb[TN];
#pragma unroll
    for (int jj = 0; jj < TN; ++jj) {
        const int j = j0 + jj;
        wa[jj] = (j < N && pa) ? *reinterpret_cast<const uint4*>(wp + (int64_t)j * sw + ka) : make_uint4(0u, 0u, 0u, 0u);
        wb[jj] = (j < N && pb) ? *reinterpret_cast<const uint4*>(wp + (int64_t)j * sw + kb) : make_uint4(0u, 0u, 0u, 0u);
    }

    for (int m0 = 0; m0 < M; m0 += TM_B) {
        const int mb = min(TM_B, M - m0);
        for (int dm = 0; dm < mb; ++dm) {
            const int m = m0 + dm;
            const uint16_t* xp = reinterpret_cast<const uint16_t*>(X + (int64_t)m * sx);
            float xf[16];
            if (pa) hy4_unpack8<false>(*reinterpret_cast<const uint4*>(xp + ka), xf);
            else {
#pragma unroll
                for (int q = 0; q < 8; ++q) xf[q] = 0.f;
            }
            if (pb) hy4_unpack8<false>(*reinterpret_cast<const uint4*>(xp + kb), xf + 8);
            else {
#pragma unroll
                for (int q = 8; q < 16; ++q) xf[q] = 0.f;
            }
#pragma unroll
            for (int jj = 0; jj < TN; ++jj) {
                float wf[16];
                hy4_unpack8<false>(wa[jj], wf);
                if (pb) hy4_unpack8<false>(wb[jj], wf + 8);
                else {
#pragma unroll
                    for (int q = 8; q < 16; ++q) wf[q] = 0.f;
                }
                const float ws = hy4_warp_sum_bfly(hy4_dot16_gemv_exact(xf, wf));
                if (lane == 0) s_wsum[dm * TN + jj][warp] = ws;
            }
        }
        __syncthreads();
        const int nslots = mb * TN;
        const int w_idx = tid & 7;
        for (int s = tid >> 3; s < nslots; s += 32) {
            float v = s_wsum[s][w_idx];
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
            if (w_idx == 0) {
                const int dm = s / TN;
                const int jj = s % TN;
                const int j = j0 + jj;
                if (j < N) {
                    out_p[(int64_t)(m0 + dm) * N + j] = __float2bfloat16_rn(v);
                }
            }
        }
        if (m0 + TM_B < M) __syncthreads();
    }
}

// ------------------------------------------------------------------- 2. hy4_router_topk_cuda
// Exact 0-bit diff with K_._router_topk(EB=512, KK=16, NORM=True/False) for E <= 512, k <= 32.
// Grid: (M,), Block: 128 threads (4 warps, 4 experts/thread in registers -> zero global reloads across KK passes!).
__global__ void __launch_bounds__(128) hy4_router_topk_512_kernel(
        const float* __restrict__ SC, const float* __restrict__ BIAS,
        int* __restrict__ IDS, float* __restrict__ WTS,
        int E, int KK, float scale, bool renorm) {
    __shared__ float s_val[4];
    __shared__ int s_idx[4];
    __shared__ float s_w[4];
    __shared__ float s_wts[32];

    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    float s_loc[4], c_loc[4];
    int e_loc[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int e = q * 128 + tid;
        e_loc[q] = e;
        if (e < E) {
            const float sv = SC[(int64_t)m * E + e];
            s_loc[q] = sv;
            c_loc[q] = __fadd_rn(sv, BIAS[e]);
        } else {
            s_loc[q] = 0.f;
            c_loc[q] = -INFINITY;
        }
    }

    float tot = 0.f;
    for (int it = 0; it < KK; ++it) {
        float bv = c_loc[0], bw = s_loc[0];
        int bi = e_loc[0];
#pragma unroll
        for (int q = 1; q < 4; ++q) {
            if (c_loc[q] > bv || (c_loc[q] == bv && e_loc[q] < bi)) {
                bv = c_loc[q]; bw = s_loc[q]; bi = e_loc[q];
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const float ow = __shfl_xor_sync(0xffffffffu, bw, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bw = ow; bi = oi; }
        }
        if (lane == 0) { s_val[warp] = bv; s_idx[warp] = bi; s_w[warp] = bw; }
        __syncthreads();
        if (tid == 0) {
            float gv = s_val[0], gw = s_w[0];
            int gi = s_idx[0];
#pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi)) {
                    gv = s_val[w]; gw = s_w[w]; gi = s_idx[w];
                }
            }
            s_idx[0] = gi;
            s_wts[it] = gw;
            IDS[(int64_t)m * KK + it] = gi;
            tot = __fadd_rn(tot, gw);
        }
        __syncthreads();
        const int best_e = s_idx[0];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (e_loc[q] == best_e) c_loc[q] = -INFINITY;
        }
    }
    if (tid == 0) s_val[0] = tot;
    __syncthreads();
    if (tid < KK) {
        float wv = s_wts[tid];
        if (renorm) {
            wv = hy4_triton_div(wv, __fadd_rn(s_val[0], 1e-20f));
        }
        WTS[(int64_t)m * KK + tid] = __fmul_rn(wv, scale);
    }
}

// ------------------------------------------------------------------- 3. hy4_grp_key_fused
// Single-launch sparse indexer group key: direct gather (1-slot or multi-slot) -> exact KB=128
// key_value + key_gate + APE -> 4-row softmax pool -> exact K_._norm(128) -> exact K_._rot(grope) -> bgk[m].
// Grid: (M,), Block: 128 threads (4 warps, 1 channel/thread).
template <bool MULTI>
__global__ void __launch_bounds__(128) hy4_grp_key_fused_kernel(
        const __nv_bfloat16* __restrict__ IK_BASE, const int64_t* __restrict__ IK_PTRS,
        const __nv_bfloat16* __restrict__ BIK, int64_t bik_stride,
        const int64_t* __restrict__ GQ, const int64_t* __restrict__ LT,
        const int64_t* __restrict__ ANC, int64_t anc_stride,
        const int64_t* __restrict__ LANE, int64_t layer_off, int64_t cap, int block,
        const float* __restrict__ WV, const float* __restrict__ WG,
        const float* __restrict__ APE, const __nv_bfloat16* __restrict__ WN,
        const __nv_bfloat16* __restrict__ COS, const __nv_bfloat16* __restrict__ SIN,
        __nv_bfloat16* __restrict__ BGK_OUT, int64_t bgk_stride,
        float eps, int rd) {
    // 16 output channels x 8 (4 val + 4 gat) x 4 warps = 512 floats = 2 KB SMEM
    constexpr int BJ = 16;
    __shared__ float s_wsum[BJ * 8][4];
    __shared__ float s_val_all[4][128];
    __shared__ float s_gat_all[4][128];
    __shared__ float s_norm_w[4];

    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    const int64_t lt = MULTI ? LT[m] : LT[0];
    const __nv_bfloat16* lbase = MULTI
        ? (reinterpret_cast<const __nv_bfloat16*>(IK_PTRS[LANE[m]]) + layer_off)
        : IK_BASE;

    // 1. Direct gather of 4 token keys [4, 128] into thread registers xr[0..3]
    float xr[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int64_t q = GQ[(int64_t)m * 4 + r];
        const __nv_bfloat16* src;
        if (q >= lt) {
            int64_t off = q - lt;
            if (off < 0) off = 0;
            if (off >= block) off = block - 1;
            const int64_t pr = ANC[(int64_t)m * anc_stride + off];
            src = BIK + pr * bik_stride;
        } else {
            int64_t qc = q;
            if (qc < 0) qc = 0;
            if (qc >= cap) qc = cap - 1;
            src = lbase + qc * 128;
        }
        xr[r] = __bfloat162float(src[tid]);
    }

    // 2. Exact KB=128 num_warps=8 K_._gemv tree for WV [128, 128] and WG [128, 128]
    // PTX tree: p = xr * w; s = fmaf(xr, w, shfl_xor(p, 16)); shfl_xor(8,4,2,1); cross-warp: (w0+w2)+(w1+w3).
    for (int j0 = 0; j0 < 128; j0 += BJ) {
#pragma unroll
        for (int dj = 0; dj < BJ; ++dj) {
            const int j = j0 + dj;
            const float wv = WV[(int64_t)j * 128 + tid];
            const float wg = WG[(int64_t)j * 128 + tid];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                float pv = __fmul_rn(xr[r], wv);
                float sv = fmaf(xr[r], wv, __shfl_xor_sync(0xffffffffu, pv, 16));
                sv = __fadd_rn(sv, __shfl_xor_sync(0xffffffffu, sv, 8));
                sv = __fadd_rn(sv, __shfl_xor_sync(0xffffffffu, sv, 4));
                sv = __fadd_rn(sv, __shfl_xor_sync(0xffffffffu, sv, 2));
                sv = __fadd_rn(sv, __shfl_xor_sync(0xffffffffu, sv, 1));
                if (lane == 0) s_wsum[dj * 8 + r][warp] = sv;

                float pg = __fmul_rn(xr[r], wg);
                float sg = fmaf(xr[r], wg, __shfl_xor_sync(0xffffffffu, pg, 16));
                sg = __fadd_rn(sg, __shfl_xor_sync(0xffffffffu, sg, 8));
                sg = __fadd_rn(sg, __shfl_xor_sync(0xffffffffu, sg, 4));
                sg = __fadd_rn(sg, __shfl_xor_sync(0xffffffffu, sg, 2));
                sg = __fadd_rn(sg, __shfl_xor_sync(0xffffffffu, sg, 1));
                if (lane == 0) s_wsum[dj * 8 + 4 + r][warp] = sg;
            }
        }
        __syncthreads();
        // 128 threads reduce all BJ * 8 = 128 slots in 1 step!
        const int dj = tid >> 3;
        const int kind_r = tid & 7;
        const int j = j0 + dj;
        const float tot = __fadd_rn(__fadd_rn(s_wsum[tid][0], s_wsum[tid][2]),
                                    __fadd_rn(s_wsum[tid][1], s_wsum[tid][3]));
        if (kind_r < 4) {
            s_val_all[kind_r][j] = tot;
        } else {
            const int r = kind_r - 4;
            s_gat_all[r][j] = __fadd_rn(tot, APE[r * 128 + j]);
        }
        __syncthreads();
    }

    // 3. Exact 4-row softmax pool (matching _gk_pool_norm enable_fp_fusion=False)
    const float v0 = s_val_all[0][tid], v1 = s_val_all[1][tid], v2 = s_val_all[2][tid], v3 = s_val_all[3][tid];
    const float g0 = s_gat_all[0][tid], g1 = s_gat_all[1][tid], g2 = s_gat_all[2][tid], g3 = s_gat_all[3][tid];
    const float mx = fmaxf(fmaxf(g0, g1), fmaxf(g2, g3));
    const float e0 = ::expf(g0 - mx), e1 = ::expf(g1 - mx), e2 = ::expf(g2 - mx), e3 = ::expf(g3 - mx);
    const float z = __fadd_rn(__fadd_rn(__fadd_rn(e0, e1), e2), e3);
    const float pooled = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(v0, e0), __fmul_rn(v1, e1)),
                                             __fmul_rn(v2, e2)), __fmul_rn(v3, e3));
    const float p = __fdiv_rn(pooled, z);

    // 4. Exact K_._norm(K=128, num_warps=8): sum(p*p) -> rsqrt -> bf16 -> * WN -> bf16
    const float pp = __fmul_rn(p, p);
    float ss = fmaf(p, p, __shfl_xor_sync(0xffffffffu, pp, 16));
    ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 8));
    ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 4));
    ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 2));
    ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 1));
    if (lane == 0) s_norm_w[warp] = ss;
    __syncthreads();
    const float ss_tot = __fadd_rn(__fadd_rn(s_norm_w[0], s_norm_w[2]), __fadd_rn(s_norm_w[1], s_norm_w[3]));
    const float inv_rms = hy4_triton_div(1.0f, hy4_triton_sqrt(__fadd_rn(hy4_triton_div(ss_tot, 128.0f), eps)));
    const float n_bf = __bfloat162float(__float2bfloat16_rn(__fmul_rn(p, inv_rms)));
    const float wn = __bfloat162float(WN[tid]);
    __nv_bfloat16 gk_bf = __float2bfloat16_rn(__fmul_rn(wn, n_bf));

    // 5. Exact K_._rot(grope) in-place on [128 - rd .. 127] via 1-shuffle pair exchange!
    const int d0 = 128 - rd;
    const float gk_f = __bfloat162float(gk_bf);
    const float partner = __shfl_xor_sync(0xffffffffu, gk_f, 1);
    if (tid >= d0) {
        const int pi = (tid - d0) >> 1;
        const int P_ = rd >> 1;
        const float cs = __bfloat162float(COS[(int64_t)m * P_ + pi]);
        const float sn = __bfloat162float(SIN[(int64_t)m * P_ + pi]);
        // K_._rot uses default enable_fp_fusion=True: even = fmaf(a, c, -(b*s)), odd = fmaf(a, s, b*c)
        float out_f;
        if ((tid & 1) == 0) {
            out_f = fmaf(gk_f, cs, -__fmul_rn(partner, sn));
        } else {
            out_f = fmaf(partner, sn, __fmul_rn(gk_f, cs));
        }
        gk_bf = __float2bfloat16_rn(out_f);
    }
    BGK_OUT[(int64_t)m * bgk_stride + tid] = gk_bf;
}

// ------------------------------------------------------------------- 4. hy4_idx_topk_select
// Exact 0-bit diff replacement for topk_stable(masked, group_topk-1) + bgid remap + ascending sort +
// pq + valid + optional pick_q/pick_ok copy in ONE single CUDA launch (bitonic N<=8192, 4-pass radix N>8192).
__device__ __forceinline__ uint32_t hy4_ord_f(float f) {
    const uint32_t u = __float_as_uint(f + 0.0f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ void __launch_bounds__(1024) hy4_idx_topk_select_bitonic_kernel(
        const float* __restrict__ LOGIT, int N, int NB, int gcap, int BG, int K_SEL, int K_PAD, int rr,
        const int64_t* __restrict__ BGID, const int64_t* __restrict__ QG, const int64_t* __restrict__ P_POS,
        int64_t* __restrict__ PQ_OUT, uint8_t* __restrict__ VAL_OUT,
        int64_t* __restrict__ PICK_Q, uint8_t* __restrict__ PICK_OK) {
    extern __shared__ unsigned long long keys[];
    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int NS = (K_SEL + 1) * rr;
    const int64_t qg = QG[m];
    const int64_t ppos = P_POS[m];
    int64_t* pq = PQ_OUT + (int64_t)m * NS;
    uint8_t* val = VAL_OUT + (int64_t)m * NS;
    int64_t* pick_q = PICK_Q ? (PICK_Q + (int64_t)m * NS) : nullptr;
    uint8_t* pick_ok = PICK_OK ? (PICK_OK + (int64_t)m * NS) : nullptr;

    // Fast path: row has < group_topk groups -> reads 0..NS-1 directly (no selection needed!)
    if (qg < (int64_t)(K_SEL + 1)) {
        for (int i = tid; i < NS; i += 1024) {
            const uint8_t ok = ((int64_t)i <= ppos) ? 1u : 0u;
            pq[i] = (int64_t)i;
            val[i] = ok;
            if (pick_q) { pick_q[i] = (int64_t)i; pick_ok[i] = ok; }
        }
        return;
    }

    const float* row = LOGIT + (int64_t)m * N;
    for (int i = tid; i < NB; i += 1024) {
        if (i < N) {
            keys[i] = ((unsigned long long)(~hy4_ord_f(row[i])) << 32) | (unsigned)i;
        } else {
            keys[i] = 0xffffffffffffffffull;
        }
    }
    __syncthreads();
    for (int k = 2; k <= NB; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < NB; i += 1024) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const unsigned long long a = keys[i], b = keys[ixj];
                    if (((i & k) == 0) == (a > b)) { keys[i] = b; keys[ixj] = a; }
                }
            }
            __syncthreads();
        }
    }
    // Remap top K_SEL indices (idx < gcap ? idx : bgid[m, idx - gcap]) and pad up to K_PAD with 0xffffffffu
    unsigned* blk = reinterpret_cast<unsigned*>(keys + K_PAD);
    for (int i = tid; i < K_PAD; i += 1024) {
        if (i < K_SEL) {
            const unsigned raw = (unsigned)(keys[i] & 0xffffffffu);
            if ((int)raw < gcap) {
                blk[i] = raw;
            } else {
                int b_off = (int)raw - gcap;
                if (b_off < 0) b_off = 0;
                if (b_off >= BG) b_off = BG - 1;
                blk[i] = (unsigned)BGID[(int64_t)m * BG + b_off];
            }
        } else {
            blk[i] = 0xffffffffu;
        }
    }
    __syncthreads();
    for (int k = 2; k <= K_PAD; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < K_PAD; i += 1024) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const unsigned a = blk[i], b = blk[ixj];
                    if (((i & k) == 0) == (a > b)) { blk[i] = b; blk[ixj] = a; }
                }
            }
            __syncthreads();
        }
    }
    const int n_main = K_SEL * rr;
    for (int i = tid; i < NS; i += 1024) {
        const int64_t pos = (i < n_main)
            ? ((int64_t)blk[i / rr] * rr + (i % rr))
            : (qg * rr + (i - n_main));
        const uint8_t ok = (pos <= ppos) ? 1u : 0u;
        pq[i] = pos;
        val[i] = ok;
        if (pick_q) { pick_q[i] = pos; pick_ok[i] = ok; }
    }
}

__global__ void __launch_bounds__(1024) hy4_idx_topk_select_big_kernel(
        const float* __restrict__ LOGIT, int N, int gcap, int BG, int K_SEL, int K_PAD, int rr,
        const int64_t* __restrict__ BGID, const int64_t* __restrict__ QG, const int64_t* __restrict__ P_POS,
        int64_t* __restrict__ PQ_OUT, uint8_t* __restrict__ VAL_OUT,
        int64_t* __restrict__ PICK_Q, uint8_t* __restrict__ PICK_OK) {
    extern __shared__ unsigned blk[];
    __shared__ unsigned hist[256];
    __shared__ unsigned s_prefix, s_mask, s_need, s_cnt;
    __shared__ unsigned wsum[32];

    const int m = (int)blockIdx.x, tid = (int)threadIdx.x;
    const int NS = (K_SEL + 1) * rr;
    const int64_t qg = QG[m];
    const int64_t ppos = P_POS[m];
    int64_t* pq = PQ_OUT + (int64_t)m * NS;
    uint8_t* val = VAL_OUT + (int64_t)m * NS;
    int64_t* pick_q = PICK_Q ? (PICK_Q + (int64_t)m * NS) : nullptr;
    uint8_t* pick_ok = PICK_OK ? (PICK_OK + (int64_t)m * NS) : nullptr;

    if (qg < (int64_t)(K_SEL + 1)) {
        for (int i = tid; i < NS; i += 1024) {
            const uint8_t ok = ((int64_t)i <= ppos) ? 1u : 0u;
            pq[i] = (int64_t)i;
            val[i] = ok;
            if (pick_q) { pick_q[i] = (int64_t)i; pick_ok[i] = ok; }
        }
        return;
    }

    const float* row = LOGIT + (int64_t)m * N;
    if (tid == 0) { s_prefix = 0; s_mask = 0; s_need = (unsigned)K_SEL; s_cnt = 0; }
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        const unsigned prefix = s_prefix, mask = s_mask, need = s_need;
        for (int i = tid; i < N; i += 1024) {
            const unsigned k = ~hy4_ord_f(row[i]);
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid < 32) {
            unsigned h[8], s = 0;
            for (int j = 0; j < 8; ++j) { h[j] = hist[tid * 8 + j]; s += h[j]; }
            unsigned inc = s;
            for (int o = 1; o < 32; o <<= 1) { const unsigned v = __shfl_up_sync(0xffffffffu, inc, o); if (tid >= o) inc += v; }
            const unsigned before = inc - s;
            if (before < need && need <= inc) {
                unsigned c = before; int b = 0;
                for (int j = 0; j < 8; ++j) { if (c + h[j] >= need) { b = j; break; } c += h[j]; }
                s_need = need - c;
                s_prefix = prefix | ((unsigned)(tid * 8 + b) << shift);
                s_mask = mask | (255u << shift);
            }
        }
        __syncthreads();
    }
    const unsigned T = s_prefix, need = s_need;
    const int per = (N + 1023) / 1024, i0 = tid * per, i1 = min(i0 + per, N);
    auto remap_gid = [&](int raw) -> unsigned {
        if (raw < gcap) return (unsigned)raw;
        int b_off = raw - gcap;
        if (b_off < 0) b_off = 0;
        if (b_off >= BG) b_off = BG - 1;
        return (unsigned)BGID[(int64_t)m * BG + b_off];
    };
    unsigned eq = 0;
    for (int i = i0; i < i1; ++i) {
        const unsigned k = ~hy4_ord_f(row[i]);
        if (k < T) blk[atomicAdd(&s_cnt, 1u)] = remap_gid(i);
        else if (k == T) ++eq;
    }
    const int lane = tid & 31, warp = tid >> 5;
    unsigned inc = eq;
    for (int o = 1; o < 32; o <<= 1) { const unsigned v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
    if (lane == 31) wsum[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        unsigned w = lane < 32 ? wsum[lane] : 0u, wi = w;
        for (int o = 1; o < 32; o <<= 1) { const unsigned v = __shfl_up_sync(0xffffffffu, wi, o); if (lane >= o) wi += v; }
        wsum[lane] = wi - w;
    }
    __syncthreads();
    unsigned rank = wsum[warp] + inc - eq;
    for (int i = i0; i < i1 && rank < need; ++i)
        if (~hy4_ord_f(row[i]) == T) { blk[atomicAdd(&s_cnt, 1u)] = remap_gid(i); ++rank; }
    for (int i = K_SEL + tid; i < K_PAD; i += 1024) blk[i] = 0xffffffffu;
    __syncthreads();
    for (int k = 2; k <= K_PAD; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < K_PAD; i += 1024) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const unsigned a = blk[i], b = blk[ixj];
                    if (((i & k) == 0) == (a > b)) { blk[i] = b; blk[ixj] = a; }
                }
            }
            __syncthreads();
        }
    }
    const int n_main = K_SEL * rr;
    for (int i = tid; i < NS; i += 1024) {
        const int64_t pos = (i < n_main)
            ? ((int64_t)blk[i / rr] * rr + (i % rr))
            : (qg * rr + (i - n_main));
        const uint8_t ok = (pos <= ppos) ? 1u : 0u;
        pq[i] = pos;
        val[i] = ok;
        if (pick_q) { pick_q[i] = pos; pick_ok[i] = ok; }
    }
}

// ------------------------------------------------------------------- 5. hy4_ckv_norm_rot_store & hy4_add_rms_norm
// Exact K_._norm(K=512, num_warps=8) on ckv[:, :512] + exact K_._rot on ckv[:, 512:576] -> blat_out[m, :576]!
// Eliminates 42 `.contiguous()` copies on ckv + 84 launches across 42 layers!
// Wait: K_._norm(KB=512, num_warps=8) has 256 threads x 2 elements/thread: k0=tid*2, k1=tid*2+1?
// We use exact per-element sum matching K_._norm(KB=512, num_warps=8): 2 elements per thread = tid*2 + 0..1!
__global__ void __launch_bounds__(256) hy4_ckv_norm_rot_store_kernel(
        const __nv_bfloat16* __restrict__ CKV, int64_t s_ckv,
        const __nv_bfloat16* __restrict__ WN,
        const __nv_bfloat16* __restrict__ COS, const __nv_bfloat16* __restrict__ SIN,
        __nv_bfloat16* __restrict__ OUT, int64_t s_out,
        int R, int rd, float eps) {
    __shared__ float s_w[8];
    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const __nv_bfloat16* src = CKV + (int64_t)m * s_ckv;
    __nv_bfloat16* dst = OUT + (int64_t)m * s_out;

    // R = 512: 256 threads x 2 elements each (k0 = 2*tid, k1 = 2*tid+1)
    const int k0 = tid * 2;
    const float x0 = __bfloat162float(src[k0]);
    const float x1 = __bfloat162float(src[k0 + 1]);
    float ss = fmaf(x0, x0, __fmul_rn(x1, x1));
    ss = hy4_warp_sum_bfly(ss);
    if (lane == 0) s_w[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? s_w[lane] : 0.f;
        w = __fadd_rn(w, __shfl_xor_sync(0xffffffffu, w, 4));
        w = __fadd_rn(w, __shfl_xor_sync(0xffffffffu, w, 2));
        w = __fadd_rn(w, __shfl_xor_sync(0xffffffffu, w, 1));
        if (lane == 0) s_w[0] = w;
    }
    __syncthreads();
    const float inv_rms = hy4_triton_div(1.0f, hy4_triton_sqrt(__fadd_rn(hy4_triton_div(s_w[0], (float)R), eps)));
    const float n0 = __bfloat162float(__float2bfloat16_rn(__fmul_rn(x0, inv_rms)));
    const float n1 = __bfloat162float(__float2bfloat16_rn(__fmul_rn(x1, inv_rms)));
    dst[k0]     = __float2bfloat16_rn(__fmul_rn(__bfloat162float(WN[k0]), n0));
    dst[k0 + 1] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(WN[k0 + 1]), n1));

    // Rotate rope tail [R .. R + rd) (rd = 64 -> 32 pairs -> first 32 threads!)
    const int P_ = rd >> 1;
    if (tid < P_) {
        const float a = __bfloat162float(src[R + 2 * tid]);
        const float b = __bfloat162float(src[R + 2 * tid + 1]);
        const float cs = __bfloat162float(COS[(int64_t)m * P_ + tid]);
        const float sn = __bfloat162float(SIN[(int64_t)m * P_ + tid]);
        dst[R + 2 * tid]     = __float2bfloat16_rn(fmaf(a, cs, -__fmul_rn(b, sn)));
        dst[R + 2 * tid + 1] = __float2bfloat16_rn(fmaf(a, sn, __fmul_rn(b, cs)));
    }
}

// Fused bf16 (A + B) + exact K_._norm(KB=4096, num_warps=8) for K=3072 (41 MoE layers routed + shared + combine_output_norm)
__global__ void __launch_bounds__(256) hy4_add_rms_norm_kb4096_kernel(
        const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B,
        const __nv_bfloat16* __restrict__ WN, __nv_bfloat16* __restrict__ OUT,
        int K, float eps) {
    __shared__ float s_w[8];
    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int ka = tid * 8;
    const int kb = ka + 2048;
    const bool pa = ka < K, pb = kb < K;
    const uint16_t* ap = reinterpret_cast<const uint16_t*>(A + (int64_t)m * K);
    const uint16_t* bp = reinterpret_cast<const uint16_t*>(B + (int64_t)m * K);

    float x[16];
    if (pa) {
        float af[8], bf[8];
        hy4_unpack8<false>(*reinterpret_cast<const uint4*>(ap + ka), af);
        hy4_unpack8<false>(*reinterpret_cast<const uint4*>(bp + ka), bf);
#pragma unroll
        for (int q = 0; q < 8; ++q) x[q] = __bfloat162float(__float2bfloat16_rn(__fadd_rn(af[q], bf[q])));
    } else {
#pragma unroll
        for (int q = 0; q < 8; ++q) x[q] = 0.f;
    }
    if (pb) {
        float af[8], bf[8];
        hy4_unpack8<false>(*reinterpret_cast<const uint4*>(ap + kb), af);
        hy4_unpack8<false>(*reinterpret_cast<const uint4*>(bp + kb), bf);
#pragma unroll
        for (int q = 0; q < 8; ++q) x[8 + q] = __bfloat162float(__float2bfloat16_rn(__fadd_rn(af[q], bf[q])));
    } else {
#pragma unroll
        for (int q = 8; q < 16; ++q) x[q] = 0.f;
    }

    float ss = hy4_warp_sum_bfly(hy4_dot16_gemv_exact(x, x));
    if (lane == 0) s_w[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? s_w[lane] : 0.f;
        w = __fadd_rn(w, __shfl_xor_sync(0xffffffffu, w, 4));
        w = __fadd_rn(w, __shfl_xor_sync(0xffffffffu, w, 2));
        w = __fadd_rn(w, __shfl_xor_sync(0xffffffffu, w, 1));
        if (lane == 0) s_w[0] = w;
    }
    __syncthreads();
    const float inv_rms = hy4_triton_div(1.0f, hy4_triton_sqrt(__fadd_rn(hy4_triton_div(s_w[0], (float)K), eps)));
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(WN);
    uint16_t* op = reinterpret_cast<uint16_t*>(OUT + (int64_t)m * K);
    if (pa) {
        float wf[8];
        hy4_unpack8<false>(*reinterpret_cast<const uint4*>(wp + ka), wf);
        uint32_t words[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float n0 = __bfloat162float(__float2bfloat16_rn(__fmul_rn(x[2 * i], inv_rms)));
            const float n1 = __bfloat162float(__float2bfloat16_rn(__fmul_rn(x[2 * i + 1], inv_rms)));
            __nv_bfloat162 p01 = __floats2bfloat162_rn(__fmul_rn(wf[2 * i], n0), __fmul_rn(wf[2 * i + 1], n1));
            words[i] = *reinterpret_cast<uint32_t*>(&p01);
        }
        *reinterpret_cast<uint4*>(op + ka) = make_uint4(words[0], words[1], words[2], words[3]);
    }
    if (pb) {
        float wf[8];
        hy4_unpack8<false>(*reinterpret_cast<const uint4*>(wp + kb), wf);
        uint32_t words[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float n0 = __bfloat162float(__float2bfloat16_rn(__fmul_rn(x[8 + 2 * i], inv_rms)));
            const float n1 = __bfloat162float(__float2bfloat16_rn(__fmul_rn(x[8 + 2 * i + 1], inv_rms)));
            __nv_bfloat162 p01 = __floats2bfloat162_rn(__fmul_rn(wf[2 * i], n0), __fmul_rn(wf[2 * i + 1], n1));
            words[i] = *reinterpret_cast<uint32_t*>(&p01);
        }
        *reinterpret_cast<uint4*>(op + kb) = make_uint4(words[0], words[1], words[2], words[3]);
    }
}

} // namespace

// ------------------------------------------------------------------- Host entry points

void hy4_gemv_exact(torch::Tensor x, torch::Tensor w, torch::Tensor out, bool sigmoid) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)x.size(0), K = (int)x.size(1), N = (int)w.size(0);
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.stride(1) == 1 && (x.stride(0) % 8 == 0 || M == 1), "x");
    TORCH_CHECK(w.dim() == 2 && w.size(1) == K && w.stride(1) == 1 && (w.stride(0) % 8 == 0), "w");
    TORCH_CHECK(K > 2048 && K <= 4096 && (K % 8 == 0), "K in (2048, 4096], K % 8 == 0");
    TORCH_CHECK(out.size(0) == M && out.size(1) == N && out.is_contiguous(), "out");
    if (M == 0 || N == 0) return;
    const bool w_fp16 = (w.dtype() == torch::kHalf);
    TORCH_CHECK(w_fp16 || w.dtype() == torch::kBFloat16, "w fp16 or bf16");
    const bool out_bf16 = (out.dtype() == torch::kBFloat16);
    TORCH_CHECK(out_bf16 || out.dtype() == torch::kFloat, "out bf16 or fp32");
    const dim3 grid((N + 1) / 2);
    const dim3 blk(256);
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    const void* wp = w.data_ptr();
    void* op = out.data_ptr();
    const int64_t sx = x.stride(0), sw = w.stride(0);
    if (w_fp16) {
        if (sigmoid && !out_bf16) hy4_launch_plain(hy4_gemv_exact_kb4096_kernel<true, true, false>, grid, blk, 0, st, xp, sx, wp, sw, op, M, N, K);
        else if (!sigmoid && !out_bf16) hy4_launch_plain(hy4_gemv_exact_kb4096_kernel<true, false, false>, grid, blk, 0, st, xp, sx, wp, sw, op, M, N, K);
        else if (sigmoid && out_bf16) hy4_launch_plain(hy4_gemv_exact_kb4096_kernel<true, true, true>, grid, blk, 0, st, xp, sx, wp, sw, op, M, N, K);
        else hy4_launch_plain(hy4_gemv_exact_kb4096_kernel<true, false, true>, grid, blk, 0, st, xp, sx, wp, sw, op, M, N, K);
    } else {
        if (sigmoid && !out_bf16) hy4_launch_plain(hy4_gemv_exact_kb4096_kernel<false, true, false>, grid, blk, 0, st, xp, sx, wp, sw, op, M, N, K);
        else if (!sigmoid && !out_bf16) hy4_launch_plain(hy4_gemv_exact_kb4096_kernel<false, false, false>, grid, blk, 0, st, xp, sx, wp, sw, op, M, N, K);
        else if (sigmoid && out_bf16) hy4_launch_plain(hy4_gemv_exact_kb4096_kernel<false, true, true>, grid, blk, 0, st, xp, sx, wp, sw, op, M, N, K);
        else hy4_launch_plain(hy4_gemv_exact_kb4096_kernel<false, false, true>, grid, blk, 0, st, xp, sx, wp, sw, op, M, N, K);
    }
}

void hy4_idx_tk_hw_gemv(torch::Tensor x, torch::Tensor w1, torch::Tensor out1,
                        c10::optional<torch::Tensor> w2, c10::optional<torch::Tensor> out2) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)x.size(0), K = (int)x.size(1), N1 = (int)w1.size(0);
    const bool has2 = w2.has_value() && out2.has_value() && w2->numel() > 0;
    const int N2 = has2 ? (int)w2->size(0) : 0;
    const int blk1 = (N1 + 3) / 4;
    const int blk2 = has2 ? ((N2 + 3) / 4) : 0;
    if (M == 0 || (blk1 + blk2) == 0) return;
    hy4_launch_plain(hy4_idx_tk_hw_gemv_kernel, dim3(blk1 + blk2), dim3(256), 0, st,
        (const __nv_bfloat16*)x.data_ptr(), x.stride(0),
        (const __nv_bfloat16*)w1.data_ptr(), w1.stride(0), (__nv_bfloat16*)out1.data_ptr(), N1,
        has2 ? (const __nv_bfloat16*)w2->data_ptr() : (const __nv_bfloat16*)nullptr,
        has2 ? w2->stride(0) : 0,
        has2 ? (__nv_bfloat16*)out2->data_ptr() : (__nv_bfloat16*)nullptr, N2,
        M, K, blk1);
}

void hy4_router_topk(torch::Tensor sc, torch::Tensor bias, torch::Tensor ids, torch::Tensor wts,
                     int64_t k, double scale, bool renorm) {
    const at::cuda::OptionalCUDAGuard guard(sc.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)sc.size(0), E = (int)sc.size(1);
    TORCH_CHECK(sc.dtype() == torch::kFloat && sc.is_contiguous() && bias.dtype() == torch::kFloat && bias.is_contiguous(), "sc/bias");
    TORCH_CHECK(E <= 512 && k > 0 && k <= 32, "E<=512, k<=32");
    if (M == 0) return;
    hy4_launch_plain(hy4_router_topk_512_kernel, dim3(M), dim3(128), 0, st,
        (const float*)sc.data_ptr(), (const float*)bias.data_ptr(),
        (int*)ids.data_ptr(), (float*)wts.data_ptr(),
        E, (int)k, (float)scale, renorm);
}

void hy4_grp_key_fused(torch::Tensor ik_or_ptrs, torch::Tensor bik, torch::Tensor gq, torch::Tensor lt,
                       torch::Tensor anc, torch::Tensor lane, int64_t layer_off, int64_t cap, int64_t block,
                       torch::Tensor wv, torch::Tensor wg, torch::Tensor ape, torch::Tensor wn,
                       torch::Tensor cos, torch::Tensor sin, torch::Tensor bgk_out,
                       double eps, int64_t rd, bool multi) {
    const at::cuda::OptionalCUDAGuard guard(bik.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)gq.size(0);
    TORCH_CHECK(gq.dtype() == torch::kLong && gq.is_contiguous() && gq.size(1) == 4, "gq [M,4]");
    TORCH_CHECK(wv.dtype() == torch::kFloat && wv.is_contiguous() && wg.dtype() == torch::kFloat && wg.is_contiguous(), "wv/wg fp32");
    TORCH_CHECK(ape.dtype() == torch::kFloat && ape.is_contiguous() && wn.dtype() == torch::kBFloat16 && wn.is_contiguous(), "ape/wn");
    TORCH_CHECK(cos.dtype() == torch::kBFloat16 && cos.is_contiguous() && sin.dtype() == torch::kBFloat16 && sin.is_contiguous(), "cos/sin");
    if (M == 0) return;
    if (multi) {
        hy4_launch_plain(hy4_grp_key_fused_kernel<true>, dim3(M), dim3(128), 0, st,
            (const __nv_bfloat16*)nullptr, (const int64_t*)ik_or_ptrs.data_ptr(),
            (const __nv_bfloat16*)bik.data_ptr(), bik.stride(0),
            (const int64_t*)gq.data_ptr(), (const int64_t*)lt.data_ptr(),
            (const int64_t*)anc.data_ptr(), anc.stride(0),
            (const int64_t*)lane.data_ptr(), layer_off, cap, (int)block,
            (const float*)wv.data_ptr(), (const float*)wg.data_ptr(),
            (const float*)ape.data_ptr(), (const __nv_bfloat16*)wn.data_ptr(),
            (const __nv_bfloat16*)cos.data_ptr(), (const __nv_bfloat16*)sin.data_ptr(),
            (__nv_bfloat16*)bgk_out.data_ptr(), bgk_out.stride(0), (float)eps, (int)rd);
    } else {
        hy4_launch_plain(hy4_grp_key_fused_kernel<false>, dim3(M), dim3(128), 0, st,
            (const __nv_bfloat16*)ik_or_ptrs.data_ptr(), (const int64_t*)nullptr,
            (const __nv_bfloat16*)bik.data_ptr(), bik.stride(0),
            (const int64_t*)gq.data_ptr(), (const int64_t*)lt.data_ptr(),
            (const int64_t*)anc.data_ptr(), anc.stride(0),
            (const int64_t*)nullptr, 0, cap, (int)block,
            (const float*)wv.data_ptr(), (const float*)wg.data_ptr(),
            (const float*)ape.data_ptr(), (const __nv_bfloat16*)wn.data_ptr(),
            (const __nv_bfloat16*)cos.data_ptr(), (const __nv_bfloat16*)sin.data_ptr(),
            (__nv_bfloat16*)bgk_out.data_ptr(), bgk_out.stride(0), (float)eps, (int)rd);
    }
}

void hy4_idx_topk_select(torch::Tensor logit, int64_t gcap, int64_t bg, int64_t group_topk, int64_t rr,
                         torch::Tensor bgid, torch::Tensor qg, torch::Tensor p_pos,
                         torch::Tensor pq_out, torch::Tensor val_out,
                         c10::optional<torch::Tensor> pick_q, c10::optional<torch::Tensor> pick_ok) {
    const at::cuda::OptionalCUDAGuard guard(logit.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)logit.size(0), N = (int)logit.size(1);
    const int K_SEL = (int)group_topk - 1;
    int K_PAD = 1;
    while (K_PAD < K_SEL) K_PAD <<= 1;
    TORCH_CHECK(logit.dtype() == torch::kFloat && logit.is_contiguous(), "logit fp32");
    TORCH_CHECK(bgid.dtype() == torch::kLong && bgid.is_contiguous() && qg.dtype() == torch::kLong && p_pos.dtype() == torch::kLong, "bgid/qg/p");
    TORCH_CHECK(pq_out.dtype() == torch::kLong && pq_out.is_contiguous() && val_out.dtype() == torch::kBool && val_out.is_contiguous(), "pq/val");
    if (M == 0) return;
    int64_t* pq_p = pick_q.has_value() ? (int64_t*)pick_q->data_ptr() : nullptr;
    uint8_t* pok_p = pick_ok.has_value() ? (uint8_t*)pick_ok->data_ptr() : nullptr;
    int NB = 1;
    while (NB < N) NB <<= 1;
    if (NB <= 8192) {
        const size_t smem = std::max((size_t)NB * sizeof(unsigned long long),
                                     (size_t)K_PAD * (sizeof(unsigned long long) + sizeof(unsigned)));
        static bool attr_bit = false;
        if (!attr_bit) {
            cudaFuncSetAttribute(hy4_idx_topk_select_bitonic_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
            attr_bit = true;
        }
        hy4_launch_plain(hy4_idx_topk_select_bitonic_kernel, dim3(M), dim3(1024), smem, st,
            (const float*)logit.data_ptr(), N, NB, (int)gcap, (int)bg, K_SEL, K_PAD, (int)rr,
            (const int64_t*)bgid.data_ptr(), (const int64_t*)qg.data_ptr(), (const int64_t*)p_pos.data_ptr(),
            (int64_t*)pq_out.data_ptr(), (uint8_t*)val_out.data_ptr(), pq_p, pok_p);
    } else {
        const size_t smem = (size_t)K_PAD * sizeof(unsigned);
        hy4_launch_plain(hy4_idx_topk_select_big_kernel, dim3(M), dim3(1024), smem, st,
            (const float*)logit.data_ptr(), N, (int)gcap, (int)bg, K_SEL, K_PAD, (int)rr,
            (const int64_t*)bgid.data_ptr(), (const int64_t*)qg.data_ptr(), (const int64_t*)p_pos.data_ptr(),
            (int64_t*)pq_out.data_ptr(), (uint8_t*)val_out.data_ptr(), pq_p, pok_p);
    }
}

void hy4_ckv_norm_rot_store(torch::Tensor ckv, torch::Tensor wn, torch::Tensor cos, torch::Tensor sin,
                            torch::Tensor out, int64_t R, int64_t rd, double eps) {
    const at::cuda::OptionalCUDAGuard guard(ckv.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)ckv.size(0);
    TORCH_CHECK(ckv.dtype() == torch::kBFloat16 && ckv.stride(1) == 1 && R == 512 && rd <= 256, "ckv");
    TORCH_CHECK(out.dtype() == torch::kBFloat16 && out.stride(1) == 1 && out.size(0) == M, "out");
    if (M == 0) return;
    hy4_launch_plain(hy4_ckv_norm_rot_store_kernel, dim3(M), dim3(256), 0, st,
        (const __nv_bfloat16*)ckv.data_ptr(), ckv.stride(0),
        (const __nv_bfloat16*)wn.data_ptr(),
        (const __nv_bfloat16*)cos.data_ptr(), (const __nv_bfloat16*)sin.data_ptr(),
        (__nv_bfloat16*)out.data_ptr(), out.stride(0), (int)R, (int)rd, (float)eps);
}

void hy4_add_rms_norm(torch::Tensor a, torch::Tensor b, torch::Tensor wn, torch::Tensor out, double eps) {
    const at::cuda::OptionalCUDAGuard guard(a.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)a.size(0), K = (int)a.size(1);
    TORCH_CHECK(a.dtype() == torch::kBFloat16 && b.dtype() == torch::kBFloat16 && wn.dtype() == torch::kBFloat16, "bf16");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && wn.is_contiguous() && out.is_contiguous(), "contiguous");
    TORCH_CHECK(K > 2048 && K <= 4096 && (K % 8 == 0), "K");
    if (M == 0) return;
    hy4_launch_plain(hy4_add_rms_norm_kb4096_kernel, dim3(M), dim3(256), 0, st,
        (const __nv_bfloat16*)a.data_ptr(), (const __nv_bfloat16*)b.data_ptr(),
        (const __nv_bfloat16*)wn.data_ptr(), (__nv_bfloat16*)out.data_ptr(), K, (float)eps);
}
