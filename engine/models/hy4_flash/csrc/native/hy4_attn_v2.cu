// Wave 3 Batch 3: SM121a Attention + VDense + Heads-QA Kernels (100% 0-bit diff)
//   1. hy4_zmat_pv_xh        : D=128 ldmatrix.x2.trans XOR-swizzled PV + fused suh WHT128 -> head-major mix_xh [H, M, 512] fp16
//   2. hy4_zmat_win_fused    : 1-launch window score + exact softmax_sink(512) + PV(ldmatrix.x2.trans) + WHT128 -> mix_xh
//   3. hy4_vdense_xh         : WN=2 x WK=8 (16 warps, 32 KB SMEM, compact zero-dead-CTA grid, MT=1/2/3 + M=1 + kb35)
//   4. hy4_heads_qa_bf16     : Exact MT=1/2/3 (zero BI=64 pad at M=48) BK=64 ldmatrix.x2.trans [M, H, K] @ [H, K, J] -> bf16

namespace {

__device__ __forceinline__ void zm_ldmatrix_x2_trans(uint32_t& b0, uint32_t& b1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(b0), "=r"(b1)
        : "r"(addr));
}

// ------------------------------------------------------------------- 1. hy4_zmat_pv_xh
// D=128 per CTA (4x fewer P reads & 4x fewer index gathers), XOR-swizzled ldmatrix.x2.trans,
// optional fused suh + WHT128 -> head-major mix_xh [H, M, 512] fp16 (or plain row-major mix [M, H, 512] bf16).
// Grid: (4, H / HB, M), Block: (HB == 32 ? 256 : 128) threads.
template <int MODE, int H_DIM, int HB, bool FUSE_WHT, bool SEP_PART>
__global__ void __launch_bounds__((HB == 32) ? 256 : 128) hy4_zmat_pv_xh_kernel(
        const __nv_bfloat16* __restrict__ P, ZMatSrc src,
        const __half* __restrict__ SUH, void* __restrict__ OUT, int M_tot) {
    constexpr int WARPS = (HB == 32) ? 8 : 4;
    constexpr int NTHREADS = 32 * WARPS;
    extern __shared__ uint32_t smem[];
    // kbuf0/kbuf1: 64 rows x 16 uint4 (= 128 bf16 = 256 B/row) = 16,384 B each -> 32,768 B total
    uint4* kbuf0 = reinterpret_cast<uint4*>(smem);
    uint4* kbuf1 = kbuf0 + 64 * 16;
    const __nv_bfloat16** vptrs0 = reinterpret_cast<const __nv_bfloat16**>(kbuf1 + 64 * 16);
    const __nv_bfloat16** vptrs1 = vptrs0 + 64;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int d0 = (int)blockIdx.x * 128;
    const int hb = (int)blockIdx.y * HB;
    const int m = (int)blockIdx.z;

    auto issue_v = [&](const __nv_bfloat16* const* ptrs, uint4* dst_u4) {
        constexpr int ITERS = (64 * 16) / NTHREADS;  // 4 for 256t, 8 for 128t
#pragma unroll
        for (int i = 0; i < ITERS; ++i) {
            const int idx = tid + i * NTHREADS;
            const int jj = idx >> 4;        // 0..63
            const int qq = idx & 15;        // 0..15 (each uint4 = 8 bf16)
            const int sc = qq ^ (jj & 7);   // XOR swizzle: zero bank conflicts on cp.async & ldmatrix.x2.trans
            cp_async16(dst_u4 + jj * 16 + sc, reinterpret_cast<const uint4*>(ptrs[jj]) + qq);
        }
        cp_commit();
    };

    const int w_h = warp >> 2;              // 0..1 for HB=32, 0 for HB=16
    const int w_d = warp & 3;               // 0..3 (32 dims = 4 x 8)
    const int h_base = hb + w_h * 16;

    float acc[4][4];
#pragma unroll
    for (int dn = 0; dn < 4; ++dn)
        acc[dn][0] = acc[dn][1] = acc[dn][2] = acc[dn][3] = 0.f;

    const int nbk = src.n / 64;
    if (tid < 64) {
        vptrs0[tid] = zm_row_ptr<MODE>(src, m, tid) + d0;
        if (nbk > 1) vptrs1[tid] = zm_row_ptr<MODE>(src, m, 64 + tid) + d0;
    }
    __syncthreads();
    issue_v(vptrs0, kbuf0);

    const __nv_bfloat16* p_lo0 = P + ((int64_t)m * H_DIM + (h_base + g)) * src.n;
    const __nv_bfloat16* p_hi0 = P + ((int64_t)m * H_DIM + (h_base + g + 8)) * src.n;
    const int ld_row = lane & 15;

    for (int bk = 0; bk < nbk; ++bk) {
        uint4* cur = (bk & 1) ? kbuf1 : kbuf0;
        uint4* nxt = (bk & 1) ? kbuf0 : kbuf1;
        const __nv_bfloat16** nxt_ptrs = (bk & 1) ? vptrs0 : vptrs1;
        if (bk + 1 < nbk) {
            issue_v(nxt_ptrs, nxt);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        if (bk + 2 < nbk && tid < 64) {
            const __nv_bfloat16** cur_ptrs = (bk & 1) ? vptrs1 : vptrs0;
            cur_ptrs[tid] = zm_row_ptr<MODE>(src, m, (bk + 2) * 64 + tid) + d0;
        }
        __syncthreads();

        float part[4][4];
        if constexpr (SEP_PART) {
#pragma unroll
            for (int dn = 0; dn < 4; ++dn)
                part[dn][0] = part[dn][1] = part[dn][2] = part[dn][3] = 0.f;
        }

        const int k0 = bk * 64;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int jin = kt * 16;
            const uint32_t* alo = reinterpret_cast<const uint32_t*>(p_lo0 + k0 + jin);
            const uint32_t* ahi = reinterpret_cast<const uint32_t*>(p_hi0 + k0 + jin);
            const uint32_t a0 = alo[t];
            const uint32_t a1 = ahi[t];
            const uint32_t a2 = alo[t + 4];
            const uint32_t a3 = ahi[t + 4];
            const int rk = jin + ld_row;
            const int swz = rk & 7;
#pragma unroll
            for (int dn = 0; dn < 4; ++dn) {
                const int du4 = (w_d * 4 + dn) ^ swz;
                uint32_t b0, b1;
                zm_ldmatrix_x2_trans(b0, b1, cur + rk * 16 + du4);
                if constexpr (SEP_PART) {
                    zm_mma_bf16(part[dn], a0, a1, a2, a3, b0, b1);
                } else {
                    zm_mma_bf16(acc[dn], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        if constexpr (SEP_PART) {
#pragma unroll
            for (int dn = 0; dn < 4; ++dn) {
                acc[dn][0] += part[dn][0]; acc[dn][1] += part[dn][1];
                acc[dn][2] += part[dn][2]; acc[dn][3] += part[dn][3];
            }
        }
        __syncthreads();
    }

    if constexpr (FUSE_WHT) {
        // Stage rounded bf16 [HB, 128] into smem (8 KB for HB=32), then run exact WHT128 -> head-major [H, M, 512] fp16!
        uint16_t* out_s = reinterpret_cast<uint16_t*>(smem);
#pragma unroll
        for (int dn = 0; dn < 4; ++dn) {
            const int col = w_d * 32 + dn * 8 + 2 * t;
            const __nv_bfloat162 lo2 = __floats2bfloat162_rn(acc[dn][0], acc[dn][1]);
            const __nv_bfloat162 hi2 = __floats2bfloat162_rn(acc[dn][2], acc[dn][3]);
            *reinterpret_cast<uint32_t*>(out_s + (w_h * 16 + g) * 128 + col) = *reinterpret_cast<const uint32_t*>(&lo2);
            *reinterpret_cast<uint32_t*>(out_s + (w_h * 16 + g + 8) * 128 + col) = *reinterpret_cast<const uint32_t*>(&hi2);
        }
        __syncthreads();
        const int k = 4 * lane;
        const uint2 sr = *reinterpret_cast<const uint2*>(SUH + d0 + k);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x), s23 = *reinterpret_cast<const __half2*>(&sr.y);
        __half* out_xh = reinterpret_cast<__half*>(OUT);
        for (int h = warp; h < HB; h += WARPS) {
            const uint2 xr = *reinterpret_cast<const uint2*>(out_s + h * 128 + k);
            float v0 = __uint_as_float(xr.x << 16), v1 = __uint_as_float(xr.x & 0xffff0000u);
            float v2 = __uint_as_float(xr.y << 16), v3 = __uint_as_float(xr.y & 0xffff0000u);
            v0 *= __low2float(s01); v1 *= __high2float(s01); v2 *= __low2float(s23); v3 *= __high2float(s23);
            wht128(v0, v1, v2, v3, lane);
            const __half2 o01 = __floats2half2_rn(v0 * RSQRT128, v1 * RSQRT128);
            const __half2 o23 = __floats2half2_rn(v2 * RSQRT128, v3 * RSQRT128);
            uint2 o; o.x = *reinterpret_cast<const uint32_t*>(&o01); o.y = *reinterpret_cast<const uint32_t*>(&o23);
            *reinterpret_cast<uint2*>(out_xh + ((int64_t)(hb + h) * M_tot + m) * 512 + d0 + k) = o;
        }
    } else {
        __nv_bfloat16* mix_out = reinterpret_cast<__nv_bfloat16*>(OUT);
        __nv_bfloat16* o_lo = mix_out + ((int64_t)m * H_DIM + (h_base + g)) * 512 + d0 + w_d * 32 + 2 * t;
        __nv_bfloat16* o_hi = mix_out + ((int64_t)m * H_DIM + (h_base + g + 8)) * 512 + d0 + w_d * 32 + 2 * t;
#pragma unroll
        for (int dn = 0; dn < 4; ++dn) {
            *reinterpret_cast<__nv_bfloat162*>(o_lo + dn * 8) = __floats2bfloat162_rn(acc[dn][0], acc[dn][1]);
            *reinterpret_cast<__nv_bfloat162*>(o_hi + dn * 8) = __floats2bfloat162_rn(acc[dn][2], acc[dn][3]);
        }
    }
}

// ------------------------------------------------------------------- 2. hy4_zmat_win_fused
// Single-launch window attention (n=512, H=64): Score + Exact Softmax_Sink(NB=512, 4 warps) + PV(ldmatrix.x2.trans) + WHT128!
// Eliminates S [M, 64, 512] fp32, P [M, 64, 512] bf16, and mix [M, 64, 512] bf16 DRAM traffic completely!
// Grid: (4, M), Block: 128 threads (4 warps), SMEM: 52,224 B (~51 KB -> 2 CTAs/SM on GB10!).
template <int MODE, bool FUSE_WHT, bool SEP_PART>
__global__ void __launch_bounds__(128, 2) hy4_zmat_win_fused_kernel(
        const __nv_bfloat16* __restrict__ QA, int64_t sqa_m, int64_t sqa_h,
        const __nv_bfloat16* __restrict__ QR, int64_t sqr_m, int64_t sqr_h,
        const uint8_t* __restrict__ VALID, const float* __restrict__ SINK,
        ZMatSrc src, const __half* __restrict__ SUH, void* __restrict__ OUT,
        float scale, int M_tot) {
    constexpr int H_DIM = 64;
    extern __shared__ uint32_t smem[];
    // Phase 1 layout (score): s_mat [16][512] fp32 (32,768 B) + kbuf0/1 XOR-swizzled (16,384 B) + ptrs (512 B) = 49,664 B!
    // Phase 3 layout (PV):    p_mat [16][512] bf16 (16,384 B) + vbuf0/1 XOR-swizzled (32,768 B) + ptrs (512 B) = 49,664 B!
    // 2 * 49,664 B = 99,328 B <= 101,376 B -> 2 CTAs/SM guaranteed on GB10!
    float* s_mat = reinterpret_cast<float*>(smem);                            // 8192 u32 (32,768 B)
    uint4* kbuf0 = reinterpret_cast<uint4*>(smem + 8192);                     // 512 u4 (8,192 B)
    uint4* kbuf1 = kbuf0 + 64 * 8;                                            // 512 u4 (8,192 B)
    const __nv_bfloat16** ptrs = reinterpret_cast<const __nv_bfloat16**>(kbuf1 + 64 * 8); // 64 ptrs (512 B)

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int hb = (int)blockIdx.x * 16;
    const int m = (int)blockIdx.y;

    const __nv_bfloat16* qa_lo0 = QA + (int64_t)m * sqa_m + (int64_t)(hb + g) * sqa_h;
    const __nv_bfloat16* qa_hi0 = QA + (int64_t)m * sqa_m + (int64_t)(hb + g + 8) * sqa_h;
    const __nv_bfloat16* qr_lo0 = QR + (int64_t)m * sqr_m + (int64_t)(hb + g) * sqr_h;
    const __nv_bfloat16* qr_hi0 = QR + (int64_t)m * sqr_m + (int64_t)(hb + g + 8) * sqr_h;

    // ---- Phase 1: Score S [16, 512] fp32 into SMEM (8 tiles of 64 keys, 4 warps x 16 keys = NT=2) ----
    auto issue_k = [&](int k_off, uint4* dst_u4) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const int jj = idx >> 3;
            const int qq = idx & 7;
            const int sc = qq ^ (jj & 7);
            cp_async16(dst_u4 + jj * 8 + sc, reinterpret_cast<const uint4*>(ptrs[jj] + k_off) + qq);
        }
        cp_commit();
    };

    for (int jb = 0; jb < 8; ++jb) {
        const int j0 = jb * 64;
        if (tid < 64) ptrs[tid] = zm_row_ptr<MODE>(src, m, j0 + tid);
        __syncthreads();
        issue_k(0, kbuf0);

        float acc[2][4];
        acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.f;
        acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.f;
        const int j_base = warp * 16;

        for (int bk = 0; bk < 8; ++bk) {
            uint4* cur = (bk & 1) ? kbuf1 : kbuf0;
            uint4* nxt = (bk & 1) ? kbuf0 : kbuf1;
            issue_k((bk + 1) * 64, nxt);
            cp_wait<1>();
            __syncthreads();
            float part[2][4];
            if constexpr (SEP_PART) {
                part[0][0] = part[0][1] = part[0][2] = part[0][3] = 0.f;
                part[1][0] = part[1][1] = part[1][2] = part[1][3] = 0.f;
            }
            const int k0 = bk * 64;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int kin = kt * 16;
                const uint32_t* alo = reinterpret_cast<const uint32_t*>(qa_lo0 + k0 + kin);
                const uint32_t* ahi = reinterpret_cast<const uint32_t*>(qa_hi0 + k0 + kin);
                const uint32_t a0 = alo[t], a1 = ahi[t], a2 = alo[t + 4], a3 = ahi[t + 4];
                const int q0 = kt * 2, q1 = q0 + 1;
#pragma unroll
                for (int jn = 0; jn < 2; ++jn) {
                    const int row = j_base + jn * 8 + g;
                    const int swz = row & 7;
                    const uint32_t b0 = reinterpret_cast<const uint32_t*>(cur + row * 8 + (q0 ^ swz))[t];
                    const uint32_t b1 = reinterpret_cast<const uint32_t*>(cur + row * 8 + (q1 ^ swz))[t];
                    if constexpr (SEP_PART) zm_mma_bf16(part[jn], a0, a1, a2, a3, b0, b1);
                    else zm_mma_bf16(acc[jn], a0, a1, a2, a3, b0, b1);
                }
            }
            if constexpr (SEP_PART) {
                acc[0][0] += part[0][0]; acc[0][1] += part[0][1]; acc[0][2] += part[0][2]; acc[0][3] += part[0][3];
                acc[1][0] += part[1][0]; acc[1][1] += part[1][1]; acc[1][2] += part[1][2]; acc[1][3] += part[1][3];
            }
            __syncthreads();
        }
        cp_wait<0>();
        __syncthreads();
        float acc_r[2][4];
        acc_r[0][0] = acc_r[0][1] = acc_r[0][2] = acc_r[0][3] = 0.f;
        acc_r[1][0] = acc_r[1][1] = acc_r[1][2] = acc_r[1][3] = 0.f;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int kin = kt * 16;
            const uint32_t* alo = reinterpret_cast<const uint32_t*>(qr_lo0 + kin);
            const uint32_t* ahi = reinterpret_cast<const uint32_t*>(qr_hi0 + kin);
            const uint32_t a0 = alo[t], a1 = ahi[t], a2 = alo[t + 4], a3 = ahi[t + 4];
            const int q0 = kt * 2, q1 = q0 + 1;
#pragma unroll
            for (int jn = 0; jn < 2; ++jn) {
                const int row = j_base + jn * 8 + g;
                const int swz = row & 7;
                const uint32_t b0 = reinterpret_cast<const uint32_t*>(kbuf0 + row * 8 + (q0 ^ swz))[t];
                const uint32_t b1 = reinterpret_cast<const uint32_t*>(kbuf0 + row * 8 + (q1 ^ swz))[t];
                zm_mma_bf16(acc_r[jn], a0, a1, a2, a3, b0, b1);
            }
        }
#pragma unroll
        for (int jn = 0; jn < 2; ++jn) {
            const int c = j0 + j_base + jn * 8 + 2 * t;
            s_mat[g * 512 + c]         = (acc[jn][0] + acc_r[jn][0]) * scale;
            s_mat[g * 512 + c + 1]     = (acc[jn][1] + acc_r[jn][1]) * scale;
            s_mat[(g + 8) * 512 + c]     = (acc[jn][2] + acc_r[jn][2]) * scale;
            s_mat[(g + 8) * 512 + c + 1] = (acc[jn][3] + acc_r[jn][3]) * scale;
        }
        __syncthreads();
    }

    // ---- Phase 2: Exact K_._softmax_sink(NB=512, num_warps=4) in-place: s_mat [16][512] fp32 -> p_mat [16][512] bf16 ----
    // Write p_mat into kbuf0 region temporarily (16,384 B fits inside 18,432 B kbuf0+kbuf1!), then copy to smem[0..4095]!
    __nv_bfloat16* p_tmp = reinterpret_cast<__nv_bfloat16*>(kbuf0);
    float* s_red = reinterpret_cast<float*>(ptrs);  // reuse ptrs (512 B) for 4-warp reduction
    const uint8_t* val_row = VALID + (int64_t)m * 512;
    const int c4 = tid * 4;
    const bool v0 = val_row[c4] != 0, v1 = val_row[c4 + 1] != 0;
    const bool v2 = val_row[c4 + 2] != 0, v3 = val_row[c4 + 3] != 0;

    for (int h = 0; h < 16; ++h) {
        const float* sr = s_mat + h * 512;
        const float s0 = v0 ? sr[c4]     : -INFINITY;
        const float s1 = v1 ? sr[c4 + 1] : -INFINITY;
        const float s2 = v2 ? sr[c4 + 2] : -INFINITY;
        const float s3 = v3 ? sr[c4 + 3] : -INFINITY;
        float lm = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, o));
        if (lane == 0) s_red[warp] = lm;
        __syncthreads();
        const float sink_v = SINK[hb + h];
        const float mx = fmaxf(fmaxf(fmaxf(s_red[0], s_red[2]), fmaxf(s_red[1], s_red[3])), sink_v);
        const float e0 = hy4_triton_exp(s0 - mx);
        const float e1 = hy4_triton_exp(s1 - mx);
        const float e2 = hy4_triton_exp(s2 - mx);
        const float e3 = hy4_triton_exp(s3 - mx);
        float ls = __fadd_rn(__fadd_rn(__fadd_rn(e0, e1), e2), e3);
        ls = hy4_warp_sum_bfly(ls);
        if (lane == 0) s_red[warp] = ls;
        __syncthreads();
        const float z = __fadd_rn(__fadd_rn(__fadd_rn(s_red[0], s_red[2]), __fadd_rn(s_red[1], s_red[3])),
                                  hy4_triton_exp(sink_v - mx));
        const __nv_bfloat162 p01 = __floats2bfloat162_rn(hy4_triton_div(e0, z), hy4_triton_div(e1, z));
        const __nv_bfloat162 p23 = __floats2bfloat162_rn(hy4_triton_div(e2, z), hy4_triton_div(e3, z));
        uint2 po; po.x = *reinterpret_cast<const uint32_t*>(&p01); po.y = *reinterpret_cast<const uint32_t*>(&p23);
        *reinterpret_cast<uint2*>(p_tmp + h * 512 + c4) = po;
        __syncthreads();
    }
    // Move p_tmp (16,384 B = 1024 uint4) to smem[0..4095] so vbuf0/vbuf1 (32,768 B) sit cleanly after it!
    uint4* p_dst_u4 = reinterpret_cast<uint4*>(smem);
    const uint4* p_src_u4 = reinterpret_cast<const uint4*>(p_tmp);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        p_dst_u4[tid + i * 128] = p_src_u4[tid + i * 128];
    }
    __syncthreads();

    // ---- Phase 3: PV (4 blocks of D=128) using SMEM P + XOR-swizzled ldmatrix.x2.trans + WHT128 ----
    const __nv_bfloat16* p_mat = reinterpret_cast<const __nv_bfloat16*>(smem);   // 16,384 B (4096 u32)
    uint4* vbuf0 = reinterpret_cast<uint4*>(smem + 4096);                         // 16,384 B
    uint4* vbuf1 = vbuf0 + 64 * 16;                                               // 16,384 B
    const __nv_bfloat16** vptrs = reinterpret_cast<const __nv_bfloat16**>(vbuf1 + 64 * 16); // 512 B (total 49,664 B)

    auto issue_v = [&](int d0_cur, uint4* dst_u4) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = tid + i * 128;
            const int jj = idx >> 4;
            const int qq = idx & 15;
            const int sc = qq ^ (jj & 7);
            cp_async16(dst_u4 + jj * 16 + sc, reinterpret_cast<const uint4*>(vptrs[jj] + d0_cur) + qq);
        }
        cp_commit();
    };

    const int ld_row = lane & 15;
    for (int db = 0; db < 4; ++db) {
        const int d0 = db * 128;
        float acc[4][4];
#pragma unroll
        for (int dn = 0; dn < 4; ++dn)
            acc[dn][0] = acc[dn][1] = acc[dn][2] = acc[dn][3] = 0.f;

        if (tid < 64) vptrs[tid] = zm_row_ptr<MODE>(src, m, tid);
        __syncthreads();
        issue_v(d0, vbuf0);

        for (int bk = 0; bk < 8; ++bk) {
            uint4* cur = (bk & 1) ? vbuf1 : vbuf0;
            uint4* nxt = (bk & 1) ? vbuf0 : vbuf1;
            if (bk + 1 < 8) {
                if (tid < 64) vptrs[tid] = zm_row_ptr<MODE>(src, m, (bk + 1) * 64 + tid);
                __syncthreads();
                issue_v(d0, nxt);
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();

            float part[4][4];
            if constexpr (SEP_PART) {
#pragma unroll
                for (int dn = 0; dn < 4; ++dn)
                    part[dn][0] = part[dn][1] = part[dn][2] = part[dn][3] = 0.f;
            }
            const int k0 = bk * 64;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int jin = kt * 16;
                const uint32_t* alo = reinterpret_cast<const uint32_t*>(p_mat + g * 512 + k0 + jin);
                const uint32_t* ahi = reinterpret_cast<const uint32_t*>(p_mat + (g + 8) * 512 + k0 + jin);
                const uint32_t a0 = alo[t], a1 = ahi[t], a2 = alo[t + 4], a3 = ahi[t + 4];
                const int rk = jin + ld_row;
                const int swz = rk & 7;
#pragma unroll
                for (int dn = 0; dn < 4; ++dn) {
                    const int du4 = (warp * 4 + dn) ^ swz;
                    uint32_t b0, b1;
                    zm_ldmatrix_x2_trans(b0, b1, cur + rk * 16 + du4);
                    if constexpr (SEP_PART) zm_mma_bf16(part[dn], a0, a1, a2, a3, b0, b1);
                    else zm_mma_bf16(acc[dn], a0, a1, a2, a3, b0, b1);
                }
            }
            if constexpr (SEP_PART) {
#pragma unroll
                for (int dn = 0; dn < 4; ++dn) {
                    acc[dn][0] += part[dn][0]; acc[dn][1] += part[dn][1];
                    acc[dn][2] += part[dn][2]; acc[dn][3] += part[dn][3];
                }
            }
            __syncthreads();
        }

        if constexpr (FUSE_WHT) {
            uint16_t* out_s = reinterpret_cast<uint16_t*>(vbuf0);  // 4 KB free inside vbuf0!
#pragma unroll
            for (int dn = 0; dn < 4; ++dn) {
                const int col = warp * 32 + dn * 8 + 2 * t;
                const __nv_bfloat162 lo2 = __floats2bfloat162_rn(acc[dn][0], acc[dn][1]);
                const __nv_bfloat162 hi2 = __floats2bfloat162_rn(acc[dn][2], acc[dn][3]);
                *reinterpret_cast<uint32_t*>(out_s + g * 128 + col) = *reinterpret_cast<const uint32_t*>(&lo2);
                *reinterpret_cast<uint32_t*>(out_s + (g + 8) * 128 + col) = *reinterpret_cast<const uint32_t*>(&hi2);
            }
            __syncthreads();
            const int k = 4 * lane;
            const uint2 sr = *reinterpret_cast<const uint2*>(SUH + d0 + k);
            const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x), s23 = *reinterpret_cast<const __half2*>(&sr.y);
            __half* out_xh = reinterpret_cast<__half*>(OUT);
            for (int h = warp; h < 16; h += 4) {
                const uint2 xr = *reinterpret_cast<const uint2*>(out_s + h * 128 + k);
                float v0 = __uint_as_float(xr.x << 16), v1 = __uint_as_float(xr.x & 0xffff0000u);
                float v2 = __uint_as_float(xr.y << 16), v3 = __uint_as_float(xr.y & 0xffff0000u);
                v0 *= __low2float(s01); v1 *= __high2float(s01); v2 *= __low2float(s23); v3 *= __high2float(s23);
                wht128(v0, v1, v2, v3, lane);
                const __half2 o01 = __floats2half2_rn(v0 * RSQRT128, v1 * RSQRT128);
                const __half2 o23 = __floats2half2_rn(v2 * RSQRT128, v3 * RSQRT128);
                uint2 o; o.x = *reinterpret_cast<const uint32_t*>(&o01); o.y = *reinterpret_cast<const uint32_t*>(&o23);
                *reinterpret_cast<uint2*>(out_xh + ((int64_t)(hb + h) * M_tot + m) * 512 + d0 + k) = o;
            }
            __syncthreads();
        } else {
            __nv_bfloat16* mix_out = reinterpret_cast<__nv_bfloat16*>(OUT);
            __nv_bfloat16* o_lo = mix_out + ((int64_t)m * H_DIM + (hb + g)) * 512 + d0 + warp * 32 + 2 * t;
            __nv_bfloat16* o_hi = mix_out + ((int64_t)m * H_DIM + (hb + g + 8)) * 512 + d0 + warp * 32 + 2 * t;
#pragma unroll
            for (int dn = 0; dn < 4; ++dn) {
                *reinterpret_cast<__nv_bfloat162*>(o_lo + dn * 8) = __floats2bfloat162_rn(acc[dn][0], acc[dn][1]);
                *reinterpret_cast<__nv_bfloat162*>(o_hi + dn * 8) = __floats2bfloat162_rn(acc[dn][2], acc[dn][3]);
            }
        }
    }
}

// ------------------------------------------------------------------- 3. hy4_vdense_xh
// Consumes pre-rotated head-major mix_xh [H, M, Kin] fp16!
// WN=2 x WK=8 (16 warps = 512 threads, NTW=4, 32 KB SMEM, compact exact (h, cb) grid with ZERO dead CTAs!).
// Exact 8-warp K-slice order matching hy4_vdense -> 0-bit diff!
template <int KB, int ST, int MT, bool COMPACT_448>
__global__ void __launch_bounds__(512) hy4_vdense_xh_wn2_kernel(
        const __half* __restrict__ XH, const uint32_t* __restrict__ T, int ldt,
        const __half* __restrict__ SVH, __nv_bfloat16* __restrict__ Y, int ldy,
        int M, int heads, int Kin, int per, int off, int V) {
    extern __shared__ uint32_t smem[];
    constexpr int TW = tile_u32(KB), SW = 4 * TW;
    constexpr int MSTEP = 16 * MT;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int wn = warp >> 3, wk = warp & 7;  // wn in 0..1 (64 cols each), wk in 0..7 (exact 8 K-slices)
    const int g = lane >> 2, t = lane & 3;
    const int grp = (int)blockIdx.x;
    int h, cb;
    if constexpr (COMPACT_448) {
        const int bid = (int)blockIdx.y;
        const int pair = bid / 5, rem = bid % 5;
        if (rem < 3) { h = pair * 2; cb = (h * 448 + 192) / 128 + rem; }
        else         { h = pair * 2 + 1; cb = (h * 448 + 192) / 128 + (rem - 3); }
    } else {
        const int nb = (V + 127) / 128 + 1;
        h = (int)blockIdx.y / nb;
        const int c0_t = h * per + off;
        cb = c0_t / 128 + ((int)blockIdx.y % nb);
        if (cb * 128 >= c0_t + V) { pdl_wait(); pdl_trigger(); return; }
    }
    const int c0 = h * per + off;
    const int r_base = grp * MSTEP;
    const int Rtot = min(MSTEP, M - r_base);
    const int KT = Kin / 16, per_w = KT / 8;
    const int k0 = wk * per_w, k1 = k0 + per_w;
    const int nt0 = cb * 8 + wn * 4;
    uint32_t* stage = smem + (size_t)warp * ST * SW;
    auto issue = [&](int kt, int buf) {
        if (kt < k1) {
            const uint4* src = reinterpret_cast<const uint4*>(T + ((size_t)kt * ldt + nt0) * TW);
            uint4* dst = reinterpret_cast<uint4*>(stage + buf * SW);
            for (int c = lane; c < SW / 4; c += 32) cp_async16(dst + c, src + c);
        }
        cp_commit();
    };
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) issue(k0 + s, s);
    pdl_wait();
    pdl_trigger();
    const uint32_t* xh_u32 = reinterpret_cast<const uint32_t*>(XH + ((size_t)h * M + r_base) * Kin);
    const size_t xh_rs = (size_t)(Kin >> 1);
    int d35_i0 = 0, d35_i1 = 0, d35_i2 = 0, d35_o0 = 0;
    if constexpr (KB == 35) hy4_dq35_init(lane, d35_i0, d35_i1, d35_i2, d35_o0);
    bool lo[MT], hi[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        lo[mt] = (mt * 16 + g) < Rtot;
        hi[mt] = (mt * 16 + g + 8) < Rtot;
    }
    float acc[MT][4][2][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[mt][j][hh][c] = 0.f;
    for (int kt = k0; kt < k1; ++kt) {
        const int i = kt - k0;
        const size_t koff = (size_t)kt * 8 + t;
        uint32_t a0[MT], a1[MT], a2[MT], a3[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const size_t rlo = (size_t)(mt * 16 + g) * xh_rs + koff;
            const size_t rhi = (size_t)(mt * 16 + g + 8) * xh_rs + koff;
            a0[mt] = lo[mt] ? __ldg(xh_u32 + rlo) : 0u;
            a1[mt] = hi[mt] ? __ldg(xh_u32 + rhi) : 0u;
            a2[mt] = lo[mt] ? __ldg(xh_u32 + rlo + 4) : 0u;
            a3[mt] = hi[mt] ? __ldg(xh_u32 + rhi + 4) : 0u;
        }
        issue(kt + ST - 1, (i + ST - 1) % ST);
        cp_wait<ST - 1>();
        __syncwarp();
        const uint32_t* buf = stage + (i % ST) * SW;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            FragB f0, f1;
            if constexpr (KB == 35) dq8_frac35_fast(buf + j * TW, d35_i0, d35_i1, d35_i2, d35_o0, f0, f1);
            else dq_tile<KB>(buf + j * TW, lane * 8, f0, f1);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                mma(acc[mt][j][0], a0[mt], a1[mt], a2[mt], a3[mt], f0.r[0], f0.r[1]);
                mma(acc[mt][j][1], a0[mt], a1[mt], a2[mt], a3[mt], f1.r[0], f1.r[1]);
            }
        }
        __syncwarp();
    }
    cp_wait<0>();
    __syncthreads();
    // Sequential 8-row slices -> red is 8 * 8 * 128 * 4 = 32,768 B!
    float* red = reinterpret_cast<float*>(smem);
    const int n = cb * 128 + 4 * lane, col = n - c0;
    const uint2 sv = *reinterpret_cast<const uint2*>(SVH + n);
    const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
#pragma unroll
    for (int sl = 0; sl < 2 * MT; ++sl) {
        const int r_off = sl * 8;
        const int Rs = min(8, Rtot - r_off);
        if (Rs > 0) {
            if (sl > 0) __syncthreads();
            const int mt = sl >> 1;
            const bool is_hi = (sl & 1) != 0;
            if (g < Rs) {
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh) {
                        const int rcol = wn * 64 + j * 16 + hh * 8 + 2 * t;
                        red[((size_t)wk * 8 + g) * 128 + rcol]     = is_hi ? acc[mt][j][hh][2] : acc[mt][j][hh][0];
                        red[((size_t)wk * 8 + g) * 128 + rcol + 1] = is_hi ? acc[mt][j][hh][3] : acc[mt][j][hh][1];
                    }
            }
            __syncthreads();
            if (warp < Rs) {
                float v0, v1, v2, v3;
                red_rot_row<8>(red, warp, lane, v0, v1, v2, v3, 8);
                if (col >= 0 && col < V) {
                    v0 = v0 * RSQRT128 * __low2float(s01);  v1 = v1 * RSQRT128 * __high2float(s01);
                    v2 = v2 * RSQRT128 * __low2float(s23);  v3 = v3 * RSQRT128 * __high2float(s23);
                    const __nv_bfloat162 o01 = __floats2bfloat162_rn(v0, v1), o23 = __floats2bfloat162_rn(v2, v3);
                    uint2 o; o.x = *reinterpret_cast<const uint32_t*>(&o01); o.y = *reinterpret_cast<const uint32_t*>(&o23);
                    const size_t mh = (size_t)(r_base + r_off + warp) * heads + h;
                    *reinterpret_cast<uint2*>(Y + mh * ldy + col) = o;
                }
            }
        }
    }
}

// M=1 pre-rotated vdense_xh: 8 warps (256 threads), 30 KB SMEM, compact zero-dead-CTA grid, dq8_frac35_fast!
template <int KB, int ST, bool COMPACT_448>
__global__ void __launch_bounds__(256) hy4_vdense_xh_m1_kernel(
        const __half* __restrict__ XH, const uint32_t* __restrict__ T, int ldt,
        const __half* __restrict__ SVH, __nv_bfloat16* __restrict__ Y, int ldy,
        int heads, int Kin, int per, int off, int V) {
    extern __shared__ uint32_t smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    int h, cb;
    if constexpr (COMPACT_448) {
        const int bid = (int)blockIdx.x;
        const int pair = bid / 5, rem = bid % 5;
        if (rem < 3) { h = pair * 2; cb = (h * 448 + 192) / 128 + rem; }
        else         { h = pair * 2 + 1; cb = (h * 448 + 192) / 128 + (rem - 3); }
    } else {
        const int nb = (V + 127) / 128 + 1;
        h = (int)blockIdx.x / nb;
        const int c0_t = h * per + off;
        cb = c0_t / 128 + ((int)blockIdx.x % nb);
        if (cb * 128 >= c0_t + V) { pdl_wait(); pdl_trigger(); return; }
    }
    const int c0 = h * per + off;
    RowGemm<KB, ST, 8> rg(T, ldt, cb, 0, Kin / 16, smem);
    rg.issue_first();
    pdl_wait();
    pdl_trigger();
    const uint32_t* xh_u32 = reinterpret_cast<const uint32_t*>(XH + (size_t)h * Kin);
    int d35_i0 = 0, d35_i1 = 0, d35_i2 = 0, d35_o0 = 0;
    if constexpr (KB == 35) hy4_dq35_init(lane, d35_i0, d35_i1, d35_i2, d35_o0);
    float acc[8][2][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[j][hh][c] = 0.f;
    for (int kt = rg.k0; kt < rg.k1; ++kt) {
        const int i = kt - rg.k0;
        rg.issue(kt + ST - 1, (i + ST - 1) % ST);
        cp_wait<ST - 1>();
        __syncwarp();
        const uint32_t* buf = rg.stage + (i % ST) * rg.SW;
        const uint32_t a0 = (g == 0) ? __ldg(xh_u32 + kt * 8 + t) : 0u;
        const uint32_t a2 = (g == 0) ? __ldg(xh_u32 + kt * 8 + t + 4) : 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            FragB f0, f1;
            if constexpr (KB == 35) dq8_frac35_fast(buf + j * rg.TW, d35_i0, d35_i1, d35_i2, d35_o0, f0, f1);
            else dq_tile<KB>(buf + j * rg.TW, lane * 8, f0, f1);
            mma(acc[j][0], a0, 0u, a2, 0u, f0.r[0], f0.r[1]);
            mma(acc[j][1], a0, 0u, a2, 0u, f1.r[0], f1.r[1]);
        }
        __syncwarp();
    }
    cp_wait<0>();
    __syncthreads();
    float* red = reinterpret_cast<float*>(smem);
    if (g == 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const int col = j * 16 + hh * 8 + 2 * t;
                red[warp * 128 + col]     = acc[j][hh][0];
                red[warp * 128 + col + 1] = acc[j][hh][1];
            }
    }
    __syncthreads();
    if (warp == 0) {
        float v0, v1, v2, v3;
        red_rot<8>(red, lane, v0, v1, v2, v3);
        const int n = cb * 128 + 4 * lane, col = n - c0;
        if (col >= 0 && col < V) {
            const uint2 sv = *reinterpret_cast<const uint2*>(SVH + n);
            const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
            v0 = v0 * RSQRT128 * __low2float(s01);  v1 = v1 * RSQRT128 * __high2float(s01);
            v2 = v2 * RSQRT128 * __low2float(s23);  v3 = v3 * RSQRT128 * __high2float(s23);
            const __nv_bfloat162 o01 = __floats2bfloat162_rn(v0, v1), o23 = __floats2bfloat162_rn(v2, v3);
            uint2 o; o.x = *reinterpret_cast<const uint32_t*>(&o01); o.y = *reinterpret_cast<const uint32_t*>(&o23);
            *reinterpret_cast<uint2*>(Y + (size_t)h * ldy + col) = o;
        }
    }
}

// ------------------------------------------------------------------- 4. hy4_heads_qa_bf16
// Exact BK=64 m16n8k16 batched head GEMM: A [M, H, K] bf16 @ W [H, K, J] bf16 -> OUT [M, H, J] bf16.
// Eliminates BI=64 padding waste at M=48 (exact MT=3!), double-buffered XOR-swizzled ldmatrix.x2.trans -> 0-bit diff!
// Grid: (J / 64, H, cdiv(M, 16*MT)), Block: 128 threads (4 warps x 16 cols = BJ=64).
template <int MT>
__global__ void __launch_bounds__(128, 3) hy4_heads_qa_bf16_kernel(
        const __nv_bfloat16* __restrict__ A, int64_t sa_m, int64_t sa_h,
        const __nv_bfloat16* __restrict__ W, int64_t sw_h, int64_t sw_k,
        __nv_bfloat16* __restrict__ OUT, int64_t so_m, int64_t so_h,
        int M, int K, int J) {
    constexpr int MSTEP = 16 * MT;
    extern __shared__ uint32_t smem[];
    // Double-buffered A [MSTEP, 64] bf16 (MSTEP * 8 uint4) + B [64, 64] bf16 (64 * 8 uint4 = 8 KB)
    constexpr int A_U4 = MSTEP * 8;
    constexpr int B_U4 = 64 * 8;
    uint4* abuf0 = reinterpret_cast<uint4*>(smem);
    uint4* abuf1 = abuf0 + A_U4;
    uint4* bbuf0 = abuf1 + A_U4;
    uint4* bbuf1 = bbuf0 + B_U4;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int j0 = (int)blockIdx.x * 64;
    const int h = (int)blockIdx.y;
    const int m0 = (int)blockIdx.z * MSTEP;
    const int Rtot = min(MSTEP, M - m0);
    const int nbk = K / 64;

    const __nv_bfloat16* a_h = A + (int64_t)h * sa_h;
    const __nv_bfloat16* w_h = W + (int64_t)h * sw_h + j0;

    auto issue_ab = [&](int k0, uint4* dst_a, uint4* dst_b) {
        // Load A [Rtot, 64] bf16 -> MSTEP * 8 uint4 (with zero fill for r >= Rtot)
        constexpr int A_IT = A_U4 / 128;  // 1 for MT=1, 2 for MT=2, 3 for MT=3
#pragma unroll
        for (int i = 0; i < A_IT; ++i) {
            const int idx = tid + i * 128;
            const int r = idx >> 3;
            const int q = idx & 7;
            if (r < Rtot) {
                cp_async16(dst_a + r * 8 + q, reinterpret_cast<const uint4*>(a_h + (int64_t)(m0 + r) * sa_m + k0) + q);
            } else {
                dst_a[r * 8 + q] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // Load B [64, 64] bf16 -> 512 uint4 (4 per thread) with XOR swizzle (q ^ (rk & 7))
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const int rk = idx >> 3;
            const int q = idx & 7;
            const int sc = q ^ (rk & 7);
            cp_async16(dst_b + rk * 8 + sc, reinterpret_cast<const uint4*>(w_h + (int64_t)(k0 + rk) * sw_k) + q);
        }
        cp_commit();
    };

    issue_ab(0, abuf0, bbuf0);
    float acc[MT][2][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        for (int jn = 0; jn < 2; ++jn)
            acc[mt][jn][0] = acc[mt][jn][1] = acc[mt][jn][2] = acc[mt][jn][3] = 0.f;

    const int ld_row = lane & 15;
    for (int bk = 0; bk < nbk; ++bk) {
        uint4* cur_a = (bk & 1) ? abuf1 : abuf0;
        uint4* cur_b = (bk & 1) ? bbuf1 : bbuf0;
        if (bk + 1 < nbk) {
            issue_ab((bk + 1) * 64, (bk & 1) ? abuf0 : abuf1, (bk & 1) ? bbuf0 : bbuf1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const uint32_t* cur_a32 = reinterpret_cast<const uint32_t*>(cur_a);
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int kin = kt * 16;
            const int rk = kin + ld_row;
            const int swz = rk & 7;
            uint32_t b0[2], b1[2];
#pragma unroll
            for (int jn = 0; jn < 2; ++jn) {
                const int du4 = (warp * 2 + jn) ^ swz;
                zm_ldmatrix_x2_trans(b0[jn], b1[jn], cur_b + rk * 8 + du4);
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const uint32_t* alo = cur_a32 + (mt * 16 + g) * 32 + (kin >> 1);
                const uint32_t* ahi = cur_a32 + (mt * 16 + g + 8) * 32 + (kin >> 1);
                const uint32_t a0 = alo[t], a1 = ahi[t], a2 = alo[t + 4], a3 = ahi[t + 4];
                zm_mma_bf16(acc[mt][0], a0, a1, a2, a3, b0[0], b1[0]);
                zm_mma_bf16(acc[mt][1], a0, a1, a2, a3, b0[1], b1[1]);
            }
        }
        __syncthreads();
    }

    __nv_bfloat16* out_h = OUT + (int64_t)h * so_h + j0 + warp * 16 + 2 * t;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r_lo = m0 + mt * 16 + g;
        const int r_hi = r_lo + 8;
        if (r_lo < M) {
            *reinterpret_cast<__nv_bfloat162*>(out_h + (int64_t)r_lo * so_m)     = __floats2bfloat162_rn(acc[mt][0][0], acc[mt][0][1]);
            *reinterpret_cast<__nv_bfloat162*>(out_h + (int64_t)r_lo * so_m + 8) = __floats2bfloat162_rn(acc[mt][1][0], acc[mt][1][1]);
        }
        if (r_hi < M) {
            *reinterpret_cast<__nv_bfloat162*>(out_h + (int64_t)r_hi * so_m)     = __floats2bfloat162_rn(acc[mt][0][2], acc[mt][0][3]);
            *reinterpret_cast<__nv_bfloat162*>(out_h + (int64_t)r_hi * so_m + 8) = __floats2bfloat162_rn(acc[mt][1][2], acc[mt][1][3]);
        }
    }
}

} // namespace

// ------------------------------------------------------------------- Host entry points

template <int H_DIM, int HB, bool FUSE_WHT, bool SEP_PART>
static void zm_pv_xh_mode(int mode, int M, const torch::Tensor& p, const ZMatSrc& src,
                          const __half* suh_p, void* out_p, cudaStream_t st) {
    constexpr size_t smem = (size_t)(2 * 64 * 16) * 16 + 128 * sizeof(void*);  // 33,792 B
    dim3 grid(4, H_DIM / HB, M);
    dim3 blk((HB == 32) ? 256 : 128);
    const auto* pp = (const __nv_bfloat16*)p.data_ptr();
    switch (mode) {
        case 0: hy4_launch_plain(hy4_zmat_pv_xh_kernel<0, H_DIM, HB, FUSE_WHT, SEP_PART>, grid, blk, smem, st, pp, src, suh_p, out_p, M); break;
        case 1: hy4_launch_plain(hy4_zmat_pv_xh_kernel<1, H_DIM, HB, FUSE_WHT, SEP_PART>, grid, blk, smem, st, pp, src, suh_p, out_p, M); break;
        case 2: hy4_launch_plain(hy4_zmat_pv_xh_kernel<2, H_DIM, HB, FUSE_WHT, SEP_PART>, grid, blk, smem, st, pp, src, suh_p, out_p, M); break;
        case 3: hy4_launch_plain(hy4_zmat_pv_xh_kernel<3, H_DIM, HB, FUSE_WHT, SEP_PART>, grid, blk, smem, st, pp, src, suh_p, out_p, M); break;
        default: TORCH_CHECK(false, "hy4_zmat_pv_xh mode");
    }
}

void hy4_zmat_pv_xh(torch::Tensor p, torch::Tensor base_or_ptrs, torch::Tensor scr,
                    torch::Tensor idx, torch::Tensor aux1, torch::Tensor aux2, torch::Tensor lane,
                    c10::optional<torch::Tensor> suh, torch::Tensor out,
                    int64_t mode, int64_t layer_off, int64_t cap, int64_t block, bool sep_part) {
    const at::cuda::OptionalCUDAGuard guard(p.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)p.size(0), H = (int)p.size(1);
    const bool fuse = suh.has_value() && suh->numel() == 512;
    TORCH_CHECK(p.dtype() == torch::kBFloat16 && p.is_contiguous() && (H == 32 || H == 64), "p");
    if (M == 0) return;
    ZMatSrc src = make_zm_src((int)mode, base_or_ptrs, scr, idx, aux1, aux2, lane, layer_off, cap, block);
    const __half* suh_p = fuse ? (const __half*)suh->data_ptr() : nullptr;
    void* out_p = out.data_ptr();
    const bool big_hb = (M >= 4);
    if (H == 64) {
        if (big_hb) {
            if (fuse && !sep_part) zm_pv_xh_mode<64, 32, true, false>((int)mode, M, p, src, suh_p, out_p, st);
            else if (fuse && sep_part) zm_pv_xh_mode<64, 32, true, true>((int)mode, M, p, src, suh_p, out_p, st);
            else if (!fuse && !sep_part) zm_pv_xh_mode<64, 32, false, false>((int)mode, M, p, src, suh_p, out_p, st);
            else zm_pv_xh_mode<64, 32, false, true>((int)mode, M, p, src, suh_p, out_p, st);
        } else {
            if (fuse && !sep_part) zm_pv_xh_mode<64, 16, true, false>((int)mode, M, p, src, suh_p, out_p, st);
            else if (fuse && sep_part) zm_pv_xh_mode<64, 16, true, true>((int)mode, M, p, src, suh_p, out_p, st);
            else if (!fuse && !sep_part) zm_pv_xh_mode<64, 16, false, false>((int)mode, M, p, src, suh_p, out_p, st);
            else zm_pv_xh_mode<64, 16, false, true>((int)mode, M, p, src, suh_p, out_p, st);
        }
    } else {
        if (big_hb) {
            if (fuse && !sep_part) zm_pv_xh_mode<32, 32, true, false>((int)mode, M, p, src, suh_p, out_p, st);
            else if (fuse && sep_part) zm_pv_xh_mode<32, 32, true, true>((int)mode, M, p, src, suh_p, out_p, st);
            else if (!fuse && !sep_part) zm_pv_xh_mode<32, 32, false, false>((int)mode, M, p, src, suh_p, out_p, st);
            else zm_pv_xh_mode<32, 32, false, true>((int)mode, M, p, src, suh_p, out_p, st);
        } else {
            if (fuse && !sep_part) zm_pv_xh_mode<32, 16, true, false>((int)mode, M, p, src, suh_p, out_p, st);
            else if (fuse && sep_part) zm_pv_xh_mode<32, 16, true, true>((int)mode, M, p, src, suh_p, out_p, st);
            else if (!fuse && !sep_part) zm_pv_xh_mode<32, 16, false, false>((int)mode, M, p, src, suh_p, out_p, st);
            else zm_pv_xh_mode<32, 16, false, true>((int)mode, M, p, src, suh_p, out_p, st);
        }
    }
}

template <int MODE, bool FUSE_WHT, bool SEP_PART>
static void launch_win_fused(int M, const torch::Tensor& qa, const torch::Tensor& qr,
                             const torch::Tensor& valid, const torch::Tensor& sink,
                             const ZMatSrc& src, const __half* suh_p, void* out_p, float scale, cudaStream_t st) {
    constexpr size_t smem = (size_t)(8192 + 2 * 64 * 32) * 4 + 64 * sizeof(void*);  // 49,664 B -> 2 CTAs/SM!
    auto kern = hy4_zmat_win_fused_kernel<MODE, FUSE_WHT, SEP_PART>;
    static bool attr_wf = false;
    if (!attr_wf) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024);
        cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        attr_wf = true;
    }
    hy4_launch_plain(kern, dim3(4, M), dim3(128), smem, st,
        (const __nv_bfloat16*)qa.data_ptr(), qa.stride(0), qa.stride(1),
        (const __nv_bfloat16*)qr.data_ptr(), qr.stride(0), qr.stride(1),
        (const uint8_t*)valid.data_ptr(), (const float*)sink.data_ptr(),
        src, suh_p, out_p, scale, M);
}

void hy4_zmat_win_fused(torch::Tensor qa, torch::Tensor qr, torch::Tensor valid, torch::Tensor sink,
                        torch::Tensor base_or_ptrs, torch::Tensor scr,
                        torch::Tensor idx, torch::Tensor aux1, torch::Tensor aux2, torch::Tensor lane,
                        c10::optional<torch::Tensor> suh, torch::Tensor out,
                        int64_t mode, int64_t layer_off, int64_t cap, int64_t block, double scale, bool sep_part) {
    const at::cuda::OptionalCUDAGuard guard(qa.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)qa.size(0);
    TORCH_CHECK(qa.size(1) == 64 && qa.size(2) == 512 && idx.size(1) == 512 && (mode == 1 || mode == 3), "win_fused");
    if (M == 0) return;
    ZMatSrc src = make_zm_src((int)mode, base_or_ptrs, scr, idx, aux1, aux2, lane, layer_off, cap, block);
    const bool fuse = suh.has_value() && suh->numel() == 512;
    const __half* suh_p = fuse ? (const __half*)suh->data_ptr() : nullptr;
    void* out_p = out.data_ptr();
    const float sc = (float)scale;
    if (mode == 1) {
        if (fuse && !sep_part) launch_win_fused<1, true, false>(M, qa, qr, valid, sink, src, suh_p, out_p, sc, st);
        else if (fuse && sep_part) launch_win_fused<1, true, true>(M, qa, qr, valid, sink, src, suh_p, out_p, sc, st);
        else if (!fuse && !sep_part) launch_win_fused<1, false, false>(M, qa, qr, valid, sink, src, suh_p, out_p, sc, st);
        else launch_win_fused<1, false, true>(M, qa, qr, valid, sink, src, suh_p, out_p, sc, st);
    } else {
        if (fuse && !sep_part) launch_win_fused<3, true, false>(M, qa, qr, valid, sink, src, suh_p, out_p, sc, st);
        else if (fuse && sep_part) launch_win_fused<3, true, true>(M, qa, qr, valid, sink, src, suh_p, out_p, sc, st);
        else if (!fuse && !sep_part) launch_win_fused<3, false, false>(M, qa, qr, valid, sink, src, suh_p, out_p, sc, st);
        else launch_win_fused<3, false, true>(M, qa, qr, valid, sink, src, suh_p, out_p, sc, st);
    }
}

template <int KB, int ST, int MT_V, bool C448_V>
static void launch_vdense_xh_wn2(const torch::Tensor& xh, const torch::Tensor& t, const torch::Tensor& svh,
                                 torch::Tensor& y, int n_x, int MG, int ldt, int M, int heads, int Kin,
                                 int per, int off, int V, size_t smem_wn2, cudaStream_t st) {
    auto kern = hy4_vdense_xh_wn2_kernel<KB, ST, MT_V, C448_V>;
    static bool a_m = false;
    if (!a_m) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024);
        a_m = true;
    }
    launch(kern, dim3(MG, n_x), dim3(512), smem_wn2, st, (const __half*)xh.data_ptr(), (const uint32_t*)t.data_ptr(),
        ldt, (const __half*)svh.data_ptr(), (__nv_bfloat16*)y.data_ptr(), (int)y.stride(0), M, heads, Kin, per, off, V);
}

template <int KB>
static void hy4_vdense_xh_dispatch(const torch::Tensor& xh, const torch::Tensor& t, const torch::Tensor& svh,
                                   torch::Tensor& y, int M, int heads, int Kin, int per, int off, int V, cudaStream_t st) {
    constexpr int ST = 3, TW = tile_u32(KB);
    const bool c448 = (per == 448 && off == 192 && V == 256 && (heads % 2 == 0));
    const int n_x = c448 ? ((heads / 2) * 5) : (heads * ((V + 127) / 128 + 1));
    const int ldt = (int)(t.stride(0) / t.stride(1));
    if (M == 1) {
        constexpr size_t smem_m1 = std::max((size_t)8 * ST * 8 * TW * 4, (size_t)8 * 128 * 4);
        if (c448) {
            auto kern = hy4_vdense_xh_m1_kernel<KB, ST, true>;
            static bool a1 = false;
            if (!a1) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024); a1 = true; }
            launch(kern, dim3(n_x), dim3(256), smem_m1, st, (const __half*)xh.data_ptr(), (const uint32_t*)t.data_ptr(),
                ldt, (const __half*)svh.data_ptr(), (__nv_bfloat16*)y.data_ptr(), (int)y.stride(0), heads, Kin, per, off, V);
        } else {
            auto kern = hy4_vdense_xh_m1_kernel<KB, ST, false>;
            static bool a2 = false;
            if (!a2) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024); a2 = true; }
            launch(kern, dim3(n_x), dim3(256), smem_m1, st, (const __half*)xh.data_ptr(), (const uint32_t*)t.data_ptr(),
                ldt, (const __half*)svh.data_ptr(), (__nv_bfloat16*)y.data_ptr(), (int)y.stride(0), heads, Kin, per, off, V);
        }
        return;
    }
    constexpr size_t smem_wn2 = std::max((size_t)16 * ST * 4 * TW * 4, (size_t)8 * 8 * 128 * 4);
    const int mt = (M > 16) ? 2 : 1;  // MT<=2 guarantees STACK:0 LOCAL:0 on SM121a; grp in blockIdx.x gives L2 reuse
    const int MG = (M + 16 * mt - 1) / (16 * mt);
    if (c448) {
        if (mt == 2) launch_vdense_xh_wn2<KB, ST, 2, true>(xh, t, svh, y, n_x, MG, ldt, M, heads, Kin, per, off, V, smem_wn2, st);
        else launch_vdense_xh_wn2<KB, ST, 1, true>(xh, t, svh, y, n_x, MG, ldt, M, heads, Kin, per, off, V, smem_wn2, st);
    } else {
        if (mt == 2) launch_vdense_xh_wn2<KB, ST, 2, false>(xh, t, svh, y, n_x, MG, ldt, M, heads, Kin, per, off, V, smem_wn2, st);
        else launch_vdense_xh_wn2<KB, ST, 1, false>(xh, t, svh, y, n_x, MG, ldt, M, heads, Kin, per, off, V, smem_wn2, st);
    }
}

void hy4_vdense_xh(torch::Tensor xh, torch::Tensor t, torch::Tensor svh, torch::Tensor y,
                   int64_t heads, int64_t per, int64_t off) {
    const at::cuda::OptionalCUDAGuard guard(xh.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(xh.dtype() == torch::kHalf && xh.is_contiguous() && xh.dim() == 3 && xh.size(0) == heads, "xh [H, M, Kin]");
    TORCH_CHECK(t.dtype() == torch::kInt16 && t.dim() == 3 && t.stride(2) == 1 && t.stride(1) == t.size(2), "t");
    TORCH_CHECK(y.dtype() == torch::kBFloat16 && y.stride(1) == 1, "y");
    const int kb = t.size(2) % 16 ? 10 * (int)(t.size(2) / 16) + 5 : (int)(t.size(2) / 16);
    const int M = (int)xh.size(1), Kin = (int)xh.size(2), V = (int)y.size(1);
    if (M == 0) return;
    switch (kb) {
        case 2: hy4_vdense_xh_dispatch<2>(xh, t, svh, y, M, (int)heads, Kin, (int)per, (int)off, V, st); break;
        case 3: hy4_vdense_xh_dispatch<3>(xh, t, svh, y, M, (int)heads, Kin, (int)per, (int)off, V, st); break;
        case 4: hy4_vdense_xh_dispatch<4>(xh, t, svh, y, M, (int)heads, Kin, (int)per, (int)off, V, st); break;
        case 5: hy4_vdense_xh_dispatch<5>(xh, t, svh, y, M, (int)heads, Kin, (int)per, (int)off, V, st); break;
        case 6: hy4_vdense_xh_dispatch<6>(xh, t, svh, y, M, (int)heads, Kin, (int)per, (int)off, V, st); break;
        case 7: hy4_vdense_xh_dispatch<7>(xh, t, svh, y, M, (int)heads, Kin, (int)per, (int)off, V, st); break;
        case 8: hy4_vdense_xh_dispatch<8>(xh, t, svh, y, M, (int)heads, Kin, (int)per, (int)off, V, st); break;
        case 15: hy4_vdense_xh_dispatch<15>(xh, t, svh, y, M, (int)heads, Kin, (int)per, (int)off, V, st); break;
        case 25: hy4_vdense_xh_dispatch<25>(xh, t, svh, y, M, (int)heads, Kin, (int)per, (int)off, V, st); break;
        case 35: hy4_vdense_xh_dispatch<35>(xh, t, svh, y, M, (int)heads, Kin, (int)per, (int)off, V, st); break;
        default: TORCH_CHECK(false, "hy4_vdense_xh kb");
    }
}

void hy4_heads_qa_bf16(torch::Tensor a, torch::Tensor w, torch::Tensor out) {
    const at::cuda::OptionalCUDAGuard guard(a.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)a.size(0), H = (int)a.size(1), K = (int)a.size(2), J = (int)w.size(2);
    TORCH_CHECK(a.dtype() == torch::kBFloat16 && w.dtype() == torch::kBFloat16 && out.dtype() == torch::kBFloat16, "bf16");
    TORCH_CHECK(a.stride(2) == 1 && w.stride(2) == 1 && out.stride(2) == 1 && (K % 64 == 0) && (J % 64 == 0), "shapes");
    TORCH_CHECK(a.stride(0) % 8 == 0 && a.stride(1) % 8 == 0 && w.stride(0) % 8 == 0 && w.stride(1) % 8 == 0, "align8");
    if (M == 0 || H == 0) return;
    const int mt = (M > 32 && (M <= 48 || M > 64)) ? 3 : ((M > 16) ? 2 : 1);
    const int gm = (M + 16 * mt - 1) / (16 * mt);
    const dim3 grid(J / 64, H, gm);
    const dim3 blk(128);
    const size_t smem = (size_t)(2 * (16 * mt * 8 + 64 * 8)) * 16;
    const auto* ap = (const __nv_bfloat16*)a.data_ptr();
    const auto* wp = (const __nv_bfloat16*)w.data_ptr();
    auto* op = (__nv_bfloat16*)out.data_ptr();
    if (mt == 3) {
        hy4_launch_plain(hy4_heads_qa_bf16_kernel<3>, grid, blk, smem, st,
            ap, a.stride(0), a.stride(1), wp, w.stride(0), w.stride(1), op, out.stride(0), out.stride(1), M, K, J);
    } else if (mt == 2) {
        hy4_launch_plain(hy4_heads_qa_bf16_kernel<2>, grid, blk, smem, st,
            ap, a.stride(0), a.stride(1), wp, w.stride(0), w.stride(1), op, out.stride(0), out.stride(1), M, K, J);
    } else {
        hy4_launch_plain(hy4_heads_qa_bf16_kernel<1>, grid, blk, smem, st,
            ap, a.stride(0), a.stride(1), wp, w.stride(0), w.stride(1), op, out.stride(0), out.stride(1), M, K, J);
    }
}
