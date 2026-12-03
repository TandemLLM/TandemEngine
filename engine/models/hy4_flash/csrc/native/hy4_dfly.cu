// Wave 3 Batch 4: Zero-Materialization Split-K Flash-MLA + Fused HC Block-Mix for DFly2
//   1. hy4_dfly_flash_split          : Indirect-gather online-softmax split-K MLA directly from lane lat/pick_q/pick_ok
//                                      (Q=6, HB=4 -> 24 rows/CTA for 3L DFly; Q=1, HB=16 -> 16 rows/CTA for 5x HC!)
//   2. hy4_dfly_flash_combine        : Log-sum-exp split combine + sink + optional suh WHT128 -> head-major mix_xh fp16
//   3. hy4_dfly_hc_combine_blk_mix   : Fused split combine + HC block attention + tanh gate + optional suh WHT128

namespace {

// Grid: (SPLITS, B, H / HB), Block: 256 threads (8 warps).
// SMEM: 32*512*2 (32,768 B) + 32*64*2 (4,096 B) + 2*32*32*4 (8,192 B) + aux (1,024 B) = 46,080 B (~45 KB -> 2 CTAs/SM!)
template <int Q_ROWS, int HB, bool HAS_OWN>
__global__ void __launch_bounds__(256, 2) hy4_dfly_flash_split_kernel(
        const __nv_bfloat16* __restrict__ QA, int64_t sqa_bq, int64_t sqa_h,
        const __nv_bfloat16* __restrict__ QR, int64_t sqr_bq, int64_t sqr_h,
        const __nv_bfloat16* __restrict__ OWN, int64_t sown_b, int64_t sown_q,
        const int64_t* __restrict__ LAT_PTRS, const int64_t* __restrict__ PQ_PTRS,
        const int64_t* __restrict__ POK_PTRS, const int64_t* __restrict__ LT,
        const int64_t* __restrict__ CAPS,
        float* __restrict__ OUT_ACC, float* __restrict__ OUT_M, float* __restrict__ OUT_L,
        int B, int H, int n_ctx, int SPLITS, float scale) {
    constexpr int NROWS = HB * Q_ROWS;
    constexpr int MT = (NROWS + 15) / 16;  // 2 for Q=6,HB=4 (24 rows); 1 for Q=1,HB=16 (16 rows)
    extern __shared__ uint32_t smem[];
    uint4* kbuf_n = reinterpret_cast<uint4*>(smem);                         // 32 * 64 u4 = 32,768 B
    uint4* kbuf_r = kbuf_n + 32 * 64;                                       // 32 * 8 u4  =  4,096 B
    float* s_part = reinterpret_cast<float*>(kbuf_r + 32 * 8);              // 2 * 32 * 32 f32 = 8,192 B
    __nv_bfloat16* p_smem = reinterpret_cast<__nv_bfloat16*>(s_part);       // 32 * 32 bf16 = 2,048 B (overlaid!)
    const __nv_bfloat16** kptrs = reinterpret_cast<const __nv_bfloat16**>(s_part + 2 * 32 * 32); // 32 ptrs (256 B)
    uint8_t* kmask = reinterpret_cast<uint8_t*>(kptrs + 32);                // 32 B
    float* s_m = reinterpret_cast<float*>(kmask + 32);                      // 32 f32 (128 B)
    float* s_l = s_m + 32;                                                  // 32 f32 (128 B)
    float* s_alpha = s_l + 32;                                              // 32 f32 (128 B)

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int sid = (int)blockIdx.x;
    const int b = (int)blockIdx.y;
    const int h0 = (int)blockIdx.z * HB;

    if (tid < 32) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.f;
        s_alpha[tid] = 0.f;
    }
    __syncthreads();

    const __nv_bfloat16* lat_b = reinterpret_cast<const __nv_bfloat16*>(LAT_PTRS[b]);
    const int64_t* pq_b = reinterpret_cast<const int64_t*>(PQ_PTRS[b]);
    const uint8_t* pok_b = reinterpret_cast<const uint8_t*>(POK_PTRS[b]);
    const int64_t lt_b = LT[b];
    const int64_t cap_b = CAPS[b];

    const int per_split = ((n_ctx / 32) + SPLITS - 1) / SPLITS;
    const int tb_start = sid * per_split;
    const int tb_end = min(n_ctx / 32, tb_start + per_split);
    const bool do_own = HAS_OWN && (sid == SPLITS - 1);
    const int n_tiles = max(0, tb_end - tb_start) + (do_own ? 1 : 0);

    float acc[MT][8][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int dn = 0; dn < 8; ++dn)
            acc[mt][dn][0] = acc[mt][dn][1] = acc[mt][dn][2] = acc[mt][dn][3] = 0.f;

    const int w_k = warp >> 2;  // 0..1 (256 dims each; w_k=1 also does rope)
    const int w_n = warp & 3;   // 0..3 (8 keys each)
    const int ld_row = lane & 15;
    const int k_base = w_k * 256;

    // Pack (hr_lo, qi_lo, hr_hi, qi_hi) into 1 uint32 per mt (2 regs total -> eliminates int / and % with 0 spill!)
    uint32_t rmeta[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r_lo = mt * 16 + g, r_hi = r_lo + 8;
        const uint32_t h_lo = (r_lo < NROWS) ? (uint32_t)(h0 + (r_lo / Q_ROWS)) : 255u;
        const uint32_t q_lo = (r_lo < NROWS) ? (uint32_t)(r_lo % Q_ROWS) : 0u;
        const uint32_t h_hi = (r_hi < NROWS) ? (uint32_t)(h0 + (r_hi / Q_ROWS)) : 255u;
        const uint32_t q_hi = (r_hi < NROWS) ? (uint32_t)(r_hi % Q_ROWS) : 0u;
        rmeta[mt] = h_lo | (q_lo << 8) | (h_hi << 16) | (q_hi << 24);
    }

    for (int ti = 0; ti < n_tiles; ++ti) {
        const bool is_own = do_own && (ti == n_tiles - 1);
        if (tid < 32) {
            if (is_own) {
                if (tid < Q_ROWS) {
                    kptrs[tid] = OWN + (int64_t)b * sown_b + (int64_t)tid * sown_q;
                    kmask[tid] = 1u;
                } else {
                    kptrs[tid] = OWN + (int64_t)b * sown_b;
                    kmask[tid] = 0u;
                }
            } else {
                const int j = (tb_start + ti) * 32 + tid;
                const int64_t pq = pq_b[j];
                const bool ok = (pok_b[j] != 0) && (pq < lt_b);
                int64_t qc = pq;
                if (qc < 0) qc = 0;
                if (qc >= cap_b) qc = cap_b - 1;
                kptrs[tid] = lat_b + qc * 576;
                kmask[tid] = ok ? 1u : 0u;
            }
        }
        __syncthreads();

        // Cooperative cp_async16 load of K_nope [32, 512] (8 u4/thread) + K_rope [32, 64] (1 u4/thread)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = tid + i * 256;
            const int rk = idx >> 6;          // 0..31
            const int qq = idx & 63;          // 0..63
            const int sc = qq ^ (rk & 7);
            cp_async16(kbuf_n + rk * 64 + sc, reinterpret_cast<const uint4*>(kptrs[rk]) + qq);
        }
        {
            const int rk = tid >> 3;          // 0..31
            const int qq = tid & 7;           // 0..7
            const int sc = qq ^ (rk & 7);
            cp_async16(kbuf_r + rk * 8 + sc, reinterpret_cast<const uint4*>(kptrs[rk] + 512) + qq);
        }
        cp_commit();
        cp_wait<0>();
        __syncthreads();

        // ---- Score: 2 K-halves (w_k=0: 0..255, w_k=1: 256..511 + rope) x 4 key-tiles (w_n=0..3) ----
        float sc[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) sc[mt][0] = sc[mt][1] = sc[mt][2] = sc[mt][3] = 0.f;

        const int j_row = w_n * 8 + g;
        const int j_swz = j_row & 7;
        for (int kt = 0; kt < 16; ++kt) {
            const int kin = k_base + kt * 16;
            const int q0 = (kin >> 3), q1 = q0 + 1;
            const uint32_t b0 = reinterpret_cast<const uint32_t*>(kbuf_n + j_row * 64 + (q0 ^ j_swz))[t];
            const uint32_t b1 = reinterpret_cast<const uint32_t*>(kbuf_n + j_row * 64 + (q1 ^ j_swz))[t];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const uint32_t rm = rmeta[mt];
                const int h_lo = (int)(rm & 0xffu), q_lo = (int)((rm >> 8) & 0xffu);
                const int h_hi = (int)((rm >> 16) & 0xffu), q_hi = (int)(rm >> 24);
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                if (h_lo < 255) {
                    const uint32_t* p_lo = reinterpret_cast<const uint32_t*>(QA + (int64_t)(b * Q_ROWS + q_lo) * sqa_bq + (int64_t)h_lo * sqa_h + kin);
                    a0 = __ldg(p_lo + t); a2 = __ldg(p_lo + t + 4);
                }
                if (h_hi < 255) {
                    const uint32_t* p_hi = reinterpret_cast<const uint32_t*>(QA + (int64_t)(b * Q_ROWS + q_hi) * sqa_bq + (int64_t)h_hi * sqa_h + kin);
                    a1 = __ldg(p_hi + t); a3 = __ldg(p_hi + t + 4);
                }
                zm_mma_bf16(sc[mt], a0, a1, a2, a3, b0, b1);
            }
        }
        if (w_k == 1) {
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int kin = kt * 16;
                const int q0 = kt * 2, q1 = q0 + 1;
                const uint32_t b0 = reinterpret_cast<const uint32_t*>(kbuf_r + j_row * 8 + (q0 ^ j_swz))[t];
                const uint32_t b1 = reinterpret_cast<const uint32_t*>(kbuf_r + j_row * 8 + (q1 ^ j_swz))[t];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const uint32_t rm = rmeta[mt];
                    const int h_lo = (int)(rm & 0xffu), q_lo = (int)((rm >> 8) & 0xffu);
                    const int h_hi = (int)((rm >> 16) & 0xffu), q_hi = (int)(rm >> 24);
                    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                    if (h_lo < 255) {
                        const uint32_t* p_lo = reinterpret_cast<const uint32_t*>(QR + (int64_t)(b * Q_ROWS + q_lo) * sqr_bq + (int64_t)h_lo * sqr_h + kin);
                        a0 = __ldg(p_lo + t); a2 = __ldg(p_lo + t + 4);
                    }
                    if (h_hi < 255) {
                        const uint32_t* p_hi = reinterpret_cast<const uint32_t*>(QR + (int64_t)(b * Q_ROWS + q_hi) * sqr_bq + (int64_t)h_hi * sqr_h + kin);
                        a1 = __ldg(p_hi + t); a3 = __ldg(p_hi + t + 4);
                    }
                    zm_mma_bf16(sc[mt], a0, a1, a2, a3, b0, b1);
                }
            }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int r_lo = mt * 16 + g, r_hi = r_lo + 8;
            const int col = w_n * 8 + 2 * t;
            s_part[(w_k * 32 + r_lo) * 32 + col]     = sc[mt][0];
            s_part[(w_k * 32 + r_lo) * 32 + col + 1] = sc[mt][1];
            s_part[(w_k * 32 + r_hi) * 32 + col]     = sc[mt][2];
            s_part[(w_k * 32 + r_hi) * 32 + col + 1] = sc[mt][3];
        }
        __syncthreads();

        // ---- Online softmax across 32 keys (1 lane per key, 8 warps sweeping NROWS) ----
        // Save P into registers first since p_smem overlays s_part!
        __nv_bfloat16 p_reg[4];
        int r_cnt = 0;
        for (int r = warp; r < NROWS; r += 8) {
            const int q_idx = r % Q_ROWS;
            const bool ok = (kmask[lane] != 0) && (!is_own || lane <= q_idx);
            const float v = ok ? ((s_part[r * 32 + lane] + s_part[(32 + r) * 32 + lane]) * scale) : -INFINITY;
            float rmax = v;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, o));
            const float m_old = s_m[r];
            const float m_new = fmaxf(m_old, rmax);
            const float p_f = (ok && m_new > -INFINITY) ? __expf(v - m_new) : 0.f;
            const float alpha = (m_old > -INFINITY && m_new > -INFINITY) ? __expf(m_old - m_new) : 0.f;
            float lsum = p_f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, o);
            p_reg[r_cnt++] = __float2bfloat16_rn(p_f);
            if (lane == 0) {
                s_m[r] = m_new;
                s_l[r] = s_l[r] * alpha + lsum;
                s_alpha[r] = alpha;
            }
        }
        __syncthreads();
        r_cnt = 0;
        for (int r = warp; r < NROWS; r += 8) {
            p_smem[r * 32 + lane] = p_reg[r_cnt++];
        }
        for (int r = NROWS + warp; r < MT * 16; r += 8) {
            p_smem[r * 32 + lane] = __float2bfloat16_rn(0.f);
        }
        __syncthreads();

        // ---- PV update: 8 warps x 64 dims (= 512 dims), rescale acc by s_alpha then 2 kt steps ----
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const float alo_s = s_alpha[mt * 16 + g];
            const float ahi_s = s_alpha[mt * 16 + g + 8];
#pragma unroll
            for (int dn = 0; dn < 8; ++dn) {
                acc[mt][dn][0] *= alo_s; acc[mt][dn][1] *= alo_s;
                acc[mt][dn][2] *= ahi_s; acc[mt][dn][3] *= ahi_s;
            }
        }
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            const int jin = kt * 16;
            const int rk = jin + ld_row;
            const int swz = rk & 7;
            uint32_t a0[MT], a1[MT], a2[MT], a3[MT];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const uint32_t* plo = reinterpret_cast<const uint32_t*>(p_smem + (mt * 16 + g) * 32 + jin);
                const uint32_t* phi = reinterpret_cast<const uint32_t*>(p_smem + (mt * 16 + g + 8) * 32 + jin);
                a0[mt] = plo[t]; a1[mt] = phi[t]; a2[mt] = plo[t + 4]; a3[mt] = phi[t + 4];
            }
#pragma unroll
            for (int dn = 0; dn < 8; ++dn) {
                const int du4 = (warp * 8 + dn) ^ swz;
                uint32_t b0, b1;
                zm_ldmatrix_x2_trans(b0, b1, kbuf_n + rk * 64 + du4);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    zm_mma_bf16(acc[mt][dn], a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
                }
            }
        }
        __syncthreads();
    }

    // Write partial (OUT_ACC [SPLITS, B*Q, H, 512], OUT_M/OUT_L [SPLITS, B*Q, H])
    const int64_t bq_stride = (int64_t)H * 512;
    const int64_t sp_acc_off = (int64_t)sid * (B * Q_ROWS) * bq_stride;
    const int64_t sp_ml_off = (int64_t)sid * (B * Q_ROWS) * H;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r_lo = mt * 16 + g, r_hi = r_lo + 8;
        if (r_lo < NROWS) {
            const int hr = h0 + (r_lo / Q_ROWS), qr_i = r_lo % Q_ROWS;
            float* dst = OUT_ACC + sp_acc_off + (int64_t)(b * Q_ROWS + qr_i) * bq_stride + (int64_t)hr * 512 + warp * 64 + 2 * t;
#pragma unroll
            for (int dn = 0; dn < 8; ++dn) {
                *reinterpret_cast<float2*>(dst + dn * 8) = make_float2(acc[mt][dn][0], acc[mt][dn][1]);
            }
        }
        if (r_hi < NROWS) {
            const int hr = h0 + (r_hi / Q_ROWS), qr_i = r_hi % Q_ROWS;
            float* dst = OUT_ACC + sp_acc_off + (int64_t)(b * Q_ROWS + qr_i) * bq_stride + (int64_t)hr * 512 + warp * 64 + 2 * t;
#pragma unroll
            for (int dn = 0; dn < 8; ++dn) {
                *reinterpret_cast<float2*>(dst + dn * 8) = make_float2(acc[mt][dn][2], acc[mt][dn][3]);
            }
        }
    }
    if (tid < NROWS) {
        const int hr = h0 + (tid / Q_ROWS), qr_i = tid % Q_ROWS;
        const int64_t idx = sp_ml_off + (int64_t)(b * Q_ROWS + qr_i) * H + hr;
        OUT_M[idx] = s_m[tid];
        OUT_L[idx] = s_l[tid];
    }
}

// ------------------------------------------------------------------- 2. hy4_dfly_flash_combine
// Combines SPLITS partials + sink -> optional suh WHT128 -> head-major mix_xh [H, BQ, 512] fp16 (or [BQ, H, 512] bf16).
// Grid: (BQ, H), Block: 128 threads (4 warps = 4 WHT128 blocks covering all 512 dims!).
template <bool FUSE_WHT>
__global__ void __launch_bounds__(128) hy4_dfly_flash_combine_kernel(
        const float* __restrict__ ACC, const float* __restrict__ M_IN, const float* __restrict__ L_IN,
        const float* __restrict__ SINK, const __half* __restrict__ SUH, void* __restrict__ OUT,
        int BQ, int H, int SPLITS) {
    const int bq = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
    const int d0 = warp * 128 + 4 * lane;

    float gmax = SINK[h];
    for (int s = 0; s < SPLITS; ++s) {
        const float ms = M_IN[((int64_t)s * BQ + bq) * H + h];
        if (ms > gmax) gmax = ms;
    }
    float gl = __expf(SINK[h] - gmax);
    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
    for (int s = 0; s < SPLITS; ++s) {
        const int64_t ml_i = ((int64_t)s * BQ + bq) * H + h;
        const float ms = M_IN[ml_i];
        const float ls = L_IN[ml_i];
        if (ms > -INFINITY && ls > 0.f) {
            const float w = __expf(ms - gmax);
            gl += ls * w;
            const float4 a = *reinterpret_cast<const float4*>(ACC + (ml_i * 512) + d0);
            v0 += a.x * w; v1 += a.y * w; v2 += a.z * w; v3 += a.w * w;
        }
    }
    const float inv = 1.0f / gl;
    v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;

    if constexpr (FUSE_WHT) {
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(v0, v1);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(v2, v3);
        uint2 xr; xr.x = *reinterpret_cast<const uint32_t*>(&b01); xr.y = *reinterpret_cast<const uint32_t*>(&b23);
        const uint2 sr = *reinterpret_cast<const uint2*>(SUH + d0);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x), s23 = *reinterpret_cast<const __half2*>(&sr.y);
        float w0 = __uint_as_float(xr.x << 16) * __low2float(s01);
        float w1 = __uint_as_float(xr.x & 0xffff0000u) * __high2float(s01);
        float w2 = __uint_as_float(xr.y << 16) * __low2float(s23);
        float w3 = __uint_as_float(xr.y & 0xffff0000u) * __high2float(s23);
        wht128(w0, w1, w2, w3, lane);
        const __half2 o01 = __floats2half2_rn(w0 * RSQRT128, w1 * RSQRT128);
        const __half2 o23 = __floats2half2_rn(w2 * RSQRT128, w3 * RSQRT128);
        uint2 o; o.x = *reinterpret_cast<const uint32_t*>(&o01); o.y = *reinterpret_cast<const uint32_t*>(&o23);
        *reinterpret_cast<uint2*>(reinterpret_cast<__half*>(OUT) + ((int64_t)h * BQ + bq) * 512 + d0) = o;
    } else {
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(v0, v1);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(v2, v3);
        uint2 o; o.x = *reinterpret_cast<const uint32_t*>(&b01); o.y = *reinterpret_cast<const uint32_t*>(&b23);
        *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(OUT) + ((int64_t)bq * H + h) * 512 + d0) = o;
    }
}

// ------------------------------------------------------------------- 3. hy4_dfly_hc_combine_blk_mix
// Fused split combine (ctx_read fp32) + HC block attention (slot+1 <= 6 keys) + tanh gate + optional suh WHT128!
// Grid: (B, H), Block: 128 threads (4 warps x 128 dims = 512 dims).
template <bool FUSE_WHT>
__global__ void __launch_bounds__(128) hy4_dfly_hc_combine_blk_mix_kernel(
        const float* __restrict__ ACC, const float* __restrict__ M_IN, const float* __restrict__ L_IN,
        const float* __restrict__ SINK_CTX,
        const __nv_bfloat16* __restrict__ QA, int64_t sqa_b, int64_t sqa_h,
        const __nv_bfloat16* __restrict__ QR, int64_t sqr_b, int64_t sqr_h,
        const __nv_bfloat16* __restrict__ BLK, int64_t sblk_b, int64_t sblk_s,
        const float* __restrict__ REL, int64_t srel_h,
        const float* __restrict__ SINK_BLK,
        const __nv_bfloat16* __restrict__ GLIN, int64_t sgl_b,
        const float* __restrict__ GBIAS, int64_t sgb_h,
        const __half* __restrict__ SUH, void* __restrict__ OUT,
        int B, int H, int SPLITS, int slot, int depth, float scale) {
    __shared__ float s_dot[8][4];  // up to 8 slots x 4 warps
    __shared__ float s_lg[8];
    __shared__ float s_w[8];

    const int b = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int d0 = warp * 128 + 4 * lane;

    // 1. Combine SPLITS -> ctx_read (fp32, 4 floats/thread)
    float gmax = SINK_CTX[h];
    for (int s = 0; s < SPLITS; ++s) {
        const float ms = M_IN[((int64_t)s * B + b) * H + h];
        if (ms > gmax) gmax = ms;
    }
    float gl = __expf(SINK_CTX[h] - gmax);
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    for (int s = 0; s < SPLITS; ++s) {
        const int64_t ml_i = ((int64_t)s * B + b) * H + h;
        const float ms = M_IN[ml_i];
        const float ls = L_IN[ml_i];
        if (ms > -INFINITY && ls > 0.f) {
            const float w = __expf(ms - gmax);
            gl += ls * w;
            const float4 a = *reinterpret_cast<const float4*>(ACC + (ml_i * 512) + d0);
            c0 += a.x * w; c1 += a.y * w; c2 += a.z * w; c3 += a.w * w;
        }
    }
    const float inv_c = 1.0f / gl;
    c0 *= inv_c; c1 *= inv_c; c2 *= inv_c; c3 *= inv_c;

    // 2. Block attention over ks = 0 .. slot (<= 6 keys)
    const uint2 qa_r = *reinterpret_cast<const uint2*>(QA + (int64_t)b * sqa_b + (int64_t)h * sqa_h + d0);
    const float q0 = __uint_as_float(qa_r.x << 16), q1 = __uint_as_float(qa_r.x & 0xffff0000u);
    const float q2 = __uint_as_float(qa_r.y << 16), q3 = __uint_as_float(qa_r.y & 0xffff0000u);
    float qr0 = 0.f, qr1 = 0.f;
    if (warp == 0) {
        const __nv_bfloat16* qrp = QR + (int64_t)b * sqr_b + (int64_t)h * sqr_h + 2 * lane;
        qr0 = __bfloat162float(qrp[0]);
        qr1 = __bfloat162float(qrp[1]);
    }

    const int n_ks = slot + 1;
    for (int ks = 0; ks < n_ks; ++ks) {
        const __nv_bfloat16* kb = BLK + (int64_t)b * sblk_b + (int64_t)ks * sblk_s;
        const uint2 kn = *reinterpret_cast<const uint2*>(kb + d0);
        float dot = q0 * __uint_as_float(kn.x << 16) + q1 * __uint_as_float(kn.x & 0xffff0000u)
                  + q2 * __uint_as_float(kn.y << 16) + q3 * __uint_as_float(kn.y & 0xffff0000u);
        if (warp == 0) {
            dot += qr0 * __bfloat162float(kb[512 + 2 * lane]) + qr1 * __bfloat162float(kb[512 + 2 * lane + 1]);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if (lane == 0) s_dot[ks][warp] = dot;
    }
    __syncthreads();
    if (tid == 0) {
        float bmx = SINK_BLK[h];
        for (int ks = 0; ks < n_ks; ++ks) {
            const float d = s_dot[ks][0] + s_dot[ks][1] + s_dot[ks][2] + s_dot[ks][3];
            s_lg[ks] = d * scale + REL[(int64_t)h * srel_h + (slot - ks)];
            if (s_lg[ks] > bmx) bmx = s_lg[ks];
        }
        float denom = __expf(SINK_BLK[h] - bmx);
        for (int ks = 0; ks < n_ks; ++ks) {
            s_lg[ks] = __expf(s_lg[ks] - bmx);
            denom += s_lg[ks];
        }
        const float gate = tanhf(__bfloat162float(GLIN[(int64_t)b * sgl_b + h]) + GBIAS[(int64_t)h * sgb_h + slot]);
        const float gf = gate / denom;
        for (int ks = 0; ks < n_ks; ++ks) s_w[ks] = s_lg[ks] * gf;
    }
    __syncthreads();

    float v0 = c0, v1 = c1, v2 = c2, v3 = c3;
    for (int ks = 0; ks < n_ks; ++ks) {
        const float w = s_w[ks];
        const uint2 kn = *reinterpret_cast<const uint2*>(BLK + (int64_t)b * sblk_b + (int64_t)ks * sblk_s + d0);
        v0 += w * __uint_as_float(kn.x << 16);
        v1 += w * __uint_as_float(kn.x & 0xffff0000u);
        v2 += w * __uint_as_float(kn.y << 16);
        v3 += w * __uint_as_float(kn.y & 0xffff0000u);
    }

    if constexpr (FUSE_WHT) {
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(v0, v1);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(v2, v3);
        uint2 xr; xr.x = *reinterpret_cast<const uint32_t*>(&b01); xr.y = *reinterpret_cast<const uint32_t*>(&b23);
        const uint2 sr = *reinterpret_cast<const uint2*>(SUH + d0);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x), s23 = *reinterpret_cast<const __half2*>(&sr.y);
        float w0 = __uint_as_float(xr.x << 16) * __low2float(s01);
        float w1 = __uint_as_float(xr.x & 0xffff0000u) * __high2float(s01);
        float w2 = __uint_as_float(xr.y << 16) * __low2float(s23);
        float w3 = __uint_as_float(xr.y & 0xffff0000u) * __high2float(s23);
        wht128(w0, w1, w2, w3, lane);
        const __half2 o01 = __floats2half2_rn(w0 * RSQRT128, w1 * RSQRT128);
        const __half2 o23 = __floats2half2_rn(w2 * RSQRT128, w3 * RSQRT128);
        uint2 o; o.x = *reinterpret_cast<const uint32_t*>(&o01); o.y = *reinterpret_cast<const uint32_t*>(&o23);
        *reinterpret_cast<uint2*>(reinterpret_cast<__half*>(OUT) + ((int64_t)h * B + b) * 512 + d0) = o;
    } else {
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(v0, v1);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(v2, v3);
        uint2 o; o.x = *reinterpret_cast<const uint32_t*>(&b01); o.y = *reinterpret_cast<const uint32_t*>(&b23);
        *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(OUT) + ((int64_t)b * H + h) * 512 + d0) = o;
    }
}

} // namespace

// ------------------------------------------------------------------- Host entry points

void hy4_dfly_flash_mla(torch::Tensor qa, torch::Tensor qr, torch::Tensor own,
                        torch::Tensor lat_ptrs, torch::Tensor pq_ptrs, torch::Tensor pok_ptrs,
                        torch::Tensor lt, torch::Tensor caps, torch::Tensor sink,
                        c10::optional<torch::Tensor> suh, torch::Tensor out,
                        int64_t B, int64_t Q, int64_t n_ctx, double scale) {
    const at::cuda::OptionalCUDAGuard guard(qa.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int H = (int)qa.size(1);
    TORCH_CHECK(H == 32 && Q == 6 && (n_ctx % 32 == 0) && qa.size(0) == B * Q, "dfly_flash_mla shapes");
    constexpr int SPLITS = 8;  // B-invariant split count (64 CTAs at B=1, 512 at B=8 -> 0-bit B-invariance!)
    auto opts_f = qa.options().dtype(torch::kFloat);
    torch::Tensor p_acc = torch::empty({SPLITS, B * Q, H, 512}, opts_f);
    torch::Tensor p_m   = torch::empty({SPLITS, B * Q, H}, opts_f);
    torch::Tensor p_l   = torch::empty({SPLITS, B * Q, H}, opts_f);
    constexpr size_t smem = (size_t)(32 * 64 + 32 * 8) * 16 + (size_t)(2 * 32 * 32) * 4 + 1024;  // 46,080 B
    auto kern = hy4_dfly_flash_split_kernel<6, 4, true>;
    static bool attr_s6 = false;
    if (!attr_s6) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024);
        cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        attr_s6 = true;
    }
    hy4_launch_plain(kern, dim3(SPLITS, (int)B, H / 4), dim3(256), smem, st,
        (const __nv_bfloat16*)qa.data_ptr(), qa.stride(0), qa.stride(1),
        (const __nv_bfloat16*)qr.data_ptr(), qr.stride(0), qr.stride(1),
        (const __nv_bfloat16*)own.data_ptr(), own.stride(0), own.stride(1),
        (const int64_t*)lat_ptrs.data_ptr(), (const int64_t*)pq_ptrs.data_ptr(),
        (const int64_t*)pok_ptrs.data_ptr(), (const int64_t*)lt.data_ptr(), (const int64_t*)caps.data_ptr(),
        (float*)p_acc.data_ptr(), (float*)p_m.data_ptr(), (float*)p_l.data_ptr(),
        (int)B, H, (int)n_ctx, SPLITS, (float)scale);
    const bool fuse = suh.has_value() && suh->numel() == 512;
    const __half* suh_p = fuse ? (const __half*)suh->data_ptr() : nullptr;
    if (fuse) {
        hy4_launch_plain(hy4_dfly_flash_combine_kernel<true>, dim3((int)(B * Q), H), dim3(128), 0, st,
            (const float*)p_acc.data_ptr(), (const float*)p_m.data_ptr(), (const float*)p_l.data_ptr(),
            (const float*)sink.data_ptr(), suh_p, out.data_ptr(), (int)(B * Q), H, SPLITS);
    } else {
        hy4_launch_plain(hy4_dfly_flash_combine_kernel<false>, dim3((int)(B * Q), H), dim3(128), 0, st,
            (const float*)p_acc.data_ptr(), (const float*)p_m.data_ptr(), (const float*)p_l.data_ptr(),
            (const float*)sink.data_ptr(), suh_p, out.data_ptr(), (int)(B * Q), H, SPLITS);
    }
}

void hy4_dfly_hc_flash_mla(torch::Tensor qa, torch::Tensor qr,
                           torch::Tensor lat_ptrs, torch::Tensor pq_ptrs, torch::Tensor pok_ptrs,
                           torch::Tensor lt, torch::Tensor caps, torch::Tensor sink_ctx,
                           torch::Tensor blk, torch::Tensor rel, torch::Tensor sink_blk,
                           torch::Tensor glin, torch::Tensor gbias,
                           c10::optional<torch::Tensor> suh, torch::Tensor out,
                           int64_t B, int64_t n_ctx, int64_t slot, int64_t depth, double scale) {
    const at::cuda::OptionalCUDAGuard guard(qa.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int H = (int)qa.size(1);
    TORCH_CHECK(H == 32 && (n_ctx % 32 == 0) && qa.size(0) == B, "dfly_hc_flash_mla shapes");
    constexpr int SPLITS = 16;  // B-invariant split count (32 CTAs at B=1, 256 at B=8 -> 0-bit B-invariance!)
    auto opts_f = qa.options().dtype(torch::kFloat);
    torch::Tensor p_acc = torch::empty({SPLITS, B, H, 512}, opts_f);
    torch::Tensor p_m   = torch::empty({SPLITS, B, H}, opts_f);
    torch::Tensor p_l   = torch::empty({SPLITS, B, H}, opts_f);
    constexpr size_t smem = (size_t)(32 * 64 + 32 * 8) * 16 + (size_t)(2 * 32 * 32) * 4 + 1024;  // 46,080 B
    auto kern = hy4_dfly_flash_split_kernel<1, 16, false>;
    static bool attr_s1 = false;
    if (!attr_s1) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024);
        cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        attr_s1 = true;
    }
    hy4_launch_plain(kern, dim3(SPLITS, (int)B, H / 16), dim3(256), smem, st,
        (const __nv_bfloat16*)qa.data_ptr(), qa.stride(0), qa.stride(1),
        (const __nv_bfloat16*)qr.data_ptr(), qr.stride(0), qr.stride(1),
        (const __nv_bfloat16*)nullptr, 0, 0,
        (const int64_t*)lat_ptrs.data_ptr(), (const int64_t*)pq_ptrs.data_ptr(),
        (const int64_t*)pok_ptrs.data_ptr(), (const int64_t*)lt.data_ptr(), (const int64_t*)caps.data_ptr(),
        (float*)p_acc.data_ptr(), (float*)p_m.data_ptr(), (float*)p_l.data_ptr(),
        (int)B, H, (int)n_ctx, SPLITS, (float)scale);
    const bool fuse = suh.has_value() && suh->numel() == 512;
    const __half* suh_p = fuse ? (const __half*)suh->data_ptr() : nullptr;
    if (fuse) {
        hy4_launch_plain(hy4_dfly_hc_combine_blk_mix_kernel<true>, dim3((int)B, H), dim3(128), 0, st,
            (const float*)p_acc.data_ptr(), (const float*)p_m.data_ptr(), (const float*)p_l.data_ptr(),
            (const float*)sink_ctx.data_ptr(),
            (const __nv_bfloat16*)qa.data_ptr(), qa.stride(0), qa.stride(1),
            (const __nv_bfloat16*)qr.data_ptr(), qr.stride(0), qr.stride(1),
            (const __nv_bfloat16*)blk.data_ptr(), blk.stride(0), blk.stride(1),
            (const float*)rel.data_ptr(), rel.stride(0), (const float*)sink_blk.data_ptr(),
            (const __nv_bfloat16*)glin.data_ptr(), glin.stride(0),
            (const float*)gbias.data_ptr(), gbias.stride(0),
            suh_p, out.data_ptr(), (int)B, H, SPLITS, (int)slot, (int)depth, (float)scale);
    } else {
        hy4_launch_plain(hy4_dfly_hc_combine_blk_mix_kernel<false>, dim3((int)B, H), dim3(128), 0, st,
            (const float*)p_acc.data_ptr(), (const float*)p_m.data_ptr(), (const float*)p_l.data_ptr(),
            (const float*)sink_ctx.data_ptr(),
            (const __nv_bfloat16*)qa.data_ptr(), qa.stride(0), qa.stride(1),
            (const __nv_bfloat16*)qr.data_ptr(), qr.stride(0), qr.stride(1),
            (const __nv_bfloat16*)blk.data_ptr(), blk.stride(0), blk.stride(1),
            (const float*)rel.data_ptr(), rel.stride(0), (const float*)sink_blk.data_ptr(),
            (const __nv_bfloat16*)glin.data_ptr(), glin.stride(0),
            (const float*)gbias.data_ptr(), gbias.stride(0),
            suh_p, out.data_ptr(), (int)B, H, SPLITS, (int)slot, (int)depth, (float)scale);
    }
}
