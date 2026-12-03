
// ------------------------------------------------------------------- SPD-370: Hy4-flash SM121a Zero-Mat Decode Attention
// Exact mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (kWidth=2) indirect-gather score & PV kernels.
// Eliminates Kr [M, n, 576] materialization (828 / 1,656 / 3,312 MB R+W at M=6/12/24), 30L window torch.cat,
// and s_nope/s_rope/add/mul intermediates while keeping K_.softmax_sink untouched -> 0-bit diff.

__device__ __forceinline__ void zm_mma_bf16(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

struct ZMatSrc {
    const __nv_bfloat16* base;   // modes 0,1: [cap/Wn, C]
    const __nv_bfloat16* scr;    // all modes: [BLOCK/Rp, C]
    const int64_t* ptrs;         // modes 2,3: [max_lanes] device pointers
    const int64_t* lane;         // modes 2,3: [M]
    const int64_t* idx;          // mode 0,2: pq [M, n]; mode 1: wsrc [M, n]; mode 3: widx [M, n]
    const uint8_t* flag;         // mode 3: wfl [M, n]
    const int64_t* lt;           // mode 0: scalar [1]; mode 2: [M]
    const int64_t* anc;          // mode 0,2: [M, BLOCK]
    int64_t layer_off;           // modes 2,3: bf16 element offset into lane buffer
    int64_t cap;                 // mode 0,2: max committed row; mode 1: Wn
    int64_t scr_stride;          // scratch row stride in bf16
    int64_t anc_stride;          // anc row stride
    int64_t C;                   // row width (576)
    int n;                       // keys per row (512 or 2048)
    int block;                   // BLOCK (32)
};

template <int MODE>
__device__ __forceinline__ const __nv_bfloat16* zm_row_ptr(const ZMatSrc& s, int m, int j) {
    if constexpr (MODE == 1) {
        // 1-slot window: wsrc < Wn -> base[wsrc], else scr[wsrc - Wn]
        const int64_t ws = s.idx[(int64_t)m * s.n + j];
        if (ws >= s.cap) {
            return s.scr + (ws - s.cap) * s.scr_stride;
        }
        return s.base + ws * s.C;
    } else if constexpr (MODE == 0) {
        // 1-slot sparse: pq >= Lt -> scr[anc[m, clamp(pq - Lt, 0, block-1)]], else base[clamp(pq, 0, cap-1)]
        const int64_t pq = s.idx[(int64_t)m * s.n + j];
        const int64_t l = *s.lt;
        if (pq >= l) {
            int64_t off = pq - l;
            if (off < 0) off = 0;
            if (off >= s.block) off = s.block - 1;
            const int64_t row = s.anc[(int64_t)m * s.anc_stride + off];
            return s.scr + row * s.scr_stride;
        }
        int64_t row = pq;
        if (row < 0) row = 0;
        if (row >= s.cap) row = s.cap - 1;
        return s.base + row * s.C;
    } else if constexpr (MODE == 3) {
        // multi-slot window: wfl ? scr[widx] : lane_base[layer_off + widx * C]
        const int64_t idx_pos = (int64_t)m * s.n + j;
        const int64_t row = s.idx[idx_pos];
        if (s.flag[idx_pos] != 0) {
            return s.scr + row * s.scr_stride;
        }
        const int64_t ln = s.lane[m];
        const __nv_bfloat16* lbase = reinterpret_cast<const __nv_bfloat16*>(s.ptrs[ln]) + s.layer_off;
        return lbase + row * s.C;
    } else {
        // MODE == 2: multi-slot sparse
        const int64_t pq = s.idx[(int64_t)m * s.n + j];
        const int64_t l = s.lt[m];
        if (pq >= l) {
            int64_t off = pq - l;
            if (off < 0) off = 0;
            if (off >= s.block) off = s.block - 1;
            const int64_t row = s.anc[(int64_t)m * s.anc_stride + off];
            return s.scr + row * s.scr_stride;
        }
        int64_t row = pq;
        if (row < 0) row = 0;
        if (row >= s.cap) row = s.cap - 1;
        const int64_t ln = s.lane[m];
        const __nv_bfloat16* lbase = reinterpret_cast<const __nv_bfloat16*>(s.ptrs[ln]) + s.layer_off;
        return lbase + row * s.C;
    }
}

// Score kernel: qa [M, H, 512] bf16, qr [M, H, 64] bf16 -> s [M, H, n] fp32
// Grid: (n / 64, M), Block: 128 threads (4 warps).
// H=64: 4 warps x 16 heads x 64 keys (NT=8); H=32: 2 head-halves x 2 key-halves (NT=4).
template <int MODE, int H_DIM, bool SEP_PART>
__global__ void __launch_bounds__(128) hy4_zmat_score_kernel(
        const __nv_bfloat16* __restrict__ QA, int64_t sqa_m, int64_t sqa_h,
        const __nv_bfloat16* __restrict__ QR, int64_t sqr_m, int64_t sqr_h,
        ZMatSrc src, float* __restrict__ S_OUT, float scale) {
    constexpr int NT = (H_DIM == 64) ? 8 : 4;
    constexpr int K_STRIDE_U32 = 36;  // 72 bf16 = 144 B (16B aligned, avoids 32-bank conflicts)
    extern __shared__ uint32_t smem[];
    uint32_t* kbuf0 = smem;
    uint32_t* kbuf1 = smem + 64 * K_STRIDE_U32;
    const __nv_bfloat16** kptrs = reinterpret_cast<const __nv_bfloat16**>(smem + 2 * 64 * K_STRIDE_U32);

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int j0 = blockIdx.x * 64;
    const int m = blockIdx.y;

    if (tid < 64) {
        kptrs[tid] = zm_row_ptr<MODE>(src, m, j0 + tid);
    }
    __syncthreads();

    auto issue_k = [&](int k_off, uint32_t* dst_u32) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const int jj = idx >> 3;       // 0..63
            const int qq = idx & 7;        // 0..7 (each uint4 = 8 bf16)
            const uint4* s_ptr = reinterpret_cast<const uint4*>(kptrs[jj] + k_off) + qq;
            uint4* d_ptr = reinterpret_cast<uint4*>(dst_u32 + jj * K_STRIDE_U32) + qq;
            cp_async16(d_ptr, s_ptr);
        }
        cp_commit();
    };

    const int h_base = (H_DIM == 64) ? (warp * 16) : ((warp >> 1) * 16);
    const int j_base = (H_DIM == 64) ? 0 : ((warp & 1) * 32);

    float acc[NT][4];
#pragma unroll
    for (int jn = 0; jn < NT; ++jn)
        acc[jn][0] = acc[jn][1] = acc[jn][2] = acc[jn][3] = 0.f;

    // Issue k0 = 0
    issue_k(0, kbuf0);

    const __nv_bfloat16* qa_lo0 = QA + (int64_t)m * sqa_m + (int64_t)(h_base + g) * sqa_h;
    const __nv_bfloat16* qa_hi0 = QA + (int64_t)m * sqa_m + (int64_t)(h_base + g + 8) * sqa_h;

    // 8 blocks of BK=64 over R=512, then block 8 is K_rope (k_off=512)
    for (int bk = 0; bk < 8; ++bk) {
        uint32_t* cur = (bk & 1) ? kbuf1 : kbuf0;
        uint32_t* nxt = (bk & 1) ? kbuf0 : kbuf1;
        // Prefetch next block (bk+1 <= 8; bk==7 prefetches K_rope at k_off=512!)
        issue_k((bk + 1) * 64, nxt);
        cp_wait<1>();
        __syncthreads();

        float part[NT][4];
        if constexpr (SEP_PART) {
#pragma unroll
            for (int jn = 0; jn < NT; ++jn)
                part[jn][0] = part[jn][1] = part[jn][2] = part[jn][3] = 0.f;
        }

        const int k0 = bk * 64;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int kin = kt * 16;
            const uint32_t* alo = reinterpret_cast<const uint32_t*>(qa_lo0 + k0 + kin);
            const uint32_t* ahi = reinterpret_cast<const uint32_t*>(qa_hi0 + k0 + kin);
            const uint32_t a0 = alo[t];
            const uint32_t a1 = ahi[t];
            const uint32_t a2 = alo[t + 4];
            const uint32_t a3 = ahi[t + 4];
            const int k_u32 = kin >> 1;
#pragma unroll
            for (int jn = 0; jn < NT; ++jn) {
                const uint32_t* bk_p = cur + (j_base + jn * 8 + g) * K_STRIDE_U32 + k_u32;
                const uint32_t b0 = bk_p[t];
                const uint32_t b1 = bk_p[t + 4];
                if constexpr (SEP_PART) {
                    zm_mma_bf16(part[jn], a0, a1, a2, a3, b0, b1);
                } else {
                    zm_mma_bf16(acc[jn], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        if constexpr (SEP_PART) {
#pragma unroll
            for (int jn = 0; jn < NT; ++jn) {
                acc[jn][0] += part[jn][0];
                acc[jn][1] += part[jn][1];
                acc[jn][2] += part[jn][2];
                acc[jn][3] += part[jn][3];
            }
        }
        __syncthreads();
    }

    // K_rope already prefetched into kbuf0 (since bk=7 had nxt=kbuf0)
    cp_wait<0>();
    __syncthreads();
    {
        float acc_r[NT][4];
#pragma unroll
        for (int jn = 0; jn < NT; ++jn)
            acc_r[jn][0] = acc_r[jn][1] = acc_r[jn][2] = acc_r[jn][3] = 0.f;

        const __nv_bfloat16* qr_lo0 = QR + (int64_t)m * sqr_m + (int64_t)(h_base + g) * sqr_h;
        const __nv_bfloat16* qr_hi0 = QR + (int64_t)m * sqr_m + (int64_t)(h_base + g + 8) * sqr_h;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int kin = kt * 16;
            const uint32_t* alo = reinterpret_cast<const uint32_t*>(qr_lo0 + kin);
            const uint32_t* ahi = reinterpret_cast<const uint32_t*>(qr_hi0 + kin);
            const uint32_t a0 = alo[t];
            const uint32_t a1 = ahi[t];
            const uint32_t a2 = alo[t + 4];
            const uint32_t a3 = ahi[t + 4];
            const int k_u32 = kin >> 1;
#pragma unroll
            for (int jn = 0; jn < NT; ++jn) {
                const uint32_t* bk_p = kbuf0 + (j_base + jn * 8 + g) * K_STRIDE_U32 + k_u32;
                const uint32_t b0 = bk_p[t];
                const uint32_t b1 = bk_p[t + 4];
                zm_mma_bf16(acc_r[jn], a0, a1, a2, a3, b0, b1);
            }
        }

        // Write s[m, h, j] = (acc + acc_r) * scale
        float* s_lo = S_OUT + ((int64_t)m * H_DIM + (h_base + g)) * src.n + j0 + j_base + 2 * t;
        float* s_hi = S_OUT + ((int64_t)m * H_DIM + (h_base + g + 8)) * src.n + j0 + j_base + 2 * t;
#pragma unroll
        for (int jn = 0; jn < NT; ++jn) {
            const float2 lo_v = make_float2((acc[jn][0] + acc_r[jn][0]) * scale,
                                            (acc[jn][1] + acc_r[jn][1]) * scale);
            const float2 hi_v = make_float2((acc[jn][2] + acc_r[jn][2]) * scale,
                                            (acc[jn][3] + acc_r[jn][3]) * scale);
            *reinterpret_cast<float2*>(s_lo + jn * 8) = lo_v;
            *reinterpret_cast<float2*>(s_hi + jn * 8) = hi_v;
        }
    }
}

// PV kernel: p [M, H, n] bf16 -> mix [M, H, 512] bf16
// Grid: (16, H / 32, M), Block: 128 threads (4 warps).
// Each CTA computes 32 output dims x 32 heads for row m, looping k0 = 0..n-64 in BK=64 slices.
template <int MODE, int H_DIM, bool SEP_PART>
__global__ void __launch_bounds__(128) hy4_zmat_pv_kernel(
        const __nv_bfloat16* __restrict__ P,
        ZMatSrc src, __nv_bfloat16* __restrict__ MIX_OUT) {
    constexpr int D_STRIDE_U32 = 20;   // 40 bf16 = 80 B = 5 uint4 (16B aligned)
    constexpr int D_STRIDE_U16 = 40;
    extern __shared__ uint32_t smem[];
    uint32_t* kbuf0 = smem;
    uint32_t* kbuf1 = smem + 64 * D_STRIDE_U32;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int d0 = blockIdx.x * 32;
    const int hb = blockIdx.y * 32;
    const int m = blockIdx.z;

    const int j_a = tid >> 2;          // 0..31
    const int j_b = j_a + 32;          // 32..63
    const int q_u4 = tid & 3;          // 0..3 (each uint4 = 8 bf16 -> 32 bf16 total)

    auto issue_v = [&](int k0, uint32_t* dst_u32) {
        const __nv_bfloat16* pa = zm_row_ptr<MODE>(src, m, k0 + j_a) + d0;
        const __nv_bfloat16* pb = zm_row_ptr<MODE>(src, m, k0 + j_b) + d0;
        uint4* da = reinterpret_cast<uint4*>(dst_u32 + j_a * D_STRIDE_U32) + q_u4;
        uint4* db = reinterpret_cast<uint4*>(dst_u32 + j_b * D_STRIDE_U32) + q_u4;
        cp_async16(da, reinterpret_cast<const uint4*>(pa) + q_u4);
        cp_async16(db, reinterpret_cast<const uint4*>(pb) + q_u4);
        cp_commit();
    };

    const int w_h = warp >> 1;         // 0..1 (16 heads)
    const int w_d = warp & 1;          // 0..1 (16 dims = 2 x 8)
    const int h_base = hb + w_h * 16;
    const int d_base = w_d * 16;

    float acc[2][4];
    acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.f;
    acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.f;

    const int nbk = src.n / 64;
    issue_v(0, kbuf0);

    const __nv_bfloat16* p_lo0 = P + ((int64_t)m * H_DIM + (h_base + g)) * src.n;
    const __nv_bfloat16* p_hi0 = P + ((int64_t)m * H_DIM + (h_base + g + 8)) * src.n;

    for (int bk = 0; bk < nbk; ++bk) {
        uint32_t* cur = (bk & 1) ? kbuf1 : kbuf0;
        uint32_t* nxt = (bk & 1) ? kbuf0 : kbuf1;
        if (bk + 1 < nbk) {
            issue_v((bk + 1) * 64, nxt);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const uint16_t* cur16 = reinterpret_cast<const uint16_t*>(cur);
        float part[2][4];
        if constexpr (SEP_PART) {
            part[0][0] = part[0][1] = part[0][2] = part[0][3] = 0.f;
            part[1][0] = part[1][1] = part[1][2] = part[1][3] = 0.f;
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
            const int r0 = jin + 2 * t;
            const int r1 = r0 + 1;
            const int r2 = r0 + 8;
            const int r3 = r0 + 9;
#pragma unroll
            for (int dn = 0; dn < 2; ++dn) {
                const int col = d_base + dn * 8 + g;
                const uint32_t b0 = (uint32_t)cur16[r0 * D_STRIDE_U16 + col]
                                  | ((uint32_t)cur16[r1 * D_STRIDE_U16 + col] << 16);
                const uint32_t b1 = (uint32_t)cur16[r2 * D_STRIDE_U16 + col]
                                  | ((uint32_t)cur16[r3 * D_STRIDE_U16 + col] << 16);
                if constexpr (SEP_PART) {
                    zm_mma_bf16(part[dn], a0, a1, a2, a3, b0, b1);
                } else {
                    zm_mma_bf16(acc[dn], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        if constexpr (SEP_PART) {
            acc[0][0] += part[0][0]; acc[0][1] += part[0][1]; acc[0][2] += part[0][2]; acc[0][3] += part[0][3];
            acc[1][0] += part[1][0]; acc[1][1] += part[1][1]; acc[1][2] += part[1][2]; acc[1][3] += part[1][3];
        }
        __syncthreads();
    }

    __nv_bfloat16* o_lo = MIX_OUT + ((int64_t)m * H_DIM + (h_base + g)) * 512 + d0 + d_base + 2 * t;
    __nv_bfloat16* o_hi = MIX_OUT + ((int64_t)m * H_DIM + (h_base + g + 8)) * 512 + d0 + d_base + 2 * t;
#pragma unroll
    for (int dn = 0; dn < 2; ++dn) {
        *reinterpret_cast<__nv_bfloat162*>(o_lo + dn * 8) = __floats2bfloat162_rn(acc[dn][0], acc[dn][1]);
        *reinterpret_cast<__nv_bfloat162*>(o_hi + dn * 8) = __floats2bfloat162_rn(acc[dn][2], acc[dn][3]);
    }
}

static ZMatSrc make_zm_src(int mode, const torch::Tensor& base_or_ptrs, const torch::Tensor& scr,
                           const torch::Tensor& idx, const torch::Tensor& aux1, const torch::Tensor& aux2,
                           const torch::Tensor& lane, int64_t layer_off, int64_t cap, int64_t block) {
    ZMatSrc s{};
    s.scr = (const __nv_bfloat16*)scr.data_ptr();
    s.scr_stride = scr.stride(0);
    s.idx = (const int64_t*)idx.data_ptr();
    s.layer_off = layer_off;
    s.cap = cap;
    s.C = 576;
    s.n = (int)idx.size(1);
    s.block = (int)block;
    if (mode == 0 || mode == 1) {
        s.base = (const __nv_bfloat16*)base_or_ptrs.data_ptr();
    } else {
        s.ptrs = (const int64_t*)base_or_ptrs.data_ptr();
        s.lane = (const int64_t*)lane.data_ptr();
    }
    if (mode == 0 || mode == 2) {
        s.lt = (const int64_t*)aux1.data_ptr();
        s.anc = (const int64_t*)aux2.data_ptr();
        s.anc_stride = aux2.stride(0);
    } else if (mode == 3) {
        s.flag = (const uint8_t*)aux1.data_ptr();
    }
    return s;
}

template <bool SEP_PART>
static void zm_score_dispatch(int mode, int H, int M, int n,
                              const torch::Tensor& qa, const torch::Tensor& qr,
                              const ZMatSrc& src, torch::Tensor& s_out, float scale, cudaStream_t st) {
    constexpr size_t smem = (size_t)(2 * 64 * 36) * 4 + 64 * sizeof(void*);
    dim3 grid(n / 64, M);
    dim3 blk(128);
    const auto* qa_p = (const __nv_bfloat16*)qa.data_ptr();
    const auto* qr_p = (const __nv_bfloat16*)qr.data_ptr();
    auto* so_p = (float*)s_out.data_ptr();
    int64_t sqa_m = qa.stride(0), sqa_h = qa.stride(1), sqr_m = qr.stride(0), sqr_h = qr.stride(1);
    if (H == 64) {
        switch (mode) {
            case 0: hy4_launch_plain(hy4_zmat_score_kernel<0, 64, SEP_PART>, grid, blk, smem, st, qa_p, sqa_m, sqa_h, qr_p, sqr_m, sqr_h, src, so_p, scale); break;
            case 1: hy4_launch_plain(hy4_zmat_score_kernel<1, 64, SEP_PART>, grid, blk, smem, st, qa_p, sqa_m, sqa_h, qr_p, sqr_m, sqr_h, src, so_p, scale); break;
            case 2: hy4_launch_plain(hy4_zmat_score_kernel<2, 64, SEP_PART>, grid, blk, smem, st, qa_p, sqa_m, sqa_h, qr_p, sqr_m, sqr_h, src, so_p, scale); break;
            case 3: hy4_launch_plain(hy4_zmat_score_kernel<3, 64, SEP_PART>, grid, blk, smem, st, qa_p, sqa_m, sqa_h, qr_p, sqr_m, sqr_h, src, so_p, scale); break;
            default: TORCH_CHECK(false, "hy4_zmat_score mode");
        }
    } else if (H == 32) {
        switch (mode) {
            case 0: hy4_launch_plain(hy4_zmat_score_kernel<0, 32, SEP_PART>, grid, blk, smem, st, qa_p, sqa_m, sqa_h, qr_p, sqr_m, sqr_h, src, so_p, scale); break;
            case 1: hy4_launch_plain(hy4_zmat_score_kernel<1, 32, SEP_PART>, grid, blk, smem, st, qa_p, sqa_m, sqa_h, qr_p, sqr_m, sqr_h, src, so_p, scale); break;
            case 2: hy4_launch_plain(hy4_zmat_score_kernel<2, 32, SEP_PART>, grid, blk, smem, st, qa_p, sqa_m, sqa_h, qr_p, sqr_m, sqr_h, src, so_p, scale); break;
            case 3: hy4_launch_plain(hy4_zmat_score_kernel<3, 32, SEP_PART>, grid, blk, smem, st, qa_p, sqa_m, sqa_h, qr_p, sqr_m, sqr_h, src, so_p, scale); break;
            default: TORCH_CHECK(false, "hy4_zmat_score mode");
        }
    } else {
        TORCH_CHECK(false, "hy4_zmat_score: H must be 32 or 64");
    }
}

template <bool SEP_PART>
static void zm_pv_dispatch(int mode, int H, int M,
                           const torch::Tensor& p, const ZMatSrc& src,
                           torch::Tensor& mix_out, cudaStream_t st) {
    constexpr size_t smem = (size_t)(2 * 64 * 20) * 4;
    dim3 grid(16, H / 32, M);
    dim3 blk(128);
    const auto* p_p = (const __nv_bfloat16*)p.data_ptr();
    auto* mo_p = (__nv_bfloat16*)mix_out.data_ptr();
    if (H == 64) {
        switch (mode) {
            case 0: hy4_launch_plain(hy4_zmat_pv_kernel<0, 64, SEP_PART>, grid, blk, smem, st, p_p, src, mo_p); break;
            case 1: hy4_launch_plain(hy4_zmat_pv_kernel<1, 64, SEP_PART>, grid, blk, smem, st, p_p, src, mo_p); break;
            case 2: hy4_launch_plain(hy4_zmat_pv_kernel<2, 64, SEP_PART>, grid, blk, smem, st, p_p, src, mo_p); break;
            case 3: hy4_launch_plain(hy4_zmat_pv_kernel<3, 64, SEP_PART>, grid, blk, smem, st, p_p, src, mo_p); break;
            default: TORCH_CHECK(false, "hy4_zmat_pv mode");
        }
    } else if (H == 32) {
        switch (mode) {
            case 0: hy4_launch_plain(hy4_zmat_pv_kernel<0, 32, SEP_PART>, grid, blk, smem, st, p_p, src, mo_p); break;
            case 1: hy4_launch_plain(hy4_zmat_pv_kernel<1, 32, SEP_PART>, grid, blk, smem, st, p_p, src, mo_p); break;
            case 2: hy4_launch_plain(hy4_zmat_pv_kernel<2, 32, SEP_PART>, grid, blk, smem, st, p_p, src, mo_p); break;
            case 3: hy4_launch_plain(hy4_zmat_pv_kernel<3, 32, SEP_PART>, grid, blk, smem, st, p_p, src, mo_p); break;
            default: TORCH_CHECK(false, "hy4_zmat_pv mode");
        }
    } else {
        TORCH_CHECK(false, "hy4_zmat_pv: H must be 32 or 64");
    }
}

void hy4_zmat_score(torch::Tensor qa, torch::Tensor qr, torch::Tensor base_or_ptrs, torch::Tensor scr,
                    torch::Tensor idx, torch::Tensor aux1, torch::Tensor aux2, torch::Tensor lane,
                    torch::Tensor s_out, int64_t mode, int64_t layer_off, int64_t cap, int64_t block,
                    double scale, bool sep_part) {
    const at::cuda::OptionalCUDAGuard guard(qa.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)qa.size(0), H = (int)qa.size(1), n = (int)idx.size(1);
    TORCH_CHECK(!sep_part, "hy4_zmat_score: sep_part=true removed (sep_part=false is 0-bit diff on SM121a)");
    TORCH_CHECK(qa.dtype() == torch::kBFloat16 && qr.dtype() == torch::kBFloat16 && s_out.dtype() == torch::kFloat32, "dtypes");
    TORCH_CHECK(qa.size(2) == 512 && qr.size(2) == 64 && qa.stride(2) == 1 && qr.stride(2) == 1 && n % 64 == 0, "shapes");
    TORCH_CHECK(idx.is_contiguous() && s_out.is_contiguous(), "contiguous");
    if (M == 0 || n == 0) return;
    ZMatSrc src = make_zm_src((int)mode, base_or_ptrs, scr, idx, aux1, aux2, lane, layer_off, cap, block);
    zm_score_dispatch<false>((int)mode, H, M, n, qa, qr, src, s_out, (float)scale, st);
}

void hy4_zmat_pv(torch::Tensor p, torch::Tensor base_or_ptrs, torch::Tensor scr,
                 torch::Tensor idx, torch::Tensor aux1, torch::Tensor aux2, torch::Tensor lane,
                 torch::Tensor mix_out, int64_t mode, int64_t layer_off, int64_t cap, int64_t block,
                 bool sep_part) {
    const at::cuda::OptionalCUDAGuard guard(p.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)p.size(0), H = (int)p.size(1), n = (int)idx.size(1);
    TORCH_CHECK(!sep_part, "hy4_zmat_pv: sep_part=true removed (sep_part=false is 0-bit diff on SM121a)");
    TORCH_CHECK(p.dtype() == torch::kBFloat16 && mix_out.dtype() == torch::kBFloat16, "dtypes");
    TORCH_CHECK(p.is_contiguous() && idx.is_contiguous() && mix_out.is_contiguous() && n % 64 == 0 && mix_out.size(2) == 512, "shapes");
    if (M == 0 || n == 0) return;
    ZMatSrc src = make_zm_src((int)mode, base_or_ptrs, scr, idx, aux1, aux2, lane, layer_off, cap, block);
    zm_pv_dispatch<false>((int)mode, H, M, p, src, mix_out, st);
}

// ------------------------------------------------------------------- Fused Sparse Indexer Logits (Prefill & Decode)
// Eliminates [M, 16, G] fp32 sc materialization (up to 412 GB/chunk at 256k prefill and 16 GB/step at C8 256k decode),
// CUDACachingAllocator fragmentation on growing G, torch.cat, and masked_fill while preserving exact K_.mm (m16n8k16)
// and K_.wsum_relu (even/odd 8-head FMA + add) bit-for-bit parity (0-bit diff).

template <bool V4>
__device__ __forceinline__ float idx_wsum_relu16(const float* __restrict__ sc_col, int stride,
                                                 const float* __restrict__ w) {
    if constexpr (V4) {
        // Exact 2-half FMA order matching K_.wsum_relu when G % 16 == 0 (ld.global.v4.b32, 2 warps on axis=0):
        // even heads: (2, 0, 4, 6, 8, 10, 12, 14), odd heads: (3, 1, 5, 7, 9, 11, 13, 15), then even + odd.
        float se = __fmul_rn(fmaxf(sc_col[2 * stride], 0.f), w[2]);
        se = __fmaf_rn(fmaxf(sc_col[0 * stride], 0.f), w[0], se);
        se = __fmaf_rn(fmaxf(sc_col[4 * stride], 0.f), w[4], se);
        se = __fmaf_rn(fmaxf(sc_col[6 * stride], 0.f), w[6], se);
        se = __fmaf_rn(fmaxf(sc_col[8 * stride], 0.f), w[8], se);
        se = __fmaf_rn(fmaxf(sc_col[10 * stride], 0.f), w[10], se);
        se = __fmaf_rn(fmaxf(sc_col[12 * stride], 0.f), w[12], se);
        se = __fmaf_rn(fmaxf(sc_col[14 * stride], 0.f), w[14], se);

        float so = __fmul_rn(fmaxf(sc_col[3 * stride], 0.f), w[3]);
        so = __fmaf_rn(fmaxf(sc_col[1 * stride], 0.f), w[1], so);
        so = __fmaf_rn(fmaxf(sc_col[5 * stride], 0.f), w[5], so);
        so = __fmaf_rn(fmaxf(sc_col[7 * stride], 0.f), w[7], so);
        so = __fmaf_rn(fmaxf(sc_col[9 * stride], 0.f), w[9], so);
        so = __fmaf_rn(fmaxf(sc_col[11 * stride], 0.f), w[11], so);
        so = __fmaf_rn(fmaxf(sc_col[13 * stride], 0.f), w[13], so);
        so = __fmaf_rn(fmaxf(sc_col[15 * stride], 0.f), w[15], so);
        return __fadd_rn(se, so);
    } else {
        // Exact single-chain FMA order matching K_.wsum_relu when G % 16 != 0 (scalar ld.global.b32):
        // (1, 0, 2, 3, ..., 15).
        float acc = __fmul_rn(fmaxf(sc_col[1 * stride], 0.f), w[1]);
        acc = __fmaf_rn(fmaxf(sc_col[0 * stride], 0.f), w[0], acc);
#pragma unroll
        for (int h = 2; h < 16; ++h) {
            acc = __fmaf_rn(fmaxf(sc_col[h * stride], 0.f), w[h], acc);
        }
        return acc;
    }
}

// Prefill kernel: QI [T, 16, 128] bf16, GK [G, 128] bf16, WSC [T, 16] fp32, QG [T] int64 -> Z_OUT [T, G+1] fp32.
// Grid: (cdiv(T, 8), cdiv(G, 64)) so all row-blocks share GK tile in L2; Block: 256 threads (8 warps).
template <bool V4>
__global__ void __launch_bounds__(256) hy4_idx_logits_prefill_kernel(
        const __nv_bfloat16* __restrict__ QI,
        const __nv_bfloat16* __restrict__ GK,
        const float* __restrict__ WSC,
        const int64_t* __restrict__ QG,
        float* __restrict__ Z_OUT,
        int T, int G) {
    constexpr int GK_STRIDE_U32 = 68;   // 136 bf16 (16B aligned, bank-conflict free)
    constexpr int SC_STRIDE = 65;       // 65 floats (bank-conflict free)
    extern __shared__ uint32_t smem[];
    uint32_t* gk_smem = smem;           // 64 * 68 u32 = 17,408 B

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int m = blockIdx.x * 8 + warp;
    const int j0 = blockIdx.y * 64;

    // Cooperative load of GK[j0..j0+63, 0..127] (1024 uint4 loads across 256 threads = 4/thread)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 256;
        const int jj = idx >> 4;        // 0..63
        const int qq = idx & 15;        // 0..15 (each uint4 = 8 bf16 -> 128 bf16)
        uint4* dst = reinterpret_cast<uint4*>(gk_smem + jj * GK_STRIDE_U32) + qq;
        if (j0 + jj < G) {
            const uint4* src = reinterpret_cast<const uint4*>(GK + (int64_t)(j0 + jj) * 128) + qq;
            *dst = *src;
        } else {
            *dst = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    float acc[8][4];
    if (m < T) {
#pragma unroll
        for (int jn = 0; jn < 8; ++jn)
            acc[jn][0] = acc[jn][1] = acc[jn][2] = acc[jn][3] = 0.f;

        const __nv_bfloat16* qi_lo0 = QI + (int64_t)m * 2048 + (int64_t)g * 128;
        const __nv_bfloat16* qi_hi0 = QI + (int64_t)m * 2048 + (int64_t)(g + 8) * 128;

#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int kin = kt * 16;
            const uint32_t* alo = reinterpret_cast<const uint32_t*>(qi_lo0 + kin);
            const uint32_t* ahi = reinterpret_cast<const uint32_t*>(qi_hi0 + kin);
            const uint32_t a0 = alo[t];
            const uint32_t a1 = ahi[t];
            const uint32_t a2 = alo[t + 4];
            const uint32_t a3 = ahi[t + 4];
            const int k_u32 = kin >> 1;
#pragma unroll
            for (int jn = 0; jn < 8; ++jn) {
                const uint32_t* bk_p = gk_smem + (jn * 8 + g) * GK_STRIDE_U32 + k_u32;
                zm_mma_bf16(acc[jn], a0, a1, a2, a3, bk_p[t], bk_p[t + 4]);
            }
        }
    }
    __syncthreads();  // gk_smem is now dead; overlay sc_smem [8][16][65] fp32 (33,280 B)

    if (m < T) {
        float* sc_w = reinterpret_cast<float*>(smem) + warp * (16 * SC_STRIDE);
#pragma unroll
        for (int jn = 0; jn < 8; ++jn) {
            sc_w[g * SC_STRIDE + jn * 8 + 2 * t] = acc[jn][0];
            sc_w[g * SC_STRIDE + jn * 8 + 2 * t + 1] = acc[jn][1];
            sc_w[(g + 8) * SC_STRIDE + jn * 8 + 2 * t] = acc[jn][2];
            sc_w[(g + 8) * SC_STRIDE + jn * 8 + 2 * t + 1] = acc[jn][3];
        }
        __syncwarp();

        float w[16];
        const float* wp = WSC + (int64_t)m * 16;
#pragma unroll
        for (int h = 0; h < 16; ++h) w[h] = wp[h];

        const int64_t qg_m = QG[m];
        const int64_t out_stride = (int64_t)G + 1;
        float* z_row = Z_OUT + (int64_t)m * out_stride;

#pragma unroll
        for (int c_step = 0; c_step < 2; ++c_step) {
            const int j_col = lane + c_step * 32;
            const int g_idx = j0 + j_col;
            if (g_idx < G) {
                float v = idx_wsum_relu16<V4>(sc_w + j_col, SC_STRIDE, w);
                if ((int64_t)g_idx > qg_m) v = -INFINITY;
                else if ((int64_t)g_idx == qg_m) v = INFINITY;
                z_row[g_idx] = v;
            }
        }
        if (lane == 0 && j0 + 64 >= G) {
            z_row[G] = ((int64_t)G > qg_m) ? -INFINITY : (((int64_t)G == qg_m) ? INFINITY : 0.f);
        }
    }
}

// Decode kernel (single-lane & multi-lane): QI [M, 16, 128] bf16, GK (or GPTRS[lane_id] + layer_off) [gcap, 128] bf16,
// WSC [M, 16] fp32 -> LOGIT_OUT [M, out_stride] fp32 (writes cols 0..gcap-1).
// Cooperative 8-warp lane-grouped GK load: loads each lane's 64x128 GK tile ONCE and shares it across up to 8 rows
// of that lane (5-6x less DRAM traffic than per-row GK loads at C1/C4/C8), 100% CUDA-graph-safe.
template <bool MULTI, bool V4>
__global__ void __launch_bounds__(256) hy4_idx_logits_decode_kernel(
        const __nv_bfloat16* __restrict__ QI,
        const __nv_bfloat16* __restrict__ GK,
        const int64_t* __restrict__ GPTRS,
        const int64_t* __restrict__ LANE,
        int64_t layer_off,
        const float* __restrict__ WSC,
        float* __restrict__ LOGIT_OUT,
        int M, int gcap, int out_stride) {
    constexpr int GK_STRIDE_U32 = 68;
    constexpr int SC_STRIDE = 65;
    extern __shared__ uint32_t smem[];
    __shared__ int m_list[256];
    __shared__ int n_rows_s;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int j0 = blockIdx.y * 64;

    const __nv_bfloat16* gk_base;
    int n_rows;
    if constexpr (MULTI) {
        const int lane_id = blockIdx.x;
        if (tid == 0) {
            int n = 0;
            for (int m = 0; m < M; ++m) {
                if ((int)LANE[m] == lane_id) m_list[n++] = m;
            }
            n_rows_s = n;
        }
        __syncthreads();
        n_rows = n_rows_s;
        if (n_rows == 0) return;
        gk_base = reinterpret_cast<const __nv_bfloat16*>(GPTRS[lane_id]) + layer_off;
    } else {
        const int m_base = blockIdx.x * 8;
        n_rows = min(8, M - m_base);
        if (n_rows <= 0) return;
        gk_base = GK;
    }

    uint32_t* gk_smem = smem;  // 64 * 68 u32 = 17,408 B

    for (int r0 = 0; r0 < n_rows; r0 += 8) {
        // Cooperative load of GK[j0..j0+63, 0..127] ONCE across all 256 threads (4 uint4/thread)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 256;
            const int jj = idx >> 4;
            const int qq = idx & 15;
            uint4* dst = reinterpret_cast<uint4*>(gk_smem + jj * GK_STRIDE_U32) + qq;
            if (j0 + jj < gcap) {
                const uint4* src = reinterpret_cast<const uint4*>(gk_base + (int64_t)(j0 + jj) * 128) + qq;
                *dst = *src;
            } else {
                *dst = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        const bool active = (r0 + warp < n_rows);
        const int m = active ? (MULTI ? m_list[r0 + warp] : (blockIdx.x * 8 + warp)) : 0;

        float acc[8][4];
        if (active) {
#pragma unroll
            for (int jn = 0; jn < 8; ++jn)
                acc[jn][0] = acc[jn][1] = acc[jn][2] = acc[jn][3] = 0.f;

            const __nv_bfloat16* qi_lo0 = QI + (int64_t)m * 2048 + (int64_t)g * 128;
            const __nv_bfloat16* qi_hi0 = QI + (int64_t)m * 2048 + (int64_t)(g + 8) * 128;

#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const int kin = kt * 16;
                const uint32_t* alo = reinterpret_cast<const uint32_t*>(qi_lo0 + kin);
                const uint32_t* ahi = reinterpret_cast<const uint32_t*>(qi_hi0 + kin);
                const uint32_t a0 = alo[t];
                const uint32_t a1 = ahi[t];
                const uint32_t a2 = alo[t + 4];
                const uint32_t a3 = ahi[t + 4];
                const int k_u32 = kin >> 1;
#pragma unroll
                for (int jn = 0; jn < 8; ++jn) {
                    const uint32_t* bk_p = gk_smem + (jn * 8 + g) * GK_STRIDE_U32 + k_u32;
                    zm_mma_bf16(acc[jn], a0, a1, a2, a3, bk_p[t], bk_p[t + 4]);
                }
            }
        }
        __syncthreads();  // gk_smem dead; overlay sc_smem [8][16][65] fp32 (33,280 B)

        if (active) {
            float* sc_w = reinterpret_cast<float*>(smem) + warp * (16 * SC_STRIDE);
#pragma unroll
            for (int jn = 0; jn < 8; ++jn) {
                sc_w[g * SC_STRIDE + jn * 8 + 2 * t] = acc[jn][0];
                sc_w[g * SC_STRIDE + jn * 8 + 2 * t + 1] = acc[jn][1];
                sc_w[(g + 8) * SC_STRIDE + jn * 8 + 2 * t] = acc[jn][2];
                sc_w[(g + 8) * SC_STRIDE + jn * 8 + 2 * t + 1] = acc[jn][3];
            }
            __syncwarp();

            float w[16];
            const float* wp = WSC + (int64_t)m * 16;
#pragma unroll
            for (int h = 0; h < 16; ++h) w[h] = wp[h];

            float* out_row = LOGIT_OUT + (int64_t)m * out_stride;
#pragma unroll
            for (int c_step = 0; c_step < 2; ++c_step) {
                const int j_col = lane + c_step * 32;
                const int g_idx = j0 + j_col;
                if (g_idx < gcap) {
                    out_row[g_idx] = idx_wsum_relu16<V4>(sc_w + j_col, SC_STRIDE, w);
                }
            }
        }
        if (r0 + 8 < n_rows) __syncthreads();
    }
}

void hy4_idx_logits_prefill(torch::Tensor qi, torch::Tensor gk, torch::Tensor wsc,
                            torch::Tensor qg, torch::Tensor z_out) {
    const at::cuda::OptionalCUDAGuard guard(qi.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int T = (int)qi.size(0);
    const int G = (int)gk.size(0);
    TORCH_CHECK(qi.dtype() == torch::kBFloat16 && gk.dtype() == torch::kBFloat16, "dtypes");
    TORCH_CHECK(wsc.dtype() == torch::kFloat32 && qg.dtype() == torch::kInt64 && z_out.dtype() == torch::kFloat32, "dtypes");
    TORCH_CHECK(qi.is_contiguous() && gk.is_contiguous() && wsc.is_contiguous() && qg.is_contiguous() && z_out.is_contiguous(), "contiguous");
    TORCH_CHECK(qi.size(1) == 16 && qi.size(2) == 128 && gk.size(1) == 128 && z_out.size(0) == T && z_out.size(1) == G + 1, "shapes");
    if (T == 0 || G == 0) return;
    const dim3 grid((T + 7) / 8, (G + 63) / 64);
    const dim3 blk(256);
    const size_t smem = 8 * 16 * 65 * sizeof(float);  // 33,280 B (> 17,408 B gk_smem)
    if ((G & 15) == 0) {
        hy4_launch_plain(hy4_idx_logits_prefill_kernel<true>, grid, blk, smem, st,
                         (const __nv_bfloat16*)qi.data_ptr(), (const __nv_bfloat16*)gk.data_ptr(),
                         (const float*)wsc.data_ptr(), (const int64_t*)qg.data_ptr(),
                         (float*)z_out.data_ptr(), T, G);
    } else {
        hy4_launch_plain(hy4_idx_logits_prefill_kernel<false>, grid, blk, smem, st,
                         (const __nv_bfloat16*)qi.data_ptr(), (const __nv_bfloat16*)gk.data_ptr(),
                         (const float*)wsc.data_ptr(), (const int64_t*)qg.data_ptr(),
                         (float*)z_out.data_ptr(), T, G);
    }
}

void hy4_idx_logits_decode(torch::Tensor qi, torch::Tensor gk_or_ptrs, torch::Tensor lane,
                           int64_t layer_off, torch::Tensor wsc, torch::Tensor logit_out,
                           int64_t gcap, bool multi) {
    const at::cuda::OptionalCUDAGuard guard(qi.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)qi.size(0);
    const int out_stride = (int)logit_out.size(1);
    TORCH_CHECK(qi.dtype() == torch::kBFloat16 && wsc.dtype() == torch::kFloat32 && logit_out.dtype() == torch::kFloat32, "dtypes");
    TORCH_CHECK(qi.is_contiguous() && wsc.is_contiguous() && logit_out.is_contiguous(), "contiguous");
    TORCH_CHECK(qi.size(1) == 16 && qi.size(2) == 128 && gcap <= out_stride, "shapes");
    if (M == 0 || gcap == 0) return;
    const dim3 blk(256);
    const size_t smem = 8 * 16 * 65 * sizeof(float);  // 33,280 B (> 17,408 B gk_smem)
    const bool v4 = ((out_stride & 15) == 0);
    if (multi) {
        TORCH_CHECK(M <= 256, "multi M <= 256");
        const int num_lanes = (int)gk_or_ptrs.size(0);
        if (num_lanes == 0) return;
        const dim3 grid(num_lanes, ((int)gcap + 63) / 64);
        if (v4) {
            hy4_launch_plain(hy4_idx_logits_decode_kernel<true, true>, grid, blk, smem, st,
                             (const __nv_bfloat16*)qi.data_ptr(), (const __nv_bfloat16*)nullptr,
                             (const int64_t*)gk_or_ptrs.data_ptr(), (const int64_t*)lane.data_ptr(),
                             layer_off, (const float*)wsc.data_ptr(), (float*)logit_out.data_ptr(),
                             M, (int)gcap, out_stride);
        } else {
            hy4_launch_plain(hy4_idx_logits_decode_kernel<true, false>, grid, blk, smem, st,
                             (const __nv_bfloat16*)qi.data_ptr(), (const __nv_bfloat16*)nullptr,
                             (const int64_t*)gk_or_ptrs.data_ptr(), (const int64_t*)lane.data_ptr(),
                             layer_off, (const float*)wsc.data_ptr(), (float*)logit_out.data_ptr(),
                             M, (int)gcap, out_stride);
        }
    } else {
        TORCH_CHECK(gk_or_ptrs.dtype() == torch::kBFloat16 && gk_or_ptrs.is_contiguous() && gk_or_ptrs.size(1) == 128, "gk");
        const dim3 grid((M + 7) / 8, ((int)gcap + 63) / 64);
        if (v4) {
            hy4_launch_plain(hy4_idx_logits_decode_kernel<false, true>, grid, blk, smem, st,
                             (const __nv_bfloat16*)qi.data_ptr(), (const __nv_bfloat16*)gk_or_ptrs.data_ptr(),
                             (const int64_t*)nullptr, (const int64_t*)nullptr,
                             0, (const float*)wsc.data_ptr(), (float*)logit_out.data_ptr(),
                             M, (int)gcap, out_stride);
        } else {
            hy4_launch_plain(hy4_idx_logits_decode_kernel<false, false>, grid, blk, smem, st,
                             (const __nv_bfloat16*)qi.data_ptr(), (const __nv_bfloat16*)gk_or_ptrs.data_ptr(),
                             (const int64_t*)nullptr, (const int64_t*)nullptr,
                             0, (const float*)wsc.data_ptr(), (float*)logit_out.data_ptr(),
                             M, (int)gcap, out_stride);
        }
    }
}

// ------------------------------------------------------------------- Wide multi-row EXL3 dense (MT=1/2/3, WARPS=4/8, WN=4, physical folding)
// Decodes each 16x16 trellis tile ONCE across up to 16*MT rows with physical cluster folding:
// logical (S, W=4) with even S >= 2 folds to physical (S_phys=S/2, W_phys=8) (identical S*W contiguous K-slices
// reduced strictly left-to-right -> 0-bit diff vs `FK.dense` & `dense_rows_kernel`).
// For (S_phys=1, W_phys=4, MT>=2), WN=4 x WK=4 (16 warps, NTW=2) cuts acc regs 4x (192->48) for 16 warps/SM & high wave util.
template <int KB, int ST, int WARPS, int MT>
__global__ void __launch_bounds__(32 * WARPS) hy4_dense_rows_wide_kernel(const __half* __restrict__ XH,
        const uint32_t* __restrict__ T, int ldt, const __half* __restrict__ SVH,
        void* __restrict__ Yv, int ldy, int M, int Kin, int N, int b1, int b2, int S, bool of32) {
    extern __shared__ uint32_t smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    constexpr int MSTEP = 16 * MT;
    const int MG = (M + MSTEP - 1) / MSTEP;
    const int rank = blockIdx.x % S, t2 = blockIdx.x / S;
    const int grp = t2 % MG, cb = t2 / MG;
    const int member = (cb >= b1) + (cb >= b2);
    const int KT = Kin / 16, per_r = KT / S;
    const int ka = rank * per_r, kb = ka + per_r;
    const int r_base = grp * MSTEP;
    const int Rtot = min(MSTEP, M - r_base);
    RowGemm<KB, ST, WARPS> rg(T, ldt, cb, ka, kb, smem);
    rg.issue_first();
    pdl_wait();
    pdl_trigger();
    const uint32_t* xh_u32 = reinterpret_cast<const uint32_t*>(XH + ((size_t)member * M + r_base) * Kin);
    const size_t xh_rs = (size_t)(Kin >> 1);
    int d35_i0 = 0, d35_i1 = 0, d35_i2 = 0, d35_o0 = 0;
    if constexpr (KB == 35) hy4_dq35_init(lane, d35_i0, d35_i1, d35_i2, d35_o0);
    bool lo[MT], hi[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        lo[mt] = (mt * 16 + g) < Rtot;
        hi[mt] = (mt * 16 + g + 8) < Rtot;
    }
    float acc[MT][8][2][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[mt][j][h][c] = 0.f;
    for (int kt = rg.k0; kt < rg.k1; ++kt) {
        const int i = kt - rg.k0;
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
        rg.issue(kt + ST - 1, (i + ST - 1) % ST);
        cp_wait<ST - 1>();
        __syncwarp();
        const uint32_t* buf = rg.stage + (i % ST) * rg.SW;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            FragB f0, f1;
            if constexpr (KB == 35) dq8_frac35_fast(buf + j * rg.TW, d35_i0, d35_i1, d35_i2, d35_o0, f0, f1);
            else dq_tile<KB>(buf + j * rg.TW, lane * 8, f0, f1);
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
    float* red = reinterpret_cast<float*>(smem);
    cg::cluster_group cluster = cg::this_cluster();
    const int c = 4 * lane, n = cb * 128 + 4 * lane;
    const uint2 sv = *reinterpret_cast<const uint2*>(SVH + n);
    const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r0 = r_base + mt * 16;
        const int R = min(16, M - r0);
        if (R > 0) {
            if (mt > 0) {
                if (S > 1) cluster.sync();
                else __syncthreads();
            }
            const bool mlo = g < R, mhi = g + 8 < R;
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = j * 16 + h * 8 + 2 * t;
                    if (mlo) {
                        red[((size_t)warp * R + g) * 128 + col] = acc[mt][j][h][0];
                        red[((size_t)warp * R + g) * 128 + col + 1] = acc[mt][j][h][1];
                    }
                    if (mhi) {
                        red[((size_t)warp * R + g + 8) * 128 + col] = acc[mt][j][h][2];
                        red[((size_t)warp * R + g + 8) * 128 + col + 1] = acc[mt][j][h][3];
                    }
                }
            __syncthreads();
            if (S > 1) cluster.sync();
            for (int r = rank * WARPS + warp; r < R; r += S * WARPS) {
                float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
                for (int q = 0; q < S; ++q) {
                    const float* rr = S == 1 ? red : cluster.map_shared_rank(red, q);
                    float4 p[WARPS];
#pragma unroll
                    for (int w = 0; w < WARPS; ++w) p[w] = *reinterpret_cast<const float4*>(rr + ((size_t)w * R + r) * 128 + c);
#pragma unroll
                    for (int w = 0; w < WARPS; ++w) {
                        if (q == 0 && w == 0) { v0 = p[w].x; v1 = p[w].y; v2 = p[w].z; v3 = p[w].w; }
                        else { v0 += p[w].x; v1 += p[w].y; v2 += p[w].z; v3 += p[w].w; }
                    }
                }
                wht128(v0, v1, v2, v3, lane);
                v0 = v0 * RSQRT128 * __low2float(s01);  v1 = v1 * RSQRT128 * __high2float(s01);
                v2 = v2 * RSQRT128 * __low2float(s23);  v3 = v3 * RSQRT128 * __high2float(s23);
                const size_t m = (size_t)(r0 + r);
                if (of32) {
                    *reinterpret_cast<float4*>(reinterpret_cast<float*>(Yv) + m * ldy + n) = make_float4(v0, v1, v2, v3);
                } else {
                    __nv_bfloat162 o01 = __floats2bfloat162_rn(v0, v1), o23 = __floats2bfloat162_rn(v2, v3);
                    uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
                    *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(Yv) + m * ldy + n) = o;
                }
            }
        }
    }
    if (S > 1) cluster.sync();
}

// WN=4 x WK=4 (16 warps = 512 threads, NTW=2 tiles/warp) for S_phys=1, W_phys=4, MT=2/3:
// cuts accumulator regs 4x (192->48) for 16 warps/SM, zero spills, and 1-CTA/SM wave efficiency (97.9% on win_attn).
template <int KB, int ST, int MT>
__global__ void __launch_bounds__(512) hy4_dense_rows_wide_wn4_kernel(const __half* __restrict__ XH,
        const uint32_t* __restrict__ T, int ldt, const __half* __restrict__ SVH,
        void* __restrict__ Yv, int ldy, int M, int Kin, int N, int b1, int b2, bool of32) {
    extern __shared__ uint32_t smem[];
    constexpr int TW = tile_u32(KB), SW = 2 * TW;
    constexpr int MSTEP = 16 * MT;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int wn = warp >> 2, wk = warp & 3;
    const int g = lane >> 2, t = lane & 3;
    const int MG = (M + MSTEP - 1) / MSTEP;
    const int grp = (int)blockIdx.x % MG, cb = (int)blockIdx.x / MG;
    const int member = (cb >= b1) + (cb >= b2);
    const int KT = Kin / 16, per_w = KT / 4;
    const int k0 = wk * per_w, k1 = k0 + per_w;
    const int nt0 = cb * 8 + wn * 2;
    const int r_base = grp * MSTEP;
    const int Rtot = min(MSTEP, M - r_base);
    uint32_t* stage = smem + (size_t)warp * ST * SW;
    auto issue = [&](int kt, int buf) {
        if (kt < k1) {
            const uint4* src = reinterpret_cast<const uint4*>(T + ((size_t)kt * ldt + nt0) * TW);
            uint4* dst = reinterpret_cast<uint4*>(stage + buf * SW);
            if (lane < SW / 4) cp_async16(dst + lane, src + lane);
        }
        cp_commit();
    };
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) issue(k0 + s, s);
    pdl_wait();
    pdl_trigger();
    const uint32_t* xh_u32 = reinterpret_cast<const uint32_t*>(XH + ((size_t)member * M + r_base) * Kin);
    const size_t xh_rs = (size_t)(Kin >> 1);
    int d35_i0 = 0, d35_i1 = 0, d35_i2 = 0, d35_o0 = 0;
    if constexpr (KB == 35) hy4_dq35_init(lane, d35_i0, d35_i1, d35_i2, d35_o0);
    bool lo[MT], hi[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        lo[mt] = (mt * 16 + g) < Rtot;
        hi[mt] = (mt * 16 + g + 8) < Rtot;
    }
    float acc[MT][2][2][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[mt][j][h][c] = 0.f;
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
        for (int j = 0; j < 2; ++j) {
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
    float* red = reinterpret_cast<float*>(smem);
    const int c = 4 * lane, n = cb * 128 + 4 * lane;
    const uint2 sv = *reinterpret_cast<const uint2*>(SVH + n);
    const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r0 = r_base + mt * 16;
        const int R = min(16, M - r0);
        if (R > 0) {
            if (mt > 0) __syncthreads();
            const bool mlo = g < R, mhi = g + 8 < R;
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = wn * 32 + j * 16 + h * 8 + 2 * t;
                    if (mlo) {
                        red[((size_t)wk * R + g) * 128 + col] = acc[mt][j][h][0];
                        red[((size_t)wk * R + g) * 128 + col + 1] = acc[mt][j][h][1];
                    }
                    if (mhi) {
                        red[((size_t)wk * R + g + 8) * 128 + col] = acc[mt][j][h][2];
                        red[((size_t)wk * R + g + 8) * 128 + col + 1] = acc[mt][j][h][3];
                    }
                }
            __syncthreads();
            if (warp < R) {
                const int r = warp;
                const float4 p0 = *reinterpret_cast<const float4*>(red + ((size_t)0 * R + r) * 128 + c);
                const float4 p1 = *reinterpret_cast<const float4*>(red + ((size_t)1 * R + r) * 128 + c);
                const float4 p2 = *reinterpret_cast<const float4*>(red + ((size_t)2 * R + r) * 128 + c);
                const float4 p3 = *reinterpret_cast<const float4*>(red + ((size_t)3 * R + r) * 128 + c);
                float v0 = ((p0.x + p1.x) + p2.x) + p3.x;
                float v1 = ((p0.y + p1.y) + p2.y) + p3.y;
                float v2 = ((p0.z + p1.z) + p2.z) + p3.z;
                float v3 = ((p0.w + p1.w) + p2.w) + p3.w;
                wht128(v0, v1, v2, v3, lane);
                v0 = v0 * RSQRT128 * __low2float(s01);  v1 = v1 * RSQRT128 * __high2float(s01);
                v2 = v2 * RSQRT128 * __low2float(s23);  v3 = v3 * RSQRT128 * __high2float(s23);
                const size_t m = (size_t)(r0 + r);
                if (of32) {
                    *reinterpret_cast<float4*>(reinterpret_cast<float*>(Yv) + m * ldy + n) = make_float4(v0, v1, v2, v3);
                } else {
                    __nv_bfloat162 o01 = __floats2bfloat162_rn(v0, v1), o23 = __floats2bfloat162_rn(v2, v3);
                    uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
                    *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(Yv) + m * ldy + n) = o;
                }
            }
        }
    }
}

// M=1 fused rot_in + physical cluster folding + dq8_frac35_fast (exact 0-bit diff with `dense_body`).
template <int KB, int ST, int WARPS>
__global__ void __launch_bounds__(32 * WARPS) hy4_dense_m1_folded_kernel(const __nv_bfloat16* __restrict__ X, int ldx,
        const uint32_t* __restrict__ T, int ldt, const __half* __restrict__ SUH, const __half* __restrict__ SVH,
        void* __restrict__ Yv, int ldy, int Kin, int N, int b1, int b2, int S, bool of32) {
    extern __shared__ uint32_t smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int rank = blockIdx.x % S, cb = blockIdx.x / S;
    const int member = (cb >= b1) + (cb >= b2);
    const int KT = Kin / 16, per_r = KT / S;
    const int ka = rank * per_r, kb = ka + per_r;
    __half* xh = reinterpret_cast<__half*>(smem);
    float* red = reinterpret_cast<float*>(smem + per_r * 8);
    RowGemm<KB, ST, WARPS> rg(T, ldt, cb, ka, kb, smem + per_r * 8 + WARPS * 128);
    rg.issue_first();
    pdl_wait();
    pdl_trigger();
    const __half* suh = SUH + (size_t)member * Kin;
    for (int blk = ka / 8 + warp; blk < kb / 8; blk += WARPS) {
        const int k = blk * 128 + 4 * lane;
        const uint2 xr = *reinterpret_cast<const uint2*>(X + k);
        const uint2 sr = *reinterpret_cast<const uint2*>(suh + k);
        float v0 = __uint_as_float(xr.x << 16), v1 = __uint_as_float(xr.x & 0xffff0000u);
        float v2 = __uint_as_float(xr.y << 16), v3 = __uint_as_float(xr.y & 0xffff0000u);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x), s23 = *reinterpret_cast<const __half2*>(&sr.y);
        v0 *= __low2float(s01); v1 *= __high2float(s01); v2 *= __low2float(s23); v3 *= __high2float(s23);
        wht128(v0, v1, v2, v3, lane);
        __half2 o01 = __floats2half2_rn(v0 * RSQRT128, v1 * RSQRT128);
        __half2 o23 = __floats2half2_rn(v2 * RSQRT128, v3 * RSQRT128);
        uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
        *reinterpret_cast<uint2*>(xh + (k - ka * 16)) = o;
    }
    __syncthreads();
    int d35_i0 = 0, d35_i1 = 0, d35_i2 = 0, d35_o0 = 0;
    if constexpr (KB == 35) hy4_dq35_init(lane, d35_i0, d35_i1, d35_i2, d35_o0);
    float acc[8][2][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[j][h][c] = 0.f;
    const __half* xh_base = xh - ka * 16;
    for (int kt = rg.k0; kt < rg.k1; ++kt) {
        const int i = kt - rg.k0;
        rg.issue(kt + ST - 1, (i + ST - 1) % ST);
        cp_wait<ST - 1>();
        __syncwarp();
        const uint32_t* buf = rg.stage + (i % ST) * rg.SW;
        const uint32_t* xw = reinterpret_cast<const uint32_t*>(xh_base + kt * 16);
        const uint32_t a0 = g == 0 ? xw[t] : 0u, a2 = g == 0 ? xw[t + 4] : 0u;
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
    if (g == 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = j * 16 + h * 8 + 2 * t;
                red[warp * 128 + col] = acc[j][h][0];
                red[warp * 128 + col + 1] = acc[j][h][1];
            }
    }
    __syncthreads();
    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
    if (S > 1) {
        cg::cluster_group cluster = cg::this_cluster();
        cluster.sync();
        if (rank == 0 && warp == 0) {
            const int c = 4 * lane;
            for (int r = 0; r < S; ++r) {
                const float* rr = r == 0 ? red : cluster.map_shared_rank(red, r);
#pragma unroll
                for (int w = 0; w < WARPS; ++w) {
                    if (r == 0 && w == 0) { v0 = rr[c]; v1 = rr[c + 1]; v2 = rr[c + 2]; v3 = rr[c + 3]; }
                    else { v0 += rr[w * 128 + c]; v1 += rr[w * 128 + c + 1]; v2 += rr[w * 128 + c + 2]; v3 += rr[w * 128 + c + 3]; }
                }
            }
            wht128(v0, v1, v2, v3, lane);
        }
        cluster.sync();
        if (rank != 0) return;
    } else if (warp == 0) {
        red_rot<WARPS>(red, lane, v0, v1, v2, v3);
    }
    if (warp == 0) {
        const int n = cb * 128 + 4 * lane;
        const uint2 sv = *reinterpret_cast<const uint2*>(SVH + n);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
        v0 = v0 * RSQRT128 * __low2float(s01);  v1 = v1 * RSQRT128 * __high2float(s01);
        v2 = v2 * RSQRT128 * __low2float(s23);  v3 = v3 * RSQRT128 * __high2float(s23);
        if (of32) {
            *reinterpret_cast<float4*>(reinterpret_cast<float*>(Yv) + n) = make_float4(v0, v1, v2, v3);
        } else {
            __nv_bfloat162 o01 = __floats2bfloat162_rn(v0, v1), o23 = __floats2bfloat162_rn(v2, v3);
            uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
            *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(Yv) + n) = o;
        }
    }
}

template <int KB, int ST, int WARPS, int MT>
static void hy4_dense_rows_wide_launch(const torch::Tensor& xh, const torch::Tensor& t, const torch::Tensor& svh,
                                       torch::Tensor& y, int M, int Kin, int N, int b1, int b2, int S, bool of32,
                                       cudaStream_t st) {
    constexpr int SW = 8 * tile_u32(KB);
    constexpr int MSTEP = 16 * MT;
    const size_t smem = std::max((size_t)WARPS * ST * SW * 4, (size_t)WARPS * std::min(16, M) * 128 * 4);
    auto kern = hy4_dense_rows_wide_kernel<KB, ST, WARPS, MT>;
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        attr = true;
    }
    const int MG = (M + MSTEP - 1) / MSTEP;
    launch_cluster(kern, dim3((N / 128) * MG * S), dim3(32 * WARPS), smem, S, st,
        (const __half*)xh.data_ptr(), (const uint32_t*)t.data_ptr(), (int)(t.stride(0) / t.stride(1)),
        (const __half*)svh.data_ptr(), (void*)y.data_ptr(), (int)y.stride(0), M, Kin, N, b1, b2, S, of32);
}

template <int KB, int ST, int MT>
static void hy4_dense_rows_wide_wn4_launch(const torch::Tensor& xh, const torch::Tensor& t, const torch::Tensor& svh,
                                           torch::Tensor& y, int M, int Kin, int N, int b1, int b2, bool of32,
                                           cudaStream_t st) {
    constexpr int SW = 2 * tile_u32(KB);
    constexpr int MSTEP = 16 * MT;
    const size_t smem = std::max((size_t)16 * ST * SW * 4, (size_t)4 * std::min(16, M) * 128 * 4);
    auto kern = hy4_dense_rows_wide_wn4_kernel<KB, ST, MT>;
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        attr = true;
    }
    const int MG = (M + MSTEP - 1) / MSTEP;
    launch(kern, dim3((N / 128) * MG), dim3(512), smem, st,
        (const __half*)xh.data_ptr(), (const uint32_t*)t.data_ptr(), (int)(t.stride(0) / t.stride(1)),
        (const __half*)svh.data_ptr(), (void*)y.data_ptr(), (int)y.stride(0), M, Kin, N, b1, b2, of32);
}

template <int KB>
static void hy4_dense_wide_dispatch(const torch::Tensor& xh, const torch::Tensor& t, const torch::Tensor& svh,
                                    torch::Tensor& y, int M, int Kin, int N, int b1, int b2,
                                    int S_phys, int W_phys, int mt, bool of32, cudaStream_t st) {
    if (S_phys == 1 && W_phys == 4 && mt >= 2) {
        if (mt == 3) hy4_dense_rows_wide_wn4_launch<KB, 3, 3>(xh, t, svh, y, M, Kin, N, b1, b2, of32, st);
        else hy4_dense_rows_wide_wn4_launch<KB, 3, 2>(xh, t, svh, y, M, Kin, N, b1, b2, of32, st);
        return;
    }
    if (W_phys == 8) {
        if (mt == 3) hy4_dense_rows_wide_launch<KB, 3, 8, 3>(xh, t, svh, y, M, Kin, N, b1, b2, S_phys, of32, st);
        else if (mt == 2) hy4_dense_rows_wide_launch<KB, 3, 8, 2>(xh, t, svh, y, M, Kin, N, b1, b2, S_phys, of32, st);
        else hy4_dense_rows_wide_launch<KB, 3, 8, 1>(xh, t, svh, y, M, Kin, N, b1, b2, S_phys, of32, st);
    } else {
        if (mt == 3) hy4_dense_rows_wide_launch<KB, 3, 4, 3>(xh, t, svh, y, M, Kin, N, b1, b2, S_phys, of32, st);
        else if (mt == 2) hy4_dense_rows_wide_launch<KB, 3, 4, 2>(xh, t, svh, y, M, Kin, N, b1, b2, S_phys, of32, st);
        else hy4_dense_rows_wide_launch<KB, 3, 4, 1>(xh, t, svh, y, M, Kin, N, b1, b2, S_phys, of32, st);
    }
}

template <int KB>
static bool hy4_dense_m1_folded_launch(const torch::Tensor& x, const torch::Tensor& t, const torch::Tensor& suh,
                                       const torch::Tensor& svh, torch::Tensor& y, int Kin, int N,
                                       int b1, int b2, int S_phys, int W_phys, bool of32, cudaStream_t st) {
    constexpr int SW = 8 * tile_u32(KB);
    const int per_r = (Kin / 16) / S_phys;
    const size_t smem = (size_t)(per_r * 8 + W_phys * 128 + W_phys * 3 * SW) * 4;
    if (smem > 96 * 1024) return false;
    if (W_phys == 8) {
        auto kern = hy4_dense_m1_folded_kernel<KB, 3, 8>;
        static bool attr8 = false;
        if (!attr8) {
            cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
            cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
            attr8 = true;
        }
        launch_cluster(kern, dim3((N / 128) * S_phys), dim3(256), smem, S_phys, st,
            (const __nv_bfloat16*)x.data_ptr(), (int)x.stride(0), (const uint32_t*)t.data_ptr(),
            (int)(t.stride(0) / t.stride(1)), (const __half*)suh.data_ptr(), (const __half*)svh.data_ptr(),
            (void*)y.data_ptr(), (int)y.stride(0), Kin, N, b1, b2, S_phys, of32);
    } else {
        auto kern = hy4_dense_m1_folded_kernel<KB, 3, 4>;
        static bool attr4 = false;
        if (!attr4) {
            cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
            cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
            attr4 = true;
        }
        launch_cluster(kern, dim3((N / 128) * S_phys), dim3(128), smem, S_phys, st,
            (const __nv_bfloat16*)x.data_ptr(), (int)x.stride(0), (const uint32_t*)t.data_ptr(),
            (int)(t.stride(0) / t.stride(1)), (const __half*)suh.data_ptr(), (const __half*)svh.data_ptr(),
            (void*)y.data_ptr(), (int)y.stride(0), Kin, N, b1, b2, S_phys, of32);
    }
    return true;
}

static void hy4_dense_wide_switch(int kb, const torch::Tensor& xh, const torch::Tensor& t, const torch::Tensor& svh,
                                  torch::Tensor& y, int M, int Kin, int N, int b1, int b2,
                                  int S_phys, int W_phys, int mt, bool of32, cudaStream_t st) {
    switch (kb) {
        case 2: hy4_dense_wide_dispatch<2>(xh, t, svh, y, M, Kin, N, b1, b2, S_phys, W_phys, mt, of32, st); break;
        case 3: hy4_dense_wide_dispatch<3>(xh, t, svh, y, M, Kin, N, b1, b2, S_phys, W_phys, mt, of32, st); break;
        case 4: hy4_dense_wide_dispatch<4>(xh, t, svh, y, M, Kin, N, b1, b2, S_phys, W_phys, mt, of32, st); break;
        case 5: hy4_dense_wide_dispatch<5>(xh, t, svh, y, M, Kin, N, b1, b2, S_phys, W_phys, mt, of32, st); break;
        case 6: hy4_dense_wide_dispatch<6>(xh, t, svh, y, M, Kin, N, b1, b2, S_phys, W_phys, mt, of32, st); break;
        case 7: hy4_dense_wide_dispatch<7>(xh, t, svh, y, M, Kin, N, b1, b2, S_phys, W_phys, mt, of32, st); break;
        case 8: hy4_dense_wide_dispatch<8>(xh, t, svh, y, M, Kin, N, b1, b2, S_phys, W_phys, mt, of32, st); break;
        case 15: hy4_dense_wide_dispatch<15>(xh, t, svh, y, M, Kin, N, b1, b2, S_phys, W_phys, mt, of32, st); break;
        case 25: hy4_dense_wide_dispatch<25>(xh, t, svh, y, M, Kin, N, b1, b2, S_phys, W_phys, mt, of32, st); break;
        case 35: hy4_dense_wide_dispatch<35>(xh, t, svh, y, M, Kin, N, b1, b2, S_phys, W_phys, mt, of32, st); break;
        default: TORCH_CHECK(false, "hy4_dense_rows_wide: K 2..8, 1.5, 2.5, 3.5");
    }
}

void hy4_dense_rows_wide(torch::Tensor x, torch::Tensor t, torch::Tensor suh, torch::Tensor svh, torch::Tensor xh,
                         torch::Tensor y, int64_t b1, int64_t b2, int64_t S, int64_t warps, int64_t max_mt) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.stride(1) == 1 && x.stride(0) % 4 == 0, "x bf16 [M, Kin]");
    TORCH_CHECK(t.dtype() == torch::kInt16 && t.dim() == 3 && t.stride(2) == 1 && t.stride(1) == t.size(2), "trellis");
    const int kb = t.size(2) % 16 ? 10 * (int)(t.size(2) / 16) + 5 : (int)(t.size(2) / 16);
    const int M = x.size(0), Kin = x.size(1), N = t.size(1) * 16;
    const int G = suh.dim() == 2 ? suh.size(0) : 1;
    TORCH_CHECK(t.size(0) * 16 == Kin && N % 128 == 0 && Kin % 128 == 0, "shapes");
    TORCH_CHECK(S >= 1 && S <= 8 && (Kin / 16) % (8 * S) == 0, "K slice");
    TORCH_CHECK(suh.dtype() == torch::kHalf && suh.is_contiguous() && suh.size(-1) == Kin, "suh");
    TORCH_CHECK(svh.dtype() == torch::kHalf && svh.numel() == N, "svh");
    TORCH_CHECK(y.size(0) == M && y.size(1) == N && y.stride(1) == 1, "y");
    TORCH_CHECK(M >= 1 && (warps == 4 || warps == 8), "M, warps");
    const bool of32 = y.dtype() == torch::kFloat;
    TORCH_CHECK(of32 || y.dtype() == torch::kBFloat16, "y bf16 or fp32");
    int S_phys = (int)S, W_phys = (int)warps;
    if (W_phys == 4 && S_phys >= 2 && (S_phys % 2 == 0)) {
        S_phys /= 2;
        W_phys = 8;
    }
    // M == 1 fused rot_in + physical cluster folding + dq8_frac35_fast (no dense_rot_kernel launch)
    if (M == 1) {
        bool ok = false;
        switch (kb) {
            case 2: ok = hy4_dense_m1_folded_launch<2>(x, t, suh, svh, y, Kin, N, (int)b1, (int)b2, S_phys, W_phys, of32, st); break;
            case 3: ok = hy4_dense_m1_folded_launch<3>(x, t, suh, svh, y, Kin, N, (int)b1, (int)b2, S_phys, W_phys, of32, st); break;
            case 4: ok = hy4_dense_m1_folded_launch<4>(x, t, suh, svh, y, Kin, N, (int)b1, (int)b2, S_phys, W_phys, of32, st); break;
            case 5: ok = hy4_dense_m1_folded_launch<5>(x, t, suh, svh, y, Kin, N, (int)b1, (int)b2, S_phys, W_phys, of32, st); break;
            case 6: ok = hy4_dense_m1_folded_launch<6>(x, t, suh, svh, y, Kin, N, (int)b1, (int)b2, S_phys, W_phys, of32, st); break;
            case 7: ok = hy4_dense_m1_folded_launch<7>(x, t, suh, svh, y, Kin, N, (int)b1, (int)b2, S_phys, W_phys, of32, st); break;
            case 8: ok = hy4_dense_m1_folded_launch<8>(x, t, suh, svh, y, Kin, N, (int)b1, (int)b2, S_phys, W_phys, of32, st); break;
            case 15: ok = hy4_dense_m1_folded_launch<15>(x, t, suh, svh, y, Kin, N, (int)b1, (int)b2, S_phys, W_phys, of32, st); break;
            case 25: ok = hy4_dense_m1_folded_launch<25>(x, t, suh, svh, y, Kin, N, (int)b1, (int)b2, S_phys, W_phys, of32, st); break;
            case 35: ok = hy4_dense_m1_folded_launch<35>(x, t, suh, svh, y, Kin, N, (int)b1, (int)b2, S_phys, W_phys, of32, st); break;
            default: ok = false; break;
        }
        if (ok) return;
        if (xh.numel() < (int64_t)G * M * Kin) {
            xh = torch::empty({G, M, Kin}, x.options().dtype(torch::kHalf));
        }
    }
    TORCH_CHECK(xh.dtype() == torch::kHalf && xh.is_contiguous() && xh.numel() >= (int64_t)G * M * Kin, "xh");
    launch(dense_rot_kernel, dim3((Kin + 511) / 512, M, G), dim3(128), 0, st, (const __nv_bfloat16*)x.data_ptr(),
        (int)x.stride(0), (const __half*)suh.data_ptr(), (__half*)xh.data_ptr(), M, Kin);
    const int mt = (max_mt >= 3 && M > 32 && (M <= 48 || M > 64)) ? 3 : ((max_mt >= 2 && M > 16) ? 2 : 1);
    hy4_dense_wide_switch(kb, xh, t, svh, y, M, Kin, N, (int)b1, (int)b2, S_phys, W_phys, mt, of32, st);
}

void hy4_dense_rows_wide_xh(torch::Tensor xh, torch::Tensor t, torch::Tensor svh, torch::Tensor y,
                            int64_t b1, int64_t b2, int64_t S, int64_t warps, int64_t max_mt) {
    const at::cuda::OptionalCUDAGuard guard(xh.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(xh.dtype() == torch::kHalf && xh.is_contiguous() && xh.dim() == 3, "xh fp16 [G, M, Kin]");
    TORCH_CHECK(t.dtype() == torch::kInt16 && t.dim() == 3 && t.stride(2) == 1 && t.stride(1) == t.size(2), "trellis");
    const int kb = t.size(2) % 16 ? 10 * (int)(t.size(2) / 16) + 5 : (int)(t.size(2) / 16);
    const int M = (int)xh.size(1), Kin = (int)xh.size(2), N = (int)t.size(1) * 16;
    TORCH_CHECK(t.size(0) * 16 == Kin && N % 128 == 0 && Kin % 128 == 0, "shapes");
    TORCH_CHECK(S >= 1 && S <= 8 && (Kin / 16) % (8 * S) == 0, "K slice");
    TORCH_CHECK(svh.dtype() == torch::kHalf && svh.numel() == N, "svh");
    TORCH_CHECK(y.size(0) == M && y.size(1) == N && y.stride(1) == 1, "y");
    TORCH_CHECK(M >= 1 && (warps == 4 || warps == 8), "M, warps");
    const bool of32 = y.dtype() == torch::kFloat;
    TORCH_CHECK(of32 || y.dtype() == torch::kBFloat16, "y bf16 or fp32");
    int S_phys = (int)S, W_phys = (int)warps;
    if (W_phys == 4 && S_phys >= 2 && (S_phys % 2 == 0)) {
        S_phys /= 2;
        W_phys = 8;
    }
    const int mt = (max_mt >= 3 && M > 32 && (M <= 48 || M > 64)) ? 3 : ((max_mt >= 2 && M > 16) ? 2 : 1);
    hy4_dense_wide_switch(kb, xh, t, svh, y, M, Kin, N, (int)b1, (int)b2, S_phys, W_phys, mt, of32, st);
}

// Fast 1-launch coalesced float4 argmax over [M, V] fp32 -> int64 [M] (lowest index on ties, 0-bit diff with torch.argmax).
__global__ void __launch_bounds__(256) hy4_argmax_fp32_kernel(const float* __restrict__ X, int64_t ldx, int V,
        int64_t* __restrict__ OUT) {
    __shared__ float sv[8];
    __shared__ int si[8];
    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const float* row = X + (int64_t)m * ldx;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    const int v4 = V >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int i = tid; i < v4; i += 256) {
        const float4 f = row4[i];
        const int base = i << 2;
        if (f.x > bv || (f.x == bv && base < bi)) { bv = f.x; bi = base; }
        if (f.y > bv || (f.y == bv && base + 1 < bi)) { bv = f.y; bi = base + 1; }
        if (f.z > bv || (f.z == bv && base + 2 < bi)) { bv = f.z; bi = base + 2; }
        if (f.w > bv || (f.w == bv && base + 3 < bi)) { bv = f.w; bi = base + 3; }
    }
    for (int c = (v4 << 2) + tid; c < V; c += 256) {
        const float f = row[c];
        if (f > bv || (f == bv && c < bi)) { bv = f; bi = c; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bv = (lane < 8) ? sv[lane] : -INFINITY;
        bi = (lane < 8) ? si[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) OUT[m] = (int64_t)bi;
    }
}

void hy4_argmax_fp32(torch::Tensor x, torch::Tensor out) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(x.dtype() == torch::kFloat && x.dim() == 2 && x.stride(1) == 1 && (x.data_ptr<float>() != nullptr), "x fp32 [M, V]");
    TORCH_CHECK((x.stride(0) & 3) == 0 && (((uintptr_t)x.data_ptr()) & 15) == 0, "16B aligned rows");
    TORCH_CHECK(out.dtype() == torch::kInt64 && out.is_contiguous() && out.numel() == x.size(0), "out int64 [M]");
    const int M = (int)x.size(0), V = (int)x.size(1);
    if (M == 0 || V == 0) return;
    hy4_launch_plain(hy4_argmax_fp32_kernel, dim3(M), dim3(256), 0, st,
        (const float*)x.data_ptr(), (int64_t)x.stride(0), V, (int64_t*)out.data_ptr());
}

// ------------------------------------------------------------------- Wave 2: Full Fused Decode Sparse Indexer Logits
// Scores committed GK [0..gcap-1] (masked by g < gmax[m]) AND block-closed BGK [gcap..gcap+BG-1] (masked by bok[m, b])
// in ONE launch -> logit_out [M, gcap + BG] fp32 ready for topk_stable (0-bit diff, eliminates 10 launches/layer).
template <bool MULTI, bool V4>
__global__ void __launch_bounds__(256) hy4_idx_logits_decode_full_kernel(
        const __nv_bfloat16* __restrict__ QI,
        const __nv_bfloat16* __restrict__ GK,
        const int64_t* __restrict__ GPTRS,
        const __nv_bfloat16* __restrict__ BGK,
        const int64_t* __restrict__ CIDX,
        const int64_t* __restrict__ GMAX,
        const uint8_t* __restrict__ BOK,
        const int64_t* __restrict__ LANE,
        int64_t layer_off,
        const float* __restrict__ WSC,
        float* __restrict__ LOGIT_OUT,
        int M, int gcap, int bg, int num_g_blk) {
    constexpr int GK_STRIDE_U32 = 68;
    constexpr int SC_STRIDE = 65;
    extern __shared__ uint32_t smem[];
    __shared__ int m_list[256];
    __shared__ int n_rows_s;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int out_stride = gcap + bg;

    const __nv_bfloat16* gk_base = nullptr;
    int n_rows;
    if constexpr (MULTI) {
        const int lane_id = blockIdx.x;
        if (tid == 0) {
            int n = 0;
            for (int m = 0; m < M; ++m) {
                if ((int)LANE[m] == lane_id) m_list[n++] = m;
            }
            n_rows_s = n;
        }
        __syncthreads();
        n_rows = n_rows_s;
        if (n_rows == 0) return;
        gk_base = reinterpret_cast<const __nv_bfloat16*>(GPTRS[lane_id]) + layer_off;
    } else {
        const int m_base = blockIdx.x * 8;
        n_rows = min(8, M - m_base);
        if (n_rows <= 0) return;
        gk_base = GK;
    }

    if ((int)blockIdx.y == num_g_blk) {
        // Tail block: per-row block-closed groups (bg <= 16)
        uint32_t* w_bgk = smem + warp * (16 * GK_STRIDE_U32);  // 8 * 16 * 68 * 4 = 34,816 B
        for (int r0 = 0; r0 < n_rows; r0 += 8) {
            const bool active = (r0 + warp < n_rows);
            if (active) {
                const int m = MULTI ? m_list[r0 + warp] : (blockIdx.x * 8 + warp);
                for (int b = 0; b < 16; ++b) {
                    if (b < bg) {
                        const int64_t ridx = CIDX[(int64_t)m * bg + b];
                        const uint4* src = reinterpret_cast<const uint4*>(BGK + ridx * 128);
                        if (lane < 16) reinterpret_cast<uint4*>(w_bgk + b * GK_STRIDE_U32)[lane] = src[lane];
                    } else if (lane < 16) {
                        reinterpret_cast<uint4*>(w_bgk + b * GK_STRIDE_U32)[lane] = make_uint4(0, 0, 0, 0);
                    }
                }
                __syncwarp();
                float acc[2][4];
                acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.f;
                acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.f;
                const __nv_bfloat16* qi_lo0 = QI + (int64_t)m * 2048 + (int64_t)g * 128;
                const __nv_bfloat16* qi_hi0 = QI + (int64_t)m * 2048 + (int64_t)(g + 8) * 128;
#pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    const int kin = kt * 16;
                    const uint32_t* alo = reinterpret_cast<const uint32_t*>(qi_lo0 + kin);
                    const uint32_t* ahi = reinterpret_cast<const uint32_t*>(qi_hi0 + kin);
                    const uint32_t a0 = alo[t], a1 = ahi[t], a2 = alo[t + 4], a3 = ahi[t + 4];
                    const int k_u32 = kin >> 1;
#pragma unroll
                    for (int jn = 0; jn < 2; ++jn) {
                        const uint32_t* bk_p = w_bgk + (jn * 8 + g) * GK_STRIDE_U32 + k_u32;
                        zm_mma_bf16(acc[jn], a0, a1, a2, a3, bk_p[t], bk_p[t + 4]);
                    }
                }
                __syncwarp();
                float* sc_b = reinterpret_cast<float*>(w_bgk);  // 16 * 17 floats << 16 * 68 floats
#pragma unroll
                for (int jn = 0; jn < 2; ++jn) {
                    sc_b[g * 17 + jn * 8 + 2 * t] = acc[jn][0];
                    sc_b[g * 17 + jn * 8 + 2 * t + 1] = acc[jn][1];
                    sc_b[(g + 8) * 17 + jn * 8 + 2 * t] = acc[jn][2];
                    sc_b[(g + 8) * 17 + jn * 8 + 2 * t + 1] = acc[jn][3];
                }
                __syncwarp();
                float w[16];
                const float* wp = WSC + (int64_t)m * 16;
#pragma unroll
                for (int h = 0; h < 16; ++h) w[h] = wp[h];
                float* out_row = LOGIT_OUT + (int64_t)m * out_stride;
                if (lane < bg) {
                    const float v = idx_wsum_relu16<V4>(sc_b + lane, 17, w);
                    out_row[gcap + lane] = (BOK[(int64_t)m * bg + lane] != 0) ? v : -INFINITY;
                }
            }
        }
        return;
    }

    const int j0 = blockIdx.y * 64;
    uint32_t* gk_smem = smem;

    for (int r0 = 0; r0 < n_rows; r0 += 8) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 256;
            const int jj = idx >> 4;
            const int qq = idx & 15;
            uint4* dst = reinterpret_cast<uint4*>(gk_smem + jj * GK_STRIDE_U32) + qq;
            if (j0 + jj < gcap) {
                const uint4* src = reinterpret_cast<const uint4*>(gk_base + (int64_t)(j0 + jj) * 128) + qq;
                *dst = *src;
            } else {
                *dst = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        const bool active = (r0 + warp < n_rows);
        const int m = active ? (MULTI ? m_list[r0 + warp] : (blockIdx.x * 8 + warp)) : 0;

        float acc[8][4];
        if (active) {
#pragma unroll
            for (int jn = 0; jn < 8; ++jn)
                acc[jn][0] = acc[jn][1] = acc[jn][2] = acc[jn][3] = 0.f;
            const __nv_bfloat16* qi_lo0 = QI + (int64_t)m * 2048 + (int64_t)g * 128;
            const __nv_bfloat16* qi_hi0 = QI + (int64_t)m * 2048 + (int64_t)(g + 8) * 128;
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const int kin = kt * 16;
                const uint32_t* alo = reinterpret_cast<const uint32_t*>(qi_lo0 + kin);
                const uint32_t* ahi = reinterpret_cast<const uint32_t*>(qi_hi0 + kin);
                const uint32_t a0 = alo[t], a1 = ahi[t], a2 = alo[t + 4], a3 = ahi[t + 4];
                const int k_u32 = kin >> 1;
#pragma unroll
                for (int jn = 0; jn < 8; ++jn) {
                    const uint32_t* bk_p = gk_smem + (jn * 8 + g) * GK_STRIDE_U32 + k_u32;
                    zm_mma_bf16(acc[jn], a0, a1, a2, a3, bk_p[t], bk_p[t + 4]);
                }
            }
        }
        __syncthreads();

        if (active) {
            float* sc_w = reinterpret_cast<float*>(smem) + warp * (16 * SC_STRIDE);
#pragma unroll
            for (int jn = 0; jn < 8; ++jn) {
                sc_w[g * SC_STRIDE + jn * 8 + 2 * t] = acc[jn][0];
                sc_w[g * SC_STRIDE + jn * 8 + 2 * t + 1] = acc[jn][1];
                sc_w[(g + 8) * SC_STRIDE + jn * 8 + 2 * t] = acc[jn][2];
                sc_w[(g + 8) * SC_STRIDE + jn * 8 + 2 * t + 1] = acc[jn][3];
            }
            __syncwarp();
            float w[16];
            const float* wp = WSC + (int64_t)m * 16;
#pragma unroll
            for (int h = 0; h < 16; ++h) w[h] = wp[h];
            const int64_t gm = GMAX[m];
            float* out_row = LOGIT_OUT + (int64_t)m * out_stride;
#pragma unroll
            for (int c_step = 0; c_step < 2; ++c_step) {
                const int j_col = lane + c_step * 32;
                const int g_idx = j0 + j_col;
                if (g_idx < gcap) {
                    out_row[g_idx] = ((int64_t)g_idx < gm) ? idx_wsum_relu16<V4>(sc_w + j_col, SC_STRIDE, w) : -INFINITY;
                }
            }
        }
        if (r0 + 8 < n_rows) __syncthreads();
    }
}

void hy4_idx_logits_decode_full(torch::Tensor qi, torch::Tensor gk_or_ptrs, torch::Tensor bgk,
                                torch::Tensor cidx, torch::Tensor gmax, torch::Tensor bok,
                                torch::Tensor lane, int64_t layer_off, torch::Tensor wsc,
                                torch::Tensor logit_out, int64_t gcap, int64_t bg, bool multi) {
    const at::cuda::OptionalCUDAGuard guard(qi.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)qi.size(0);
    const int out_stride = (int)logit_out.size(1);
    TORCH_CHECK(qi.dtype() == torch::kBFloat16 && bgk.dtype() == torch::kBFloat16, "dtypes");
    TORCH_CHECK(wsc.dtype() == torch::kFloat32 && logit_out.dtype() == torch::kFloat32, "dtypes");
    TORCH_CHECK(cidx.dtype() == torch::kInt64 && gmax.dtype() == torch::kInt64, "idx dtypes");
    TORCH_CHECK(bok.dtype() == torch::kBool || bok.dtype() == torch::kUInt8, "bok dtype");
    TORCH_CHECK(qi.is_contiguous() && bgk.is_contiguous() && cidx.is_contiguous() && gmax.is_contiguous()
                && bok.is_contiguous() && wsc.is_contiguous() && logit_out.is_contiguous(), "contiguous");
    TORCH_CHECK(qi.size(1) == 16 && qi.size(2) == 128 && bgk.size(1) == 128 && bg >= 1 && bg <= 16
                && out_stride == gcap + bg, "shapes");
    if (M == 0) return;
    const dim3 blk(256);
    const size_t smem = 8 * 16 * 68 * sizeof(uint32_t);  // 34,816 B (>= 33,280 B sc_smem)
    const int num_g_blk = ((int)gcap + 63) / 64;
    const bool v4 = ((out_stride & 15) == 0);
    if (multi) {
        TORCH_CHECK(M <= 256, "multi M <= 256");
        const int num_lanes = (int)gk_or_ptrs.size(0);
        if (num_lanes == 0) return;
        const dim3 grid(num_lanes, num_g_blk + 1);
        if (v4) {
            hy4_launch_plain(hy4_idx_logits_decode_full_kernel<true, true>, grid, blk, smem, st,
                             (const __nv_bfloat16*)qi.data_ptr(), (const __nv_bfloat16*)nullptr,
                             (const int64_t*)gk_or_ptrs.data_ptr(), (const __nv_bfloat16*)bgk.data_ptr(),
                             (const int64_t*)cidx.data_ptr(), (const int64_t*)gmax.data_ptr(),
                             (const uint8_t*)bok.data_ptr(), (const int64_t*)lane.data_ptr(),
                             layer_off, (const float*)wsc.data_ptr(), (float*)logit_out.data_ptr(),
                             M, (int)gcap, (int)bg, num_g_blk);
        } else {
            hy4_launch_plain(hy4_idx_logits_decode_full_kernel<true, false>, grid, blk, smem, st,
                             (const __nv_bfloat16*)qi.data_ptr(), (const __nv_bfloat16*)nullptr,
                             (const int64_t*)gk_or_ptrs.data_ptr(), (const __nv_bfloat16*)bgk.data_ptr(),
                             (const int64_t*)cidx.data_ptr(), (const int64_t*)gmax.data_ptr(),
                             (const uint8_t*)bok.data_ptr(), (const int64_t*)lane.data_ptr(),
                             layer_off, (const float*)wsc.data_ptr(), (float*)logit_out.data_ptr(),
                             M, (int)gcap, (int)bg, num_g_blk);
        }
    } else {
        TORCH_CHECK(gk_or_ptrs.dtype() == torch::kBFloat16 && gk_or_ptrs.is_contiguous() && gk_or_ptrs.size(1) == 128, "gk");
        const dim3 grid((M + 7) / 8, num_g_blk + 1);
        if (v4) {
            hy4_launch_plain(hy4_idx_logits_decode_full_kernel<false, true>, grid, blk, smem, st,
                             (const __nv_bfloat16*)qi.data_ptr(), (const __nv_bfloat16*)gk_or_ptrs.data_ptr(),
                             (const int64_t*)nullptr, (const __nv_bfloat16*)bgk.data_ptr(),
                             (const int64_t*)cidx.data_ptr(), (const int64_t*)gmax.data_ptr(),
                             (const uint8_t*)bok.data_ptr(), (const int64_t*)nullptr,
                             0, (const float*)wsc.data_ptr(), (float*)logit_out.data_ptr(),
                             M, (int)gcap, (int)bg, num_g_blk);
        } else {
            hy4_launch_plain(hy4_idx_logits_decode_full_kernel<false, false>, grid, blk, smem, st,
                             (const __nv_bfloat16*)qi.data_ptr(), (const __nv_bfloat16*)gk_or_ptrs.data_ptr(),
                             (const int64_t*)nullptr, (const __nv_bfloat16*)bgk.data_ptr(),
                             (const int64_t*)cidx.data_ptr(), (const int64_t*)gmax.data_ptr(),
                             (const uint8_t*)bok.data_ptr(), (const int64_t*)nullptr,
                             0, (const float*)wsc.data_ptr(), (float*)logit_out.data_ptr(),
                             M, (int)gcap, (int)bg, num_g_blk);
        }
    }
}

// ------------------------------------------------------------------- Wave 2: Single-launch multi-lane joint commit
// Commits all L lanes' accepted rows across all sparse, window, pick, and hist buffers in 1 CUDA kernel.
__global__ void __launch_bounds__(256) hy4_commit_multi_kernel(
        const int64_t* __restrict__ META, int meta_stride, int max_block,
        const __nv_bfloat16* __restrict__ BLAT, int blat_rows,
        const __nv_bfloat16* __restrict__ BIK, int bik_rows,
        const __nv_bfloat16* __restrict__ BGK, int bgk_rows,
        const int64_t* __restrict__ JP_PICK_Q, int pick_rows,
        const uint8_t* __restrict__ JP_PICK_OK,
        const int64_t* __restrict__ SIDX, const int64_t* __restrict__ WIDX,
        int n_sparse, int n_win, int n_pick, int rr, int Wn, int C, int D, int NS) {
    const int b = blockIdx.y;
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t* m = META + (int64_t)b * meta_stride;
    const int n = (int)m[8];
    if (n <= 0) return;
    const int64_t L_pos = m[7];
    const int64_t cap = m[9];
    const int64_t gc_stride = m[10];
    const int64_t* rows = m + 12;

    if (bid < n_sparse) {
        const int si = bid;
        const int li = (int)SIDX[si];
        __nv_bfloat16* lat_all = reinterpret_cast<__nv_bfloat16*>(m[0]) + (int64_t)si * cap * C;
        __nv_bfloat16* ik_all = reinterpret_cast<__nv_bfloat16*>(m[1]) + (int64_t)si * cap * D;
        __nv_bfloat16* gk_all = reinterpret_cast<__nv_bfloat16*>(m[2]) + (int64_t)si * gc_stride * D;
        const __nv_bfloat16* blat_l = BLAT + (int64_t)li * blat_rows * C;
        const __nv_bfloat16* bik_l = BIK + (int64_t)si * bik_rows * D;
        const __nv_bfloat16* bgk_l = BGK + (int64_t)si * bgk_rows * D;
        const int C4 = C >> 2, D4 = D >> 2;
        for (int i = 0; i < n; ++i) {
            const int64_t r = rows[i];
            const int64_t slot = L_pos + i;
            const uint2* src_l = reinterpret_cast<const uint2*>(blat_l + r * C);
            uint2* dst_l = reinterpret_cast<uint2*>(lat_all + slot * C);
            for (int k = tid; k < C4; k += 256) dst_l[k] = src_l[k];
            const bool closes = ((slot % rr) == (rr - 1));
            const uint2* src_i = reinterpret_cast<const uint2*>((closes ? bgk_l : bik_l) + r * D);
            uint2* dst_i = reinterpret_cast<uint2*>(ik_all + slot * D);
            if (tid < D4) dst_i[tid] = src_i[tid];
            if (closes && tid < D4) {
                uint2* dst_g = reinterpret_cast<uint2*>(gk_all + (slot / rr) * D);
                dst_g[tid] = src_i[tid];
            }
        }
    } else if (bid < n_sparse + n_win) {
        const int wi = bid - n_sparse;
        const int li = (int)WIDX[wi];
        __nv_bfloat16* win_all = reinterpret_cast<__nv_bfloat16*>(m[3]) + (int64_t)wi * Wn * C;
        const __nv_bfloat16* blat_l = BLAT + (int64_t)li * blat_rows * C;
        const int C4 = C >> 2;
        const int i0 = n > Wn ? (n - Wn) : 0;
        for (int i = i0; i < n; ++i) {
            const int64_t r = rows[i];
            const int64_t wslot = (L_pos + i) % Wn;
            const uint2* src_l = reinterpret_cast<const uint2*>(blat_l + r * C);
            uint2* dst_l = reinterpret_cast<uint2*>(win_all + wslot * C);
            for (int k = tid; k < C4; k += 256) dst_l[k] = src_l[k];
        }
    } else if (bid < n_sparse + n_win + n_pick) {
        const int pi = bid - n_sparse - n_win;
        if (m[4] != 0 && m[5] != 0 && JP_PICK_Q != nullptr && JP_PICK_OK != nullptr) {
            const int64_t rlast = rows[n - 1];
            const int64_t* src_q = JP_PICK_Q + ((int64_t)pi * pick_rows + rlast) * NS;
            int64_t* dst_q = reinterpret_cast<int64_t*>(m[4]) + (int64_t)pi * NS;
            const uint8_t* src_ok = JP_PICK_OK + ((int64_t)pi * pick_rows + rlast) * NS;
            uint8_t* dst_ok = reinterpret_cast<uint8_t*>(m[5]) + (int64_t)pi * NS;
            for (int k = tid; k < NS; k += 256) {
                dst_q[k] = src_q[k];
                dst_ok[k] = src_ok[k];
            }
        }
    } else if (tid == 0) {
        int64_t* hist = reinterpret_cast<int64_t*>(m[6]);
        const int hl = (int)m[11];
        const int64_t* toks = m + 12 + max_block;
        if (n >= hl) {
            for (int j = 0; j < hl; ++j) hist[j] = toks[n - hl + j];
        } else {
            for (int j = 0; j < hl - n; ++j) hist[j] = hist[j + n];
            for (int j = 0; j < n; ++j) hist[hl - n + j] = toks[j];
        }
    }
}

void hy4_commit_multi(torch::Tensor meta, int64_t max_block, torch::Tensor blat, torch::Tensor bik,
                      torch::Tensor bgk, c10::optional<torch::Tensor> pick_q, c10::optional<torch::Tensor> pick_ok,
                      torch::Tensor sidx, torch::Tensor widx, int64_t rr, int64_t Wn) {
    const at::cuda::OptionalCUDAGuard guard(meta.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int L = (int)meta.size(0);
    if (L == 0) return;
    const int meta_stride = (int)meta.size(1);
    const int n_sparse = (int)sidx.numel(), n_win = (int)widx.numel();
    const int n_pick = pick_q.has_value() ? (int)pick_q->size(0) : 0;
    const int blat_rows = (int)blat.size(1), C = (int)blat.size(2);
    const int bik_rows = (int)bik.size(1), D = (int)bik.size(2);
    const int bgk_rows = (int)bgk.size(1);
    const int pick_rows = pick_q.has_value() ? (int)pick_q->size(1) : 0;
    const int NS = pick_q.has_value() ? (int)pick_q->size(2) : 0;
    TORCH_CHECK(meta.dtype() == torch::kInt64 && meta.is_contiguous() && meta_stride >= 12 + 2 * max_block, "meta");
    TORCH_CHECK(blat.is_contiguous() && bik.is_contiguous() && bgk.is_contiguous() && C % 4 == 0 && D % 4 == 0, "scratch");
    const dim3 grid(n_sparse + n_win + n_pick + 1, L);
    hy4_launch_plain(hy4_commit_multi_kernel, grid, dim3(256), 0, st,
        (const int64_t*)meta.data_ptr(), meta_stride, (int)max_block,
        (const __nv_bfloat16*)blat.data_ptr(), blat_rows,
        (const __nv_bfloat16*)bik.data_ptr(), bik_rows,
        (const __nv_bfloat16*)bgk.data_ptr(), bgk_rows,
        pick_q.has_value() ? (const int64_t*)pick_q->data_ptr() : (const int64_t*)nullptr, pick_rows,
        pick_ok.has_value() ? (const uint8_t*)pick_ok->data_ptr() : (const uint8_t*)nullptr,
        (const int64_t*)sidx.data_ptr(), (const int64_t*)widx.data_ptr(),
        n_sparse, n_win, n_pick, (int)rr, (int)Wn, C, D, NS);
}
