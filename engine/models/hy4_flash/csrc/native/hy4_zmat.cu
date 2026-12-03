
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
