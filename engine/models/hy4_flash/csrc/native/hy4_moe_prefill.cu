
// ------------------------------------------------------------------- SPD-367: Hy4-flash SM121a prefill MoE kernel
// Bit-equal to tools/fn_prefill_kernels.moe_grouped (same GG_WK=4 K-split, step=0..3 warp reduction,
// wht128, SVH/SUH, bf16 SwiGLU clamp, and fragment layout), isolated under engine/models/hy4_flash/csrc/native/
// so all other model families' GOLDEN_FP4 hashes stay untouched:
//   hy4_prefill_gud_kernel<MT=4>: MT=4 (64 rows/item), single-pass HP_NTW=4, 8 warps, stage overlaid with red ->
//   total SMEM = 33,792 + 16,384 = 50,176 B (49.0 KiB <= 101 KiB/2!). Fuses gate + up + bf16 clamp + SiLU +
//   down-stage WHT rotation directly into fragment-order XD, completely eliminating YGU (73.7 GB DRAM traffic),
//   both PyTorch clamp_ launches, and pair_silu_rot.

constexpr int HP_WN = 2, HP_WK = 4, HP_ST = 3, HP_NTW = 4, HP_RP = 132;

// Single-pass MT=4, HP_NTW=4 GEMM body with stage overlaid on red[0..] (stage <= 24,576 B <= red 33,792 B).
// Exact prefill.cu::group_gemm_body 2-ahead prefetch, GG_WK=4 K-split, and step=0..3 warp reduction order.
template <int KB, int MT>
__device__ __forceinline__ void hy4_prefill_gemm_accum_1p(const __half* __restrict__ xh, int Kin,
        const uint32_t* __restrict__ T, int ldt, int cb, int nr, uint32_t* smem) {
    constexpr int TW = tile_u32(KB);
    constexpr int SW = HP_NTW * TW;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int wn = warp % HP_WN, wk = warp / HP_WN;
    const int g = lane >> 2, t = lane & 3;
    uint32_t* stage = smem + (size_t)warp * HP_ST * SW;
    float* red = reinterpret_cast<float*>(smem);
    const int KT = Kin / 16;
    const int per_w = (KT + HP_WK - 1) / HP_WK;
    const int k0 = min(KT, wk * per_w), k1 = min(KT, k0 + per_w);
    const int nt0 = cb * 8 + wn * HP_NTW;

    float acc[MT][HP_NTW][2][4];
#pragma unroll
    for (int a = 0; a < MT; ++a)
#pragma unroll
        for (int j = 0; j < HP_NTW; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[a][j][h][c] = 0.f;

    auto issue = [&](int kt, int buf) {
        if (kt < k1) {
            const uint4* src = reinterpret_cast<const uint4*>(T + ((size_t)kt * ldt + nt0) * TW);
            uint4* dst = reinterpret_cast<uint4*>(stage + buf * SW);
            for (int c = lane; c < SW / 4; c += 32) cp_async16(dst + c, src + c);
        }
        cp_commit();
    };
    const uint4* xf = reinterpret_cast<const uint4*>(xh);
    uint4 n1[MT], n2[MT];
    auto load_x = [&](int kt, uint4* dst) {
#pragma unroll
        for (int a = 0; a < MT; ++a)
            dst[a] = 16 * a < nr ? __ldg(xf + ((size_t)a * KT + kt) * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
    };
#pragma unroll
    for (int s = 0; s < HP_ST - 1; ++s) issue(k0 + s, s);
    if (k0 < k1) load_x(k0, n1);
    if (k0 + 1 < k1) load_x(k0 + 1, n2);
    for (int kt = k0; kt < k1; ++kt) {
        const int i = kt - k0;
        uint32_t xa[MT][4];
#pragma unroll
        for (int a = 0; a < MT; ++a) {
            const uint4 v = n1[a];
            const bool lo = 16 * a + g < nr, hi = 16 * a + 8 + g < nr;
            xa[a][0] = lo ? v.x : 0u; xa[a][1] = hi ? v.y : 0u; xa[a][2] = lo ? v.z : 0u; xa[a][3] = hi ? v.w : 0u;
            n1[a] = n2[a];
        }
        if (kt + 2 < k1) load_x(kt + 2, n2);
        issue(kt + HP_ST - 1, (i + HP_ST - 1) % HP_ST);
        cp_wait<HP_ST - 1>();
        __syncwarp();
        const uint32_t* buf = stage + (i % HP_ST) * SW;
#pragma unroll
        for (int j = 0; j < HP_NTW; ++j) {
            FragB f0, f1;
            dq_tile<KB>(buf + j * TW, lane * 8, f0, f1);
#pragma unroll
            for (int a = 0; a < MT; ++a) {
                mma(acc[a][j][0], xa[a][0], xa[a][1], xa[a][2], xa[a][3], f0.r[0], f0.r[1]);
                mma(acc[a][j][1], xa[a][0], xa[a][1], xa[a][2], xa[a][3], f1.r[0], f1.r[1]);
            }
        }
        __syncwarp();
    }
    cp_wait<0>();
    // Ensure all warps finish reading `stage` before `red` overlays `smem[0..]`
    __syncthreads();
    for (int step = 0; step < HP_WK; ++step) {
        if (wk == step) {
#pragma unroll
            for (int a = 0; a < MT; ++a)
#pragma unroll
                for (int j = 0; j < HP_NTW; ++j)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int col = (wn * HP_NTW + j) * 16 + h * 8 + 2 * t;
                        float* lo = red + (16 * a + g) * HP_RP + col;
                        float* hi = red + (16 * a + 8 + g) * HP_RP + col;
                        if (step == 0) {
                            lo[0] = acc[a][j][h][0]; lo[1] = acc[a][j][h][1];
                            hi[0] = acc[a][j][h][2]; hi[1] = acc[a][j][h][3];
                        } else {
                            lo[0] += acc[a][j][h][0]; lo[1] += acc[a][j][h][1];
                            hi[0] += acc[a][j][h][2]; hi[1] += acc[a][j][h][3];
                        }
                    }
        }
        __syncthreads();
    }
}

template <int MT>
__device__ __forceinline__ void hy4_prefill_dispatch_1p(int kb, const __half* __restrict__ xh, int Kin,
        const uint32_t* __restrict__ T, int ldt, int cb, int nr, uint32_t* smem) {
    switch (kb) {
        case 2:  hy4_prefill_gemm_accum_1p<2, MT>(xh, Kin, T, ldt, cb, nr, smem); break;
        case 3:  hy4_prefill_gemm_accum_1p<3, MT>(xh, Kin, T, ldt, cb, nr, smem); break;
        case 4:  hy4_prefill_gemm_accum_1p<4, MT>(xh, Kin, T, ldt, cb, nr, smem); break;
        case 5:  hy4_prefill_gemm_accum_1p<5, MT>(xh, Kin, T, ldt, cb, nr, smem); break;
        case 6:  hy4_prefill_gemm_accum_1p<6, MT>(xh, Kin, T, ldt, cb, nr, smem); break;
        case 7:  hy4_prefill_gemm_accum_1p<7, MT>(xh, Kin, T, ldt, cb, nr, smem); break;
        case 8:  hy4_prefill_gemm_accum_1p<8, MT>(xh, Kin, T, ldt, cb, nr, smem); break;
        case 15: hy4_prefill_gemm_accum_1p<15, MT>(xh, Kin, T, ldt, cb, nr, smem); break;
        case 25: hy4_prefill_gemm_accum_1p<25, MT>(xh, Kin, T, ldt, cb, nr, smem); break;
        case 35: hy4_prefill_gemm_accum_1p<35, MT>(xh, Kin, T, ldt, cb, nr, smem); break;
        default: break;
    }
}

// Fused gate + up + bf16 SwiGLU clamp + SiLU + down-stage WHT rotation directly into fragment-order XD [1, R, I].
// MT=4 (64 rows/item), single-pass GG_NTW=4, stage overlaid on red -> 33,792 + 16,384 = 50,176 B (49.0 KiB).
// grid (items_upper * (I / 128)), 256 threads (8 warps).
template <int MT>
__global__ void __launch_bounds__(256) hy4_prefill_gud_kernel(const __half* __restrict__ XH, int R, int H, int I,
        const int* __restrict__ CNT, const int* __restrict__ PSTART, const int* __restrict__ IEND, int G,
        MoEArgs a, __half* __restrict__ XD, float clim) {
    extern __shared__ uint32_t smem[];
    const int ncb = I / 128;
    const int item = (int)blockIdx.x / ncb, cb = (int)blockIdx.x % ncb;
    if (item >= IEND[G - 1]) return;
    int lo = 0, hi = G - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (IEND[mid] > item) hi = mid; else lo = mid + 1;
    }
    const int gi = lo;
    const int ji = item - (gi ? IEND[gi - 1] : 0);
    const int r0 = PSTART[gi] + ji * 16 * MT;
    const int nr = min(16 * MT, CNT[gi] - ji * 16 * MT);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int ldt = I / 16;
    const int n = cb * 128 + 4 * lane;

    float* red = reinterpret_cast<float*>(smem);
    __nv_bfloat162* gsh = reinterpret_cast<__nv_bfloat162*>(red + (size_t)16 * MT * HP_RP);

    // mat = 0: gate -> bf16 in SMEM gsh[nr][128]
    const __half* xh0 = XH + (size_t)r0 * H;
    hy4_prefill_dispatch_1p<MT>(a.kb[gi * 3 + 0], xh0, H, a.tr[gi * 3 + 0], ldt, cb, nr, smem);
    {
        const uint2 sv = *reinterpret_cast<const uint2*>(a.sv[gi * 3 + 0] + n);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
        for (int m = warp; m < nr; m += HP_WN * HP_WK) {
            const float* rr = red + m * HP_RP + 4 * lane;
            float v0 = rr[0], v1 = rr[1], v2 = rr[2], v3 = rr[3];
            wht128(v0, v1, v2, v3, lane);
            v0 = v0 * RSQRT128 * __low2float(s01);  v1 = v1 * RSQRT128 * __high2float(s01);
            v2 = v2 * RSQRT128 * __low2float(s23);  v3 = v3 * RSQRT128 * __high2float(s23);
            gsh[(m * 32 + lane) * 2] = __floats2bfloat162_rn(v0, v1);
            gsh[(m * 32 + lane) * 2 + 1] = __floats2bfloat162_rn(v2, v3);
        }
    }
    __syncthreads();

    // mat = 1: up -> bf16, clamp(g, u), silu(g)*u, suh_down + WHT -> XD fragment order
    const __half* xh1 = XH + ((size_t)R + r0) * H;
    hy4_prefill_dispatch_1p<MT>(a.kb[gi * 3 + 1], xh1, H, a.tr[gi * 3 + 1], ldt, cb, nr, smem);
    {
        const uint2 sv = *reinterpret_cast<const uint2*>(a.sv[gi * 3 + 1] + n);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
        const uint2 sr = *reinterpret_cast<const uint2*>(a.su[gi * 3 + 2] + n);
        const __half2 d01 = *reinterpret_cast<const __half2*>(&sr.x), d23 = *reinterpret_cast<const __half2*>(&sr.y);
        const int KT_d = I / 16;
        for (int m = warp; m < nr; m += HP_WN * HP_WK) {
            const float* rr = red + m * HP_RP + 4 * lane;
            float u0 = rr[0], u1 = rr[1], u2 = rr[2], u3 = rr[3];
            wht128(u0, u1, u2, u3, lane);
            u0 = u0 * RSQRT128 * __low2float(s01);  u1 = u1 * RSQRT128 * __high2float(s01);
            u2 = u2 * RSQRT128 * __low2float(s23);  u3 = u3 * RSQRT128 * __high2float(s23);
            __nv_bfloat162 o01 = __floats2bfloat162_rn(u0, u1), o23 = __floats2bfloat162_rn(u2, u3);
            const __nv_bfloat162 g01 = gsh[(m * 32 + lane) * 2], g23 = gsh[(m * 32 + lane) * 2 + 1];
            uint2 gr2, ur2;
            gr2.x = *reinterpret_cast<const uint32_t*>(&g01); gr2.y = *reinterpret_cast<const uint32_t*>(&g23);
            ur2.x = *reinterpret_cast<const uint32_t*>(&o01); ur2.y = *reinterpret_cast<const uint32_t*>(&o23);
            float gv[4] = {bf_lo(gr2.x), bf_hi(gr2.x), bf_lo(gr2.y), bf_hi(gr2.y)};
            float uv[4] = {bf_lo(ur2.x), bf_hi(ur2.x), bf_lo(ur2.y), bf_hi(ur2.y)};
            float v[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (clim > 0.0f) {
                    if (gv[q] > clim) gv[q] = clim;
                    if (uv[q] > clim) uv[q] = clim;
                    else if (uv[q] < -clim) uv[q] = -clim;
                }
                v[q] = bfr(bfr(gv[q] / (1.0f + ::expf(-gv[q]))) * uv[q]);
            }
            float w0 = v[0] * __low2float(d01), w1 = v[1] * __high2float(d01);
            float w2 = v[2] * __low2float(d23), w3 = v[3] * __high2float(d23);
            wht128(w0, w1, w2, w3, lane);
            hy4_store_frag4(XD, r0 + m, n, KT_d, w0, w1, w2, w3);
        }
    }
}

void hy4_prefill_gud(torch::Tensor xh, torch::Tensor cnt, torch::Tensor pstart, torch::Tensor iend,
                     torch::Tensor tr, torch::Tensor kb, torch::Tensor su, torch::Tensor sv,
                     torch::Tensor xd, int64_t items, int64_t kbmax, double lim) {
    const at::cuda::OptionalCUDAGuard guard(xh.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    constexpr int MT = 4;
    const int R = xh.size(1), H = xh.size(2), I = xd.size(2), G = cnt.numel();
    TORCH_CHECK(xh.dtype() == torch::kHalf && xh.is_contiguous() && xh.size(0) == 2 && R % 16 == 0 && H % 128 == 0, "xh");
    TORCH_CHECK(xd.dtype() == torch::kHalf && xd.is_contiguous() && xd.size(0) == 1 && xd.size(1) == R && I % 128 == 0, "xd");
    if (items == 0) return;
    constexpr size_t red_bytes = (size_t)16 * MT * HP_RP * 4;
    constexpr size_t gsh_bytes = (size_t)16 * MT * 128 * 2;
    constexpr size_t smem = red_bytes + gsh_bytes;  // 50,176 B (49.0 KiB); max stage (kb=8) is 24,576 B <= red_bytes
    auto kern = hy4_prefill_gud_kernel<MT>;
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        attr = true;
    }
    const float clim = lim > 0.0 ? (float)at::BFloat16((float)lim) : 0.0f;
    launch(kern, dim3((int)(items * (I / 128))), dim3(256), smem, st,
        (const __half*)xh.data_ptr(), R, H, I, (const int*)cnt.data_ptr(), (const int*)pstart.data_ptr(),
        (const int*)iend.data_ptr(), G, moe_args(tr, kb, su, sv), (__half*)xd.data_ptr(), clim);
}
