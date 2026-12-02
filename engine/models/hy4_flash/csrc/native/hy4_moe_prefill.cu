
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

// ------------------------------------------------------------------- SPD-372: SM121a MoE prefill overhaul (kb == 35)
// 1. hy4_group_plan: single-pass CUDA histogram + warp-scan prefix + zero-atomic scatter (ascending DST order).
// 2. hy4_pair_rot: 16-row x 128-K SMEM-staged fused gate+up rotation (1x X read, 16x fewer suh reads, coalesced uint4 stores).
// 3. hy4_prefill_gud_35: 256t (WN=2, WK=4, NTW=4, MT=4), hoisted dq8_frac35_fast, branchless masked xa,
//    split wn bar.sync in step=0..2, coalesced SMEM-staged uint4 XD stores -> 0 stack spill, paired with PK.pre_group_gemm(down).

__global__ void __launch_bounds__(256) hy4_plan_count_kernel(
        const int* __restrict__ IDS, int P, int G, int* __restrict__ CNT) {
    extern __shared__ int sh[];
    for (int e = threadIdx.x; e < G; e += 256) sh[e] = 0;
    __syncthreads();
    const int tid_g = blockIdx.x * 256 + threadIdx.x;
    const int stride = gridDim.x * 256;
    for (int p = tid_g; p < P; p += stride) {
        const int e = IDS[p];
        if ((unsigned)e < (unsigned)G) atomicAdd(&sh[e], 1);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < G; e += 256) {
        const int c = sh[e];
        if (c) atomicAdd(&CNT[e], c);
    }
}

__global__ void __launch_bounds__(1024) hy4_plan_prefix_kernel(
        const int* __restrict__ CNT, int G, int* __restrict__ PSTART,
        int* __restrict__ RAW_START, int* __restrict__ IEND16, int* __restrict__ IEND64) {
    __shared__ int ws_pad[32], ws_raw[32], ws_t16[32], ws_i64[32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int c = (tid < G) ? CNT[tid] : 0;
    const int pad16 = (c + 15) & ~15;
    const int t16 = (c + 15) >> 4;
    const int i64 = (c + 63) >> 6;
    int vp = pad16, vr = c, vt = t16, vi = i64;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int yp = __shfl_up_sync(0xffffffffu, vp, o);
        const int yr = __shfl_up_sync(0xffffffffu, vr, o);
        const int yt = __shfl_up_sync(0xffffffffu, vt, o);
        const int yi = __shfl_up_sync(0xffffffffu, vi, o);
        if (lane >= o) { vp += yp; vr += yr; vt += yt; vi += yi; }
    }
    if (lane == 31) { ws_pad[warp] = vp; ws_raw[warp] = vr; ws_t16[warp] = vt; ws_i64[warp] = vi; }
    __syncthreads();
    if (warp == 0) {
        int wp = ws_pad[lane], wr = ws_raw[lane], wt = ws_t16[lane], wi = ws_i64[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int yp = __shfl_up_sync(0xffffffffu, wp, o);
            const int yr = __shfl_up_sync(0xffffffffu, wr, o);
            const int yt = __shfl_up_sync(0xffffffffu, wt, o);
            const int yi = __shfl_up_sync(0xffffffffu, wi, o);
            if (lane >= o) { wp += yp; wr += yr; wt += yt; wi += yi; }
        }
        ws_pad[lane] = wp; ws_raw[lane] = wr; ws_t16[lane] = wt; ws_i64[lane] = wi;
    }
    __syncthreads();
    const int base_p = warp > 0 ? ws_pad[warp - 1] : 0;
    const int base_r = warp > 0 ? ws_raw[warp - 1] : 0;
    const int base_t = warp > 0 ? ws_t16[warp - 1] : 0;
    const int base_i = warp > 0 ? ws_i64[warp - 1] : 0;
    if (tid < G) {
        PSTART[tid] = base_p + vp - pad16;
        RAW_START[tid] = base_r + vr - c;
        IEND16[tid] = base_t + vt;
        IEND64[tid] = base_i + vi;
    }
}

__global__ void __launch_bounds__(256) hy4_plan_scatter_kernel(
        const int* __restrict__ SORTED_E, const int64_t* __restrict__ ORDER, int P, int G,
        const int* __restrict__ PSTART, const int* __restrict__ RAW_START, int* __restrict__ DST) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= P) return;
    const int e = SORTED_E[i];
    if ((unsigned)e < (unsigned)G) {
        const int r = PSTART[e] + (i - RAW_START[e]);
        DST[r] = (int)ORDER[i];
    }
}

void hy4_group_plan(torch::Tensor sorted_e, torch::Tensor order, int64_t G, torch::Tensor cnt, torch::Tensor pstart,
                    torch::Tensor raw_start, torch::Tensor iend16, torch::Tensor iend64, torch::Tensor dst) {
    const at::cuda::OptionalCUDAGuard guard(sorted_e.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int P = (int)sorted_e.numel();
    TORCH_CHECK(sorted_e.dtype() == torch::kInt && sorted_e.is_contiguous(), "sorted_e int32 contiguous");
    TORCH_CHECK(order.dtype() == torch::kInt64 && order.is_contiguous() && order.numel() == P, "order int64 contiguous");
    TORCH_CHECK(G > 0 && G <= 1024, "G <= 1024");
    cnt.zero_();
    if (P == 0) {
        pstart.zero_(); raw_start.zero_(); iend16.zero_(); iend64.zero_();
        return;
    }
    const int grid_c = min((P + 1023) / 1024, 192);
    hy4_plan_count_kernel<<<dim3(grid_c), dim3(256), (size_t)G * sizeof(int), st>>>(
        (const int*)sorted_e.data_ptr(), P, (int)G, (int*)cnt.data_ptr());
    hy4_plan_prefix_kernel<<<dim3(1), dim3(1024), 0, st>>>(
        (const int*)cnt.data_ptr(), (int)G, (int*)pstart.data_ptr(), (int*)raw_start.data_ptr(),
        (int*)iend16.data_ptr(), (int*)iend64.data_ptr());
    hy4_plan_scatter_kernel<<<dim3((P + 255) / 256), dim3(256), 0, st>>>(
        (const int*)sorted_e.data_ptr(), (const int64_t*)order.data_ptr(), P, (int)G,
        (const int*)pstart.data_ptr(), (const int*)raw_start.data_ptr(), (int*)dst.data_ptr());
}

// 16-row x 128-K SMEM-staged coalesced fragment-order pair_rot (fuses j=0 gate & j=1 up).
// Grid: (tiles16_upper, Kin / 128), Block: 128 threads (4 warps).
__global__ void __launch_bounds__(128) hy4_pair_rot_kernel(
        const __nv_bfloat16* __restrict__ X, int ldx, int S,
        const int* __restrict__ CNT, const int* __restrict__ PSTART, const int* __restrict__ IEND16,
        const int* __restrict__ DST, int G, MoEArgs a, __half* __restrict__ XH, int R, int Kin) {
    __shared__ uint32_t sh_g[16][68];
    __shared__ uint32_t sh_u[16][68];
    const int t16 = (int)blockIdx.x;
    if (t16 >= IEND16[G - 1]) return;
    int lo = 0, hi = G - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (IEND16[mid] > t16) hi = mid; else lo = mid + 1;
    }
    const int gi = lo;
    const int ti = t16 - (gi ? IEND16[gi - 1] : 0);
    const int r0 = PSTART[gi] + ti * 16;
    const int nr = min(16, CNT[gi] - ti * 16);
    const int blk = (int)blockIdx.y;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int k = blk * 128 + 4 * lane;

    const uint2 sg_r = *reinterpret_cast<const uint2*>(a.su[gi * 3 + 0] + k);
    const uint2 su_r = *reinterpret_cast<const uint2*>(a.su[gi * 3 + 1] + k);
    const __half2 sg01 = *reinterpret_cast<const __half2*>(&sg_r.x), sg23 = *reinterpret_cast<const __half2*>(&sg_r.y);
    const __half2 su01 = *reinterpret_cast<const __half2*>(&su_r.x), su23 = *reinterpret_cast<const __half2*>(&su_r.y);
    const float fg0 = __low2float(sg01), fg1 = __high2float(sg01), fg2 = __low2float(sg23), fg3 = __high2float(sg23);
    const float fu0 = __low2float(su01), fu1 = __high2float(su01), fu2 = __low2float(su23), fu3 = __high2float(su23);

    for (int rr = warp; rr < 16; rr += 4) {
        if (rr < nr) {
            const int m = DST[r0 + rr] / S;
            const uint2 xr = *reinterpret_cast<const uint2*>(X + (size_t)m * ldx + k);
            const float x0 = bf_lo(xr.x), x1 = bf_hi(xr.x), x2 = bf_lo(xr.y), x3 = bf_hi(xr.y);
            float g0 = x0 * fg0, g1 = x1 * fg1, g2 = x2 * fg2, g3 = x3 * fg3;
            wht128(g0, g1, g2, g3, lane);
            __half2 og01 = __floats2half2_rn(g0 * RSQRT128, g1 * RSQRT128);
            __half2 og23 = __floats2half2_rn(g2 * RSQRT128, g3 * RSQRT128);
            sh_g[rr][2 * lane]     = *reinterpret_cast<uint32_t*>(&og01);
            sh_g[rr][2 * lane + 1] = *reinterpret_cast<uint32_t*>(&og23);

            float u0 = x0 * fu0, u1 = x1 * fu1, u2 = x2 * fu2, u3 = x3 * fu3;
            wht128(u0, u1, u2, u3, lane);
            __half2 ou01 = __floats2half2_rn(u0 * RSQRT128, u1 * RSQRT128);
            __half2 ou23 = __floats2half2_rn(u2 * RSQRT128, u3 * RSQRT128);
            sh_u[rr][2 * lane]     = *reinterpret_cast<uint32_t*>(&ou01);
            sh_u[rr][2 * lane + 1] = *reinterpret_cast<uint32_t*>(&ou23);
        } else {
            sh_g[rr][2 * lane] = 0u; sh_g[rr][2 * lane + 1] = 0u;
            sh_u[rr][2 * lane] = 0u; sh_u[rr][2 * lane + 1] = 0u;
        }
    }
    __syncthreads();

    const int KT = Kin / 16;
    const int rt = r0 >> 4;
    const int g = lane >> 2, t = lane & 3;
    uint4* xh0 = reinterpret_cast<uint4*>(XH);
    uint4* xh1 = reinterpret_cast<uint4*>(XH + (size_t)R * Kin);
#pragma unroll
    for (int kt_sub = warp; kt_sub < 8; kt_sub += 4) {
        const int c0 = kt_sub * 8 + t;
        const size_t off = ((size_t)rt * KT + (size_t)blk * 8 + kt_sub) * 32 + lane;
        xh0[off] = make_uint4(sh_g[g][c0], sh_g[g + 8][c0], sh_g[g][c0 + 4], sh_g[g + 8][c0 + 4]);
        xh1[off] = make_uint4(sh_u[g][c0], sh_u[g + 8][c0], sh_u[g][c0 + 4], sh_u[g + 8][c0 + 4]);
    }
}

void hy4_pair_rot(torch::Tensor x, int64_t S, torch::Tensor cnt, torch::Tensor pstart, torch::Tensor iend16,
                  torch::Tensor dst, torch::Tensor tr, torch::Tensor kb, torch::Tensor su, torch::Tensor sv,
                  torch::Tensor xh) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int R = (int)xh.size(1), Kin = (int)xh.size(2), G = (int)cnt.numel();
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.stride(1) == 1 && x.stride(0) % 4 == 0, "x bf16");
    TORCH_CHECK(xh.dtype() == torch::kHalf && xh.is_contiguous() && xh.size(0) == 2 && R % 16 == 0 && Kin % 128 == 0, "xh");
    if (R == 0) return;
    hy4_pair_rot_kernel<<<dim3(R / 16, Kin / 128), dim3(128), 0, st>>>(
        (const __nv_bfloat16*)x.data_ptr(), (int)x.stride(0), (int)S,
        (const int*)cnt.data_ptr(), (const int*)pstart.data_ptr(), (const int*)iend16.data_ptr(),
        (const int*)dst.data_ptr(), G, moe_args(tr, kb, su, sv), (__half*)xh.data_ptr(), R, Kin);
}

// Shared SMEM constants (HP5_RP=132, HP5_GSH_U32=68 -> 0-way SMEM bank conflicts on coalesced XD store)
constexpr int HP5_RP = 132, HP5_GSH_U32 = 68;

// ------------------------------------------------------------------- Variant Z: 256t (WN=2, WK=4, NTW=4, MT=4)
// Keeps 2-ahead n1/n2 prefetch + 4-tile A-reuse + 28/32 cp.async lanes; adds kb=35 hoisted dq8_frac35_fast,
// nr_tiles dead-MMA skip, split wn bar.sync in step=0..2, and coalesced SMEM-staged uint4 XD store.
template <int MT, bool OVERLAY_RED = true>
__device__ __forceinline__ void hy4_prefill_gemm_accum_35_z(
        const __half* __restrict__ xh, int Kin, const uint32_t* __restrict__ T, int ldt,
        int cb, int nr, int nr_tiles, uint32_t mask_bits, uint32_t* smem) {
    constexpr int TW = 28, WN = 2, WK = 4, ST = 3, NTW = 4;
    constexpr int SW = NTW * TW;  // 112 u32 = 28 uint4
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int i0, i1, i2, o0;
    hy4_dq35_init(lane, i0, i1, i2, o0);
    const int wn = warp % WN, wk = warp / WN;
    const int g = lane >> 2, t = lane & 3;
    uint32_t* stage = smem + (size_t)warp * ST * SW;
    float* red = reinterpret_cast<float*>(OVERLAY_RED ? smem : (smem + (size_t)WN * WK * ST * SW));
    const int KT = Kin / 16;
    const int per_w = (KT + WK - 1) / WK;
    const int k0 = min(KT, wk * per_w), k1 = min(KT, k0 + per_w);
    const int nt0 = cb * 8 + wn * NTW;

    float acc[MT][NTW][2][4];
#pragma unroll
    for (int a = 0; a < MT; ++a)
#pragma unroll
        for (int j = 0; j < NTW; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[a][j][h][c] = 0.f;

    auto issue = [&](int kt, int buf) {
        if (kt < k1 && lane < 28) {
            const uint4* src = reinterpret_cast<const uint4*>(T + ((size_t)kt * ldt + nt0) * TW);
            uint4* dst = reinterpret_cast<uint4*>(stage + buf * SW);
            cp_async16(dst + lane, src + lane);
        }
        cp_commit();
    };
    const uint4* xf = reinterpret_cast<const uint4*>(xh);
    uint4 n1[MT], n2[MT];
    auto load_x = [&](int kt, uint4* dst) {
#pragma unroll
        for (int a = 0; a < MT; ++a)
            dst[a] = (16 * a < nr) ? __ldg(xf + ((size_t)a * KT + kt) * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
    };
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) issue(k0 + s, s);
    if (k0 < k1) load_x(k0, n1);
    if (k0 + 1 < k1) load_x(k0 + 1, n2);

    for (int kt = k0; kt < k1; ++kt) {
        const int i = kt - k0;
        uint32_t xa[MT][4];
#pragma unroll
        for (int a = 0; a < MT; ++a) {
            const uint4 v = n1[a];
            const bool lo = (mask_bits >> (2 * a)) & 1u;
            const bool hi = (mask_bits >> (2 * a + 1)) & 1u;
            xa[a][0] = lo ? v.x : 0u; xa[a][1] = hi ? v.y : 0u; xa[a][2] = lo ? v.z : 0u; xa[a][3] = hi ? v.w : 0u;
            n1[a] = n2[a];
        }
        if (kt + 2 < k1) load_x(kt + 2, n2);
        issue(kt + ST - 1, (i + ST - 1) % ST);
        cp_wait<ST - 1>();
        __syncwarp();
        const uint32_t* buf = stage + (i % ST) * SW;
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
            FragB f0, f1;
            dq8_frac35_fast(buf + j * TW, i0, i1, i2, o0, f0, f1);
#pragma unroll
            for (int a = 0; a < MT; ++a) {
                mma(acc[a][j][0], xa[a][0], xa[a][1], xa[a][2], xa[a][3], f0.r[0], f0.r[1]);
                mma(acc[a][j][1], xa[a][0], xa[a][1], xa[a][2], xa[a][3], f1.r[0], f1.r[1]);
            }
        }
        __syncwarp();
    }
    cp_wait<0>();
    if constexpr (OVERLAY_RED) __syncthreads();
    const int bar_wn = wn + 1;
    for (int step = 0; step < WK; ++step) {
        if (wk == step) {
#pragma unroll
            for (int a = 0; a < MT; ++a) if (a < nr_tiles)
#pragma unroll
                for (int j = 0; j < NTW; ++j)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int col = (wn * NTW + j) * 16 + h * 8 + 2 * t;
                        float* lo = red + (16 * a + g) * HP5_RP + col;
                        float* hi = red + (16 * a + 8 + g) * HP5_RP + col;
                        if (step == 0) {
                            lo[0] = acc[a][j][h][0]; lo[1] = acc[a][j][h][1];
                            hi[0] = acc[a][j][h][2]; hi[1] = acc[a][j][h][3];
                        } else {
                            lo[0] += acc[a][j][h][0]; lo[1] += acc[a][j][h][1];
                            hi[0] += acc[a][j][h][2]; hi[1] += acc[a][j][h][3];
                        }
                    }
        }
        if (step + 1 < WK) asm volatile("bar.sync %0, 128;" :: "r"(bar_wn) : "memory");
        else __syncthreads();
    }
}

template <int MT>
__global__ void __launch_bounds__(256) hy4_prefill_gud_35_z_kernel(
        const __half* __restrict__ XH, int R, int H, int I,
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
    const int nr_tiles = (nr + 15) >> 4;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    uint32_t mask_bits = 0u;
#pragma unroll
    for (int aa = 0; aa < MT; ++aa) {
        if (16 * aa + g < nr)     mask_bits |= (1u << (2 * aa));
        if (16 * aa + 8 + g < nr) mask_bits |= (1u << (2 * aa + 1));
    }
    const int ldt = I / 16;
    const int n = cb * 128 + 4 * lane;
    float* red = reinterpret_cast<float*>(smem);
    uint32_t* gsh32 = smem + (size_t)16 * MT * HP5_RP;

    hy4_prefill_gemm_accum_35_z<MT>(XH + (size_t)r0 * H, H, a.tr[gi * 3 + 0], ldt, cb, nr, nr_tiles, mask_bits, smem);
    {
        const uint2 sv = *reinterpret_cast<const uint2*>(a.sv[gi * 3 + 0] + n);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
        for (int m = warp; m < nr; m += 8) {
            const float* rr = red + m * HP5_RP + 4 * lane;
            float v0 = rr[0], v1 = rr[1], v2 = rr[2], v3 = rr[3];
            wht128(v0, v1, v2, v3, lane);
            v0 = v0 * RSQRT128 * __low2float(s01);  v1 = v1 * RSQRT128 * __high2float(s01);
            v2 = v2 * RSQRT128 * __low2float(s23);  v3 = v3 * RSQRT128 * __high2float(s23);
            __nv_bfloat162 o01 = __floats2bfloat162_rn(v0, v1), o23 = __floats2bfloat162_rn(v2, v3);
            gsh32[m * HP5_GSH_U32 + 2 * lane]     = *reinterpret_cast<uint32_t*>(&o01);
            gsh32[m * HP5_GSH_U32 + 2 * lane + 1] = *reinterpret_cast<uint32_t*>(&o23);
        }
    }
    __syncthreads();

    hy4_prefill_gemm_accum_35_z<MT>(XH + ((size_t)R + r0) * H, H, a.tr[gi * 3 + 1], ldt, cb, nr, nr_tiles, mask_bits, smem);
    {
        const uint2 sv = *reinterpret_cast<const uint2*>(a.sv[gi * 3 + 1] + n);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
        const uint2 sr = *reinterpret_cast<const uint2*>(a.su[gi * 3 + 2] + n);
        const __half2 d01 = *reinterpret_cast<const __half2*>(&sr.x), d23 = *reinterpret_cast<const __half2*>(&sr.y);
        const int nr_pad = nr_tiles * 16;
        for (int m = warp; m < nr_pad; m += 8) {
            if (m < nr) {
                const float* rr = red + m * HP5_RP + 4 * lane;
                float u0 = rr[0], u1 = rr[1], u2 = rr[2], u3 = rr[3];
                wht128(u0, u1, u2, u3, lane);
                u0 = u0 * RSQRT128 * __low2float(s01);  u1 = u1 * RSQRT128 * __high2float(s01);
                u2 = u2 * RSQRT128 * __low2float(s23);  u3 = u3 * RSQRT128 * __high2float(s23);
                __nv_bfloat162 o01 = __floats2bfloat162_rn(u0, u1), o23 = __floats2bfloat162_rn(u2, u3);
                const uint32_t gx = gsh32[m * HP5_GSH_U32 + 2 * lane];
                const uint32_t gy = gsh32[m * HP5_GSH_U32 + 2 * lane + 1];
                const uint32_t ux = *reinterpret_cast<uint32_t*>(&o01);
                const uint32_t uy = *reinterpret_cast<uint32_t*>(&o23);
                float gv[4] = {bf_lo(gx), bf_hi(gx), bf_lo(gy), bf_hi(gy)};
                float uv[4] = {bf_lo(ux), bf_hi(ux), bf_lo(uy), bf_hi(uy)};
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
                __half2 h01 = __floats2half2_rn(w0 * RSQRT128, w1 * RSQRT128);
                __half2 h23 = __floats2half2_rn(w2 * RSQRT128, w3 * RSQRT128);
                gsh32[m * HP5_GSH_U32 + 2 * lane]     = *reinterpret_cast<uint32_t*>(&h01);
                gsh32[m * HP5_GSH_U32 + 2 * lane + 1] = *reinterpret_cast<uint32_t*>(&h23);
            } else {
                gsh32[m * HP5_GSH_U32 + 2 * lane]     = 0u;
                gsh32[m * HP5_GSH_U32 + 2 * lane + 1] = 0u;
            }
        }
    }
    __syncthreads();

    const int KT_d = I / 16;
    const int rt0 = r0 >> 4;
    uint4* xd4 = reinterpret_cast<uint4*>(XD);
    for (int tk = warp; tk < nr_tiles * 8; tk += 8) {
        const int aa = tk >> 3, kt_sub = tk & 7;
        const int c0 = kt_sub * 8 + t;
        const int row_lo = aa * 16 + g, row_hi = row_lo + 8;
        const size_t off = (((size_t)(rt0 + aa) * KT_d + (size_t)cb * 8 + kt_sub) * 32) + lane;
        xd4[off] = make_uint4(
            gsh32[row_lo * HP5_GSH_U32 + c0], gsh32[row_hi * HP5_GSH_U32 + c0],
            gsh32[row_lo * HP5_GSH_U32 + c0 + 4], gsh32[row_hi * HP5_GSH_U32 + c0 + 4]);
    }
}

void hy4_prefill_gud_35(torch::Tensor xh, torch::Tensor cnt, torch::Tensor pstart, torch::Tensor iend,
                        torch::Tensor tr, torch::Tensor kb, torch::Tensor su, torch::Tensor sv,
                        torch::Tensor xd, int64_t items, double lim) {
    const at::cuda::OptionalCUDAGuard guard(xh.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    constexpr int MT = 4;
    const int R = xh.size(1), H = xh.size(2), I = xd.size(2), G = cnt.numel();
    TORCH_CHECK(xh.dtype() == torch::kHalf && xh.is_contiguous() && xh.size(0) == 2 && R % 16 == 0 && H % 128 == 0, "xh");
    TORCH_CHECK(xd.dtype() == torch::kHalf && xd.is_contiguous() && xd.size(0) == 1 && xd.size(1) == R && I % 128 == 0, "xd");
    if (items == 0) return;
    constexpr size_t red_bytes = (size_t)16 * MT * HP5_RP * 4;       // 33,792 B
    constexpr size_t gsh_bytes = (size_t)16 * MT * HP5_GSH_U32 * 4;  // 17,408 B
    constexpr size_t smem = red_bytes + gsh_bytes;                    // 51,200 B (50.0 KiB)
    const float clim = lim > 0.0 ? (float)at::BFloat16((float)lim) : 0.0f;
    auto kern = hy4_prefill_gud_35_z_kernel<MT>;
    static bool attr_z = false;
    if (!attr_z) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        attr_z = true;
    }
    kern<<<dim3((int)(items * (I / 128))), dim3(256), smem, st>>>(
        (const __half*)xh.data_ptr(), R, H, I, (const int*)cnt.data_ptr(), (const int*)pstart.data_ptr(),
        (const int*)iend.data_ptr(), G, moe_args(tr, kb, su, sv), (__half*)xd.data_ptr(), clim);
}

// ------------------------------------------------------------------- SPD-374: Fused prefill EXL3 input rotations (0-bit diff)
// Matches exl3.cu::rot_in_kernel / rot_in_silu_kernel, K_._mul_sigmoid, and fn_moe_combine bit-for-bit.

__global__ void __launch_bounds__(128) hy4_rot_in_multi_kernel(
        const __nv_bfloat16* __restrict__ X, int ldx,
        const __half* __restrict__ SUH0, const __half* __restrict__ SUH1, const __half* __restrict__ SUH2,
        __half* __restrict__ XH0, __half* __restrict__ XH1, __half* __restrict__ XH2, int M, int Kin) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int blk = blockIdx.x * 4 + warp;
    if (blk * 128 >= Kin) return;
    const int m = blockIdx.y;
    const int k = blk * 128 + 4 * lane;
    const uint2 xr = *reinterpret_cast<const uint2*>(X + (size_t)m * ldx + k);
    const float x0 = bf_lo(xr.x), x1 = bf_hi(xr.x), x2 = bf_lo(xr.y), x3 = bf_hi(xr.y);
    auto do_one = [&](const __half* suh, __half* xh) {
        const uint2 sr = *reinterpret_cast<const uint2*>(suh + k);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x), s23 = *reinterpret_cast<const __half2*>(&sr.y);
        float v0 = x0 * __low2float(s01), v1 = x1 * __high2float(s01);
        float v2 = x2 * __low2float(s23), v3 = x3 * __high2float(s23);
        wht128(v0, v1, v2, v3, lane);
        __half2 o01 = __floats2half2_rn(v0 * RSQRT128, v1 * RSQRT128);
        __half2 o23 = __floats2half2_rn(v2 * RSQRT128, v3 * RSQRT128);
        uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
        *reinterpret_cast<uint2*>(xh + (size_t)m * Kin + k) = o;
    };
    do_one(SUH0, XH0);
    do_one(SUH1, XH1);
    if (SUH2 != nullptr) do_one(SUH2, XH2);
}

__global__ void __launch_bounds__(128) hy4_mul_sigmoid_rot_in_kernel(
        const __nv_bfloat16* __restrict__ X, int ldx, const __nv_bfloat16* __restrict__ G, int ldg,
        const __half* __restrict__ SUH, __half* __restrict__ XH, int M, int Kin) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int blk = blockIdx.x * 4 + warp;
    if (blk * 128 >= Kin) return;
    const int m = blockIdx.y;
    const int k = blk * 128 + 4 * lane;
    const uint2 xr = *reinterpret_cast<const uint2*>(X + (size_t)m * ldx + k);
    const uint2 gr = *reinterpret_cast<const uint2*>(G + (size_t)m * ldg + k);
    const uint2 sr = *reinterpret_cast<const uint2*>(SUH + k);
    float xv[4] = {bf_lo(xr.x), bf_hi(xr.x), bf_lo(xr.y), bf_hi(xr.y)};
    float gv[4] = {bf_lo(gr.x), bf_hi(gr.x), bf_lo(gr.y), bf_hi(gr.y)};
    float v[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float sg = bfr(__fdiv_rn(1.0f, 1.0f + ::expf(-gv[e])));
        v[e] = bfr(xv[e] * sg);
    }
    const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x), s23 = *reinterpret_cast<const __half2*>(&sr.y);
    float v0 = v[0] * __low2float(s01), v1 = v[1] * __high2float(s01);
    float v2 = v[2] * __low2float(s23), v3 = v[3] * __high2float(s23);
    wht128(v0, v1, v2, v3, lane);
    __half2 o01 = __floats2half2_rn(v0 * RSQRT128, v1 * RSQRT128);
    __half2 o23 = __floats2half2_rn(v2 * RSQRT128, v3 * RSQRT128);
    uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
    *reinterpret_cast<uint2*>(XH + (size_t)m * Kin + k) = o;
}

__global__ void __launch_bounds__(128) hy4_silu_mul_rot_in_kernel(
        const __nv_bfloat16* __restrict__ G, int ldg, const __nv_bfloat16* __restrict__ U, int ldu,
        const __half* __restrict__ SUH, __half* __restrict__ XH, int M, int Kin) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int blk = blockIdx.x * 4 + warp;
    if (blk * 128 >= Kin) return;
    const int m = blockIdx.y;
    const int k = blk * 128 + 4 * lane;
    const uint2 gr = *reinterpret_cast<const uint2*>(G + (size_t)m * ldg + k);
    const uint2 ur = *reinterpret_cast<const uint2*>(U + (size_t)m * ldu + k);
    const uint2 sr = *reinterpret_cast<const uint2*>(SUH + k);
    float gv[4] = {bf_lo(gr.x), bf_hi(gr.x), bf_lo(gr.y), bf_hi(gr.y)};
    float uv[4] = {bf_lo(ur.x), bf_hi(ur.x), bf_lo(ur.y), bf_hi(ur.y)};
    float v[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float sl = bfr(__fdiv_rn(gv[e], 1.0f + ::expf(-gv[e])));
        v[e] = bfr(sl * uv[e]);
    }
    const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x), s23 = *reinterpret_cast<const __half2*>(&sr.y);
    float v0 = v[0] * __low2float(s01), v1 = v[1] * __high2float(s01);
    float v2 = v[2] * __low2float(s23), v3 = v[3] * __high2float(s23);
    wht128(v0, v1, v2, v3, lane);
    __half2 o01 = __floats2half2_rn(v0 * RSQRT128, v1 * RSQRT128);
    __half2 o23 = __floats2half2_rn(v2 * RSQRT128, v3 * RSQRT128);
    uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
    *reinterpret_cast<uint2*>(XH + (size_t)m * Kin + k) = o;
}

__global__ void __launch_bounds__(128) hy4_combine_rot_prefill_kernel(
        const float* __restrict__ YD, const int* __restrict__ IDS, const float* __restrict__ WTS, int S,
        const __half* __restrict__ SUH, __half* __restrict__ XH, int M, int Kin) {
    __shared__ int ord[64];
    const int m = blockIdx.y;
    if (threadIdx.x < S) {
        const int e = IDS[m * S + threadIdx.x];
        int r = 0;
        for (int s = 0; s < S; ++s) r += IDS[m * S + s] < e || (IDS[m * S + s] == e && s < (int)threadIdx.x);
        ord[r] = threadIdx.x;
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int blk = blockIdx.x * 4 + warp;
    if (blk * 128 >= Kin) return;
    const int k = blk * 128 + 4 * lane;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int r = 0; r < S; ++r) {
        const int s = ord[r];
        const float w = WTS[m * S + s];
        const float4 y4 = *reinterpret_cast<const float4*>(YD + (size_t)(m * S + s) * Kin + k);
        a0 = fmaf(w, y4.x, a0);
        a1 = fmaf(w, y4.y, a1);
        a2 = fmaf(w, y4.z, a2);
        a3 = fmaf(w, y4.w, a3);
    }
    const uint2 sr = *reinterpret_cast<const uint2*>(SUH + k);
    const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x), s23 = *reinterpret_cast<const __half2*>(&sr.y);
    float v0 = bfr(a0) * __low2float(s01), v1 = bfr(a1) * __high2float(s01);
    float v2 = bfr(a2) * __low2float(s23), v3 = bfr(a3) * __high2float(s23);
    wht128(v0, v1, v2, v3, lane);
    __half2 o01 = __floats2half2_rn(v0 * RSQRT128, v1 * RSQRT128);
    __half2 o23 = __floats2half2_rn(v2 * RSQRT128, v3 * RSQRT128);
    uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
    *reinterpret_cast<uint2*>(XH + (size_t)m * Kin + k) = o;
}

void hy4_rot_in_multi(torch::Tensor x, torch::Tensor suh0, torch::Tensor suh1, c10::optional<torch::Tensor> suh2,
                      torch::Tensor xh0, torch::Tensor xh1, c10::optional<torch::Tensor> xh2) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)x.size(0), Kin = (int)x.size(1);
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.stride(1) == 1 && x.stride(0) % 4 == 0 && Kin % 128 == 0, "x");
    TORCH_CHECK(suh0.dtype() == torch::kHalf && suh0.is_contiguous() && suh0.numel() == Kin, "suh0");
    TORCH_CHECK(suh1.dtype() == torch::kHalf && suh1.is_contiguous() && suh1.numel() == Kin, "suh1");
    TORCH_CHECK(xh0.dtype() == torch::kHalf && xh0.is_contiguous() && xh0.numel() == (int64_t)M * Kin, "xh0");
    TORCH_CHECK(xh1.dtype() == torch::kHalf && xh1.is_contiguous() && xh1.numel() == (int64_t)M * Kin, "xh1");
    const __half* s2 = nullptr;
    __half* h2 = nullptr;
    if (suh2.has_value() && xh2.has_value()) {
        TORCH_CHECK(suh2->dtype() == torch::kHalf && suh2->is_contiguous() && suh2->numel() == Kin, "suh2");
        TORCH_CHECK(xh2->dtype() == torch::kHalf && xh2->is_contiguous() && xh2->numel() == (int64_t)M * Kin, "xh2");
        s2 = (const __half*)suh2->data_ptr();
        h2 = (__half*)xh2->data_ptr();
    }
    if (M == 0) return;
    hy4_rot_in_multi_kernel<<<dim3((Kin / 128 + 3) / 4, M), dim3(128), 0, st>>>(
        (const __nv_bfloat16*)x.data_ptr(), (int)x.stride(0),
        (const __half*)suh0.data_ptr(), (const __half*)suh1.data_ptr(), s2,
        (__half*)xh0.data_ptr(), (__half*)xh1.data_ptr(), h2, M, Kin);
}

void hy4_mul_sigmoid_rot_in(torch::Tensor x, torch::Tensor g, torch::Tensor suh, torch::Tensor xh) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)x.size(0), Kin = (int)x.size(1);
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.stride(1) == 1 && x.stride(0) % 4 == 0 && Kin % 128 == 0, "x");
    TORCH_CHECK(g.dtype() == torch::kBFloat16 && g.dim() == 2 && g.stride(1) == 1 && g.stride(0) % 4 == 0 && g.size(0) == M && g.size(1) == Kin, "g");
    TORCH_CHECK(suh.dtype() == torch::kHalf && suh.is_contiguous() && suh.numel() == Kin, "suh");
    TORCH_CHECK(xh.dtype() == torch::kHalf && xh.is_contiguous() && xh.numel() == (int64_t)M * Kin, "xh");
    if (M == 0) return;
    hy4_mul_sigmoid_rot_in_kernel<<<dim3((Kin / 128 + 3) / 4, M), dim3(128), 0, st>>>(
        (const __nv_bfloat16*)x.data_ptr(), (int)x.stride(0),
        (const __nv_bfloat16*)g.data_ptr(), (int)g.stride(0),
        (const __half*)suh.data_ptr(), (__half*)xh.data_ptr(), M, Kin);
}

void hy4_silu_mul_rot_in(torch::Tensor g, torch::Tensor u, torch::Tensor suh, torch::Tensor xh) {
    const at::cuda::OptionalCUDAGuard guard(g.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)g.size(0), Kin = (int)g.size(1);
    TORCH_CHECK(g.dtype() == torch::kBFloat16 && g.dim() == 2 && g.stride(1) == 1 && g.stride(0) % 4 == 0 && Kin % 128 == 0, "g");
    TORCH_CHECK(u.dtype() == torch::kBFloat16 && u.dim() == 2 && u.stride(1) == 1 && u.stride(0) % 4 == 0 && u.size(0) == M && u.size(1) == Kin, "u");
    TORCH_CHECK(suh.dtype() == torch::kHalf && suh.is_contiguous() && suh.numel() == Kin, "suh");
    TORCH_CHECK(xh.dtype() == torch::kHalf && xh.is_contiguous() && xh.numel() == (int64_t)M * Kin, "xh");
    if (M == 0) return;
    hy4_silu_mul_rot_in_kernel<<<dim3((Kin / 128 + 3) / 4, M), dim3(128), 0, st>>>(
        (const __nv_bfloat16*)g.data_ptr(), (int)g.stride(0),
        (const __nv_bfloat16*)u.data_ptr(), (int)u.stride(0),
        (const __half*)suh.data_ptr(), (__half*)xh.data_ptr(), M, Kin);
}

void hy4_combine_rot_prefill(torch::Tensor yd, torch::Tensor ids, torch::Tensor wts,
                             torch::Tensor suh, torch::Tensor xh) {
    const at::cuda::OptionalCUDAGuard guard(yd.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)ids.size(0), S = (int)ids.size(1), Kin = (int)yd.size(1);
    TORCH_CHECK(yd.dtype() == torch::kFloat && yd.is_contiguous() && yd.size(0) == (int64_t)M * S && Kin % 128 == 0, "yd");
    TORCH_CHECK(ids.dtype() == torch::kInt && ids.is_contiguous() && wts.dtype() == torch::kFloat && wts.is_contiguous() && S <= 64, "ids/wts");
    TORCH_CHECK(suh.dtype() == torch::kHalf && suh.is_contiguous() && suh.numel() == Kin, "suh");
    TORCH_CHECK(xh.dtype() == torch::kHalf && xh.is_contiguous() && xh.numel() == (int64_t)M * Kin, "xh");
    if (M == 0) return;
    hy4_combine_rot_prefill_kernel<<<dim3((Kin / 128 + 3) / 4, M), dim3(128), 0, st>>>(
        (const float*)yd.data_ptr(), (const int*)ids.data_ptr(), (const float*)wts.data_ptr(), S,
        (const __half*)suh.data_ptr(), (__half*)xh.data_ptr(), M, Kin);
}
