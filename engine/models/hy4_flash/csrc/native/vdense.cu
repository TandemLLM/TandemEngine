
// Non-PDL plain launcher for Hy4 kernels that do not emit griddepcontrol.wait (hy4_zmat, hy4_moe_prefill).
template <typename... KArgs, typename... Args>
static void hy4_launch_plain(void (*k)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = st;
    cudaError_t e = cudaLaunchKernelEx(&cfg, k, static_cast<KArgs>(args)...);
    TORCH_CHECK(e == cudaSuccess, "hy4_native launch: ", cudaGetErrorString(e));
}

// ------------------------------------------------------------------- Hy4-flash: the value half, packed
// The attention's value half is a slice of kv_b_proj's output columns a head: head h owns columns
// [h per + off, h per + off + V) and reads its own input row (the head's weighted latent sum). One CTA a
// (128-column block of the head's slice, row and head): dense_body's arithmetic on that block with the head's
// input (the rotation with suh, RowGemm over all of K, the warp partials added in warp order, the output
// rotation and svh), and only the head's columns are written. A block two heads share is computed once for
// each, with each one's input. grid (NB, M heads): block j of the head's slice; a head with fewer blocks
// leaves the last CTA idle. A row's bytes do not depend on the rows beside it.
template <int KB, int ST, int WARPS>
__global__ void __launch_bounds__(32 * WARPS) hy4_vdense_kernel(const __nv_bfloat16* __restrict__ X, int ldx,
        const uint32_t* __restrict__ T, int ldt, const __half* __restrict__ SUH, const __half* __restrict__ SVH,
        __nv_bfloat16* __restrict__ Y, int ldy, int heads, int Kin, int per, int off, int V) {
    extern __shared__ uint32_t smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int mh = blockIdx.y, h = mh % heads;
    const int c0 = h * per + off;
    const int cb = c0 / 128 + (int)blockIdx.x;
    if (cb * 128 >= c0 + V) { pdl_wait(); pdl_trigger(); return; }
    __half* xh = reinterpret_cast<__half*>(smem);                          // [Kin]
    float* red = reinterpret_cast<float*>(smem + Kin / 2);                 // [WARPS][128]
    RowGemm<KB, ST, WARPS> rg(T, ldt, cb, 0, Kin / 16, smem + Kin / 2 + WARPS * 128);
    rg.issue_first();                                  // the weights do not depend on the predecessor
    pdl_wait();
    pdl_trigger();
    for (int blk = warp; blk < Kin / 128; blk += WARPS) {
        const int k = blk * 128 + 4 * lane;
        const uint2 xr = *reinterpret_cast<const uint2*>(X + (size_t)mh * ldx + k);
        const uint2 sr = *reinterpret_cast<const uint2*>(SUH + k);
        float v0 = __uint_as_float(xr.x << 16), v1 = __uint_as_float(xr.x & 0xffff0000u);
        float v2 = __uint_as_float(xr.y << 16), v3 = __uint_as_float(xr.y & 0xffff0000u);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x), s23 = *reinterpret_cast<const __half2*>(&sr.y);
        v0 *= __low2float(s01); v1 *= __high2float(s01); v2 *= __low2float(s23); v3 *= __high2float(s23);
        wht128(v0, v1, v2, v3, lane);
        __half2 o01 = __floats2half2_rn(v0 * RSQRT128, v1 * RSQRT128);
        __half2 o23 = __floats2half2_rn(v2 * RSQRT128, v3 * RSQRT128);
        uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
        *reinterpret_cast<uint2*>(xh + k) = o;
    }
    __syncthreads();
    rg.run(xh, red);
    if (warp == 0) {
        float v0, v1, v2, v3;
        red_rot<WARPS>(red, lane, v0, v1, v2, v3);
        const int n = cb * 128 + 4 * lane, col = n - c0;
        if (col >= 0 && col < V) {
            const uint2 sv = *reinterpret_cast<const uint2*>(SVH + n);
            const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
            v0 = v0 * RSQRT128 * __low2float(s01);  v1 = v1 * RSQRT128 * __high2float(s01);
            v2 = v2 * RSQRT128 * __low2float(s23);  v3 = v3 * RSQRT128 * __high2float(s23);
            __nv_bfloat162 o01 = __floats2bfloat162_rn(v0, v1), o23 = __floats2bfloat162_rn(v2, v3);
            uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
            *reinterpret_cast<uint2*>(Y + (size_t)mh * ldy + col) = o;
        }
    }
}

template <int KB, int ST, int WARPS>
__global__ void __launch_bounds__(32 * WARPS) hy4_vdense_rows_kernel(const __nv_bfloat16* __restrict__ X, int ldx,
        const uint32_t* __restrict__ T, int ldt, const __half* __restrict__ SUH, const __half* __restrict__ SVH,
        __nv_bfloat16* __restrict__ Y, int ldy, int M, int heads, int Kin, int per, int off, int V) {
    extern __shared__ uint32_t smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int h = (int)blockIdx.y % heads;
    const int grp = (int)blockIdx.y / heads;
    const int r0 = grp * 16;
    const int R = min(16, M - r0);
    const int c0 = h * per + off;
    const int cb = c0 / 128 + (int)blockIdx.x;
    if (cb * 128 >= c0 + V) { pdl_wait(); pdl_trigger(); return; }
    __half* xh = reinterpret_cast<__half*>(smem);                          // [R][Kin]
    RowGemm<KB, ST, WARPS> rg(T, ldt, cb, 0, Kin / 16, smem + (size_t)R * Kin / 2);
    rg.issue_first();
    pdl_wait();
    pdl_trigger();
    const int nblk = Kin / 128;
    for (int idx = warp; idx < R * nblk; idx += WARPS) {
        const int r = idx / nblk, blk = idx % nblk;
        const int k = blk * 128 + 4 * lane;
        const size_t mh = (size_t)(r0 + r) * heads + h;
        const uint2 xr = *reinterpret_cast<const uint2*>(X + mh * ldx + k);
        const uint2 sr = *reinterpret_cast<const uint2*>(SUH + k);
        float v0 = __uint_as_float(xr.x << 16), v1 = __uint_as_float(xr.x & 0xffff0000u);
        float v2 = __uint_as_float(xr.y << 16), v3 = __uint_as_float(xr.y & 0xffff0000u);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x), s23 = *reinterpret_cast<const __half2*>(&sr.y);
        v0 *= __low2float(s01); v1 *= __high2float(s01); v2 *= __low2float(s23); v3 *= __high2float(s23);
        wht128(v0, v1, v2, v3, lane);
        __half2 o01 = __floats2half2_rn(v0 * RSQRT128, v1 * RSQRT128);
        __half2 o23 = __floats2half2_rn(v2 * RSQRT128, v3 * RSQRT128);
        uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
        *reinterpret_cast<uint2*>(xh + (size_t)r * Kin + k) = o;
    }
    __syncthreads();
    const bool lo = g < R, hi = g + 8 < R;
    const uint32_t* pa = reinterpret_cast<const uint32_t*>(xh + (size_t)(lo ? g : 0) * Kin + 2 * t);
    const uint32_t* pb = reinterpret_cast<const uint32_t*>(xh + (size_t)(hi ? g + 8 : 0) * Kin + 2 * t);
    float acc[8][2][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[j][hh][c] = 0.f;
    for (int kt = rg.k0; kt < rg.k1; ++kt) {
        const int i = kt - rg.k0;
        const uint32_t a0 = lo ? pa[kt * 8] : 0u;
        const uint32_t a1 = hi ? pb[kt * 8] : 0u;
        const uint32_t a2 = lo ? pa[kt * 8 + 4] : 0u;
        const uint32_t a3 = hi ? pb[kt * 8 + 4] : 0u;
        rg.issue(kt + ST - 1, (i + ST - 1) % ST);
        cp_wait<ST - 1>();
        __syncwarp();
        const uint32_t* buf = rg.stage + (i % ST) * rg.SW;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            FragB f0, f1;
            dq_tile<KB>(buf + j * rg.TW, lane * 8, f0, f1);
            mma(acc[j][0], a0, a1, a2, a3, f0.r[0], f0.r[1]);
            mma(acc[j][1], a0, a1, a2, a3, f1.r[0], f1.r[1]);
        }
        __syncwarp();
    }
    cp_wait<0>();
    __syncthreads();
    float* red = reinterpret_cast<float*>(smem);
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int col = j * 16 + hh * 8 + 2 * t;
            if (lo) {
                red[((size_t)warp * R + g) * 128 + col] = acc[j][hh][0];
                red[((size_t)warp * R + g) * 128 + col + 1] = acc[j][hh][1];
            }
            if (hi) {
                red[((size_t)warp * R + g + 8) * 128 + col] = acc[j][hh][2];
                red[((size_t)warp * R + g + 8) * 128 + col + 1] = acc[j][hh][3];
            }
        }
    __syncthreads();
    const int n = cb * 128 + 4 * lane, col = n - c0;
    const uint2 sv = *reinterpret_cast<const uint2*>(SVH + n);
    const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
    for (int r = warp; r < R; r += WARPS) {
        float v0, v1, v2, v3;
        red_rot_row<WARPS>(red, r, lane, v0, v1, v2, v3, R);
        if (col >= 0 && col < V) {
            v0 = v0 * RSQRT128 * __low2float(s01);  v1 = v1 * RSQRT128 * __high2float(s01);
            v2 = v2 * RSQRT128 * __low2float(s23);  v3 = v3 * RSQRT128 * __high2float(s23);
            __nv_bfloat162 o01 = __floats2bfloat162_rn(v0, v1), o23 = __floats2bfloat162_rn(v2, v3);
            uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
            const size_t mh = (size_t)(r0 + r) * heads + h;
            *reinterpret_cast<uint2*>(Y + mh * ldy + col) = o;
        }
    }
}

template <int KB, int ST, int WARPS, int MT>
__global__ void __launch_bounds__(32 * WARPS) hy4_vdense_rows_wide_kernel(const __nv_bfloat16* __restrict__ X, int ldx,
        const uint32_t* __restrict__ T, int ldt, const __half* __restrict__ SUH, const __half* __restrict__ SVH,
        __nv_bfloat16* __restrict__ Y, int ldy, int M, int heads, int Kin, int per, int off, int V) {
    extern __shared__ uint32_t smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int h = (int)blockIdx.y % heads;
    const int grp = (int)blockIdx.y / heads;
    constexpr int MSTEP = 16 * MT;
    const int r_base = grp * MSTEP;
    const int Rtot = min(MSTEP, M - r_base);
    const int c0 = h * per + off;
    const int cb = c0 / 128 + (int)blockIdx.x;
    if (cb * 128 >= c0 + V) { pdl_wait(); pdl_trigger(); return; }
    __half* xh = reinterpret_cast<__half*>(smem);                          // [Rtot][Kin]
    RowGemm<KB, ST, WARPS> rg(T, ldt, cb, 0, Kin / 16, smem + (size_t)Rtot * Kin / 2);
    rg.issue_first();
    pdl_wait();
    pdl_trigger();
    const int nblk = Kin / 128;
    for (int idx = warp; idx < Rtot * nblk; idx += WARPS) {
        const int r = idx / nblk, blk = idx % nblk;
        const int k = blk * 128 + 4 * lane;
        const size_t mh = (size_t)(r_base + r) * heads + h;
        const uint2 xr = *reinterpret_cast<const uint2*>(X + mh * ldx + k);
        const uint2 sr = *reinterpret_cast<const uint2*>(SUH + k);
        float v0 = __uint_as_float(xr.x << 16), v1 = __uint_as_float(xr.x & 0xffff0000u);
        float v2 = __uint_as_float(xr.y << 16), v3 = __uint_as_float(xr.y & 0xffff0000u);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x), s23 = *reinterpret_cast<const __half2*>(&sr.y);
        v0 *= __low2float(s01); v1 *= __high2float(s01); v2 *= __low2float(s23); v3 *= __high2float(s23);
        wht128(v0, v1, v2, v3, lane);
        __half2 o01 = __floats2half2_rn(v0 * RSQRT128, v1 * RSQRT128);
        __half2 o23 = __floats2half2_rn(v2 * RSQRT128, v3 * RSQRT128);
        uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
        *reinterpret_cast<uint2*>(xh + (size_t)r * Kin + k) = o;
    }
    __syncthreads();
    const uint32_t* xh_u32 = reinterpret_cast<const uint32_t*>(xh);
    const size_t xh_rs = (size_t)(Kin >> 1);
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
            for (int hh = 0; hh < 2; ++hh)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[mt][j][hh][c] = 0.f;
    for (int kt = rg.k0; kt < rg.k1; ++kt) {
        const int i = kt - rg.k0;
        const size_t koff = (size_t)kt * 8 + t;
        uint32_t a0[MT], a1[MT], a2[MT], a3[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const size_t rlo = (size_t)(mt * 16 + g) * xh_rs + koff;
            const size_t rhi = (size_t)(mt * 16 + g + 8) * xh_rs + koff;
            a0[mt] = lo[mt] ? xh_u32[rlo] : 0u;
            a1[mt] = hi[mt] ? xh_u32[rhi] : 0u;
            a2[mt] = lo[mt] ? xh_u32[rlo + 4] : 0u;
            a3[mt] = hi[mt] ? xh_u32[rhi + 4] : 0u;
        }
        rg.issue(kt + ST - 1, (i + ST - 1) % ST);
        cp_wait<ST - 1>();
        __syncwarp();
        const uint32_t* buf = rg.stage + (i % ST) * rg.SW;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            FragB f0, f1;
            dq_tile<KB>(buf + j * rg.TW, lane * 8, f0, f1);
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
    const int n = cb * 128 + 4 * lane, col = n - c0;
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
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const int rcol = j * 16 + hh * 8 + 2 * t;
                    if (mlo) {
                        red[((size_t)warp * R + g) * 128 + rcol] = acc[mt][j][hh][0];
                        red[((size_t)warp * R + g) * 128 + rcol + 1] = acc[mt][j][hh][1];
                    }
                    if (mhi) {
                        red[((size_t)warp * R + g + 8) * 128 + rcol] = acc[mt][j][hh][2];
                        red[((size_t)warp * R + g + 8) * 128 + rcol + 1] = acc[mt][j][hh][3];
                    }
                }
            __syncthreads();
            for (int r = warp; r < R; r += WARPS) {
                float v0, v1, v2, v3;
                red_rot_row<WARPS>(red, r, lane, v0, v1, v2, v3, R);
                if (col >= 0 && col < V) {
                    v0 = v0 * RSQRT128 * __low2float(s01);  v1 = v1 * RSQRT128 * __high2float(s01);
                    v2 = v2 * RSQRT128 * __low2float(s23);  v3 = v3 * RSQRT128 * __high2float(s23);
                    __nv_bfloat162 o01 = __floats2bfloat162_rn(v0, v1), o23 = __floats2bfloat162_rn(v2, v3);
                    uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
                    const size_t mh = (size_t)(r0 + r) * heads + h;
                    *reinterpret_cast<uint2*>(Y + mh * ldy + col) = o;
                }
            }
        }
    }
}

template <int KB>
static void hy4_vdense_launch(const torch::Tensor& x, const torch::Tensor& t, const torch::Tensor& suh,
                              const torch::Tensor& svh, torch::Tensor& y, int heads, int per, int off, cudaStream_t st) {
    constexpr int ST = 3, WARPS = 8, TW = tile_u32(KB);
    const int MH = x.size(0), M = MH / heads, Kin = x.size(1), V = y.size(1);
    if (M > 32 && (M <= 48 || M > 64)) {
        const int Rmax = min(48, M);
        const size_t s1 = (size_t)(Rmax * Kin / 2) * 4 + (size_t)WARPS * ST * 8 * TW * 4;
        const size_t s2 = (size_t)WARPS * 16 * 128 * 4;
        const size_t smem_r = s1 > s2 ? s1 : s2;
        if (smem_r <= 96 * 1024) {
            auto kern = hy4_vdense_rows_wide_kernel<KB, ST, WARPS, 3>;
            static bool attr_w3 = false;
            if (!attr_w3) {
                cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
                attr_w3 = true;
            }
            const int MG = (M + 47) / 48;
            launch(kern, dim3((V + 127) / 128 + 1, MG * heads), dim3(32 * WARPS), smem_r, st,
                (const __nv_bfloat16*)x.data_ptr(), (int)x.stride(0), (const uint32_t*)t.data_ptr(),
                (int)(t.stride(0) / t.stride(1)), (const __half*)suh.data_ptr(), (const __half*)svh.data_ptr(),
                (__nv_bfloat16*)y.data_ptr(), (int)y.stride(0), M, heads, Kin, per, off, V);
            return;
        }
    }
    if (M > 16) {
        const int Rmax = min(32, M);
        const size_t s1 = (size_t)(Rmax * Kin / 2) * 4 + (size_t)WARPS * ST * 8 * TW * 4;
        const size_t s2 = (size_t)WARPS * 16 * 128 * 4;
        const size_t smem_r = s1 > s2 ? s1 : s2;
        if (smem_r <= 96 * 1024) {
            auto kern = hy4_vdense_rows_wide_kernel<KB, ST, WARPS, 2>;
            static bool attr_w2 = false;
            if (!attr_w2) {
                cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
                attr_w2 = true;
            }
            const int MG = (M + 31) / 32;
            launch(kern, dim3((V + 127) / 128 + 1, MG * heads), dim3(32 * WARPS), smem_r, st,
                (const __nv_bfloat16*)x.data_ptr(), (int)x.stride(0), (const uint32_t*)t.data_ptr(),
                (int)(t.stride(0) / t.stride(1)), (const __half*)suh.data_ptr(), (const __half*)svh.data_ptr(),
                (__nv_bfloat16*)y.data_ptr(), (int)y.stride(0), M, heads, Kin, per, off, V);
            return;
        }
    }
    if (M > 1) {
        const int Rmax = min(16, M);
        const size_t s1 = (size_t)(Rmax * Kin / 2) * 4 + (size_t)WARPS * ST * 8 * TW * 4;
        const size_t s2 = (size_t)WARPS * Rmax * 128 * 4;
        const size_t smem_r = s1 > s2 ? s1 : s2;
        if (smem_r <= 96 * 1024) {
            auto kern = hy4_vdense_rows_kernel<KB, ST, WARPS>;
            static bool attr_r = false;
            if (!attr_r) {
                cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
                attr_r = true;
            }
            const int MG = (M + 15) / 16;
            launch(kern, dim3((V + 127) / 128 + 1, MG * heads), dim3(32 * WARPS), smem_r, st,
                (const __nv_bfloat16*)x.data_ptr(), (int)x.stride(0), (const uint32_t*)t.data_ptr(),
                (int)(t.stride(0) / t.stride(1)), (const __half*)suh.data_ptr(), (const __half*)svh.data_ptr(),
                (__nv_bfloat16*)y.data_ptr(), (int)y.stride(0), M, heads, Kin, per, off, V);
            return;
        }
    }
    const size_t smem = (size_t)(Kin / 2 + WARPS * 128) * 4 + (size_t)WARPS * ST * 8 * TW * 4;
    auto kern = hy4_vdense_kernel<KB, ST, WARPS>;
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        attr = true;
    }
    launch(kern, dim3((V + 127) / 128 + 1, MH), dim3(32 * WARPS), smem, st,
        (const __nv_bfloat16*)x.data_ptr(), (int)x.stride(0), (const uint32_t*)t.data_ptr(),
        (int)(t.stride(0) / t.stride(1)), (const __half*)suh.data_ptr(), (const __half*)svh.data_ptr(),
        (__nv_bfloat16*)y.data_ptr(), (int)y.stride(0), heads, Kin, per, off, V);
}

// x [M heads, Kin] bf16 (row m, head h at m heads + h) through head h's V columns of the packed projection
// -> y [M heads, V] bf16
void hy4_vdense(torch::Tensor x, torch::Tensor t, torch::Tensor suh, torch::Tensor svh, torch::Tensor y,
                int64_t heads, int64_t per, int64_t off) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.stride(1) == 1 && x.stride(0) % 4 == 0, "x bf16 [M heads, Kin]");
    TORCH_CHECK(t.dtype() == torch::kInt16 && t.dim() == 3 && t.stride(2) == 1 && t.stride(1) == t.size(2) && t.size(2) % 16 == 0,
                "trellis [Kin/16, N/16, 16 K] with dense tiles at a whole rate");
    const int kb = (int)(t.size(2) / 16);
    const int Kin = x.size(1), N = t.size(1) * 16, V = y.size(1);
    TORCH_CHECK(t.size(0) * 16 == Kin && N % 128 == 0 && Kin % 128 == 0, "shapes");
    TORCH_CHECK(suh.dtype() == torch::kHalf && suh.is_contiguous() && suh.numel() == Kin, "suh fp16 [Kin]");
    TORCH_CHECK(svh.dtype() == torch::kHalf && svh.numel() == N, "svh");
    TORCH_CHECK(heads >= 1 && x.size(0) % heads == 0 && heads * per == N && off >= 0 && off + V <= per, "heads of `per` columns, V from `off`");
    TORCH_CHECK(per % 4 == 0 && off % 4 == 0 && V % 4 == 0, "a head's slice starts and ends on four columns");
    TORCH_CHECK(y.dtype() == torch::kBFloat16 && y.dim() == 2 && y.size(0) == x.size(0) && y.stride(1) == 1 && y.stride(0) % 4 == 0, "y bf16 [M heads, V]");
    switch (kb) {
        case 2: hy4_vdense_launch<2>(x, t, suh, svh, y, heads, per, off, st); break;
        case 3: hy4_vdense_launch<3>(x, t, suh, svh, y, heads, per, off, st); break;
        case 4: hy4_vdense_launch<4>(x, t, suh, svh, y, heads, per, off, st); break;
        case 5: hy4_vdense_launch<5>(x, t, suh, svh, y, heads, per, off, st); break;
        case 6: hy4_vdense_launch<6>(x, t, suh, svh, y, heads, per, off, st); break;
        case 7: hy4_vdense_launch<7>(x, t, suh, svh, y, heads, per, off, st); break;
        case 8: hy4_vdense_launch<8>(x, t, suh, svh, y, heads, per, off, st); break;
        default: TORCH_CHECK(false, "hy4_vdense: K 2..8");
    }
}

// ------------------------------------------------------------------- SPD-365: fused gate|up + SwiGLU clamp + down_stage
// Identical to fn_kernels `moe_gud_body` with optional bf16 SwiGLU clamp (`lim > 0`) fused before SiLU:
// eliminates YGU allocation/traffic, 2x PyTorch clamp_ launches, and moe_down_stage launch per MoE layer.
template <int KB, int ST, int WARPS>
__device__ __forceinline__ void hy4_moe_gud_clamp_body(const int* __restrict__ grp, int cb, int mat, MoEArgs a,
        const __half* __restrict__ XS, __half* __restrict__ XD, int H, int I, uint32_t* smem,
        __nv_bfloat162* __restrict__ gsh, int gr, float clim) {
    const int e = grp[0], R = grp[1];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rr = min(lane >> 1, R - 1);
    float* red = reinterpret_cast<float*>(smem);
    const int n = cb * 128 + 4 * lane;
    {
        RowGemmS<KB, ST, WARPS> rg(a.tr[e * 3 + mat], I / 16, cb, H, smem, XS + ((size_t)grp[2 + rr] * 2 + mat) * H, R);
        rg.issue_first();
        rg.run_rows(red, gr);
        const __half* svh = a.sv[e * 3 + mat];
        const uint2 sv = *reinterpret_cast<const uint2*>(svh + n);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
        for (int r = warp; r < R; r += WARPS) {
            float v0, v1, v2, v3;
            red_rot_row<WARPS>(red, r, lane, v0, v1, v2, v3, gr);
            __nv_bfloat162 o01 = __floats2bfloat162_rn(v0 * RSQRT128 * __low2float(s01), v1 * RSQRT128 * __high2float(s01));
            __nv_bfloat162 o23 = __floats2bfloat162_rn(v2 * RSQRT128 * __low2float(s23), v3 * RSQRT128 * __high2float(s23));
            if (mat == 0) {
                gsh[(r * 32 + lane) * 2] = o01;
                gsh[(r * 32 + lane) * 2 + 1] = o23;
                continue;
            }
            const __nv_bfloat162 g01 = gsh[(r * 32 + lane) * 2], g23 = gsh[(r * 32 + lane) * 2 + 1];
            uint2 gr2, ur2;
            gr2.x = *reinterpret_cast<const uint32_t*>(&g01); gr2.y = *reinterpret_cast<const uint32_t*>(&g23);
            ur2.x = *reinterpret_cast<const uint32_t*>(&o01); ur2.y = *reinterpret_cast<const uint32_t*>(&o23);
            const __half* suh = a.su[e * 3 + 2];
            const uint2 sr = *reinterpret_cast<const uint2*>(suh + n);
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
            const __half2 d01 = *reinterpret_cast<const __half2*>(&sr.x), d23 = *reinterpret_cast<const __half2*>(&sr.y);
            float w0 = v[0] * __low2float(d01), w1 = v[1] * __high2float(d01);
            float w2 = v[2] * __low2float(d23), w3 = v[3] * __high2float(d23);
            wht128(w0, w1, w2, w3, lane);
            __half2 h01 = __floats2half2_rn(w0 * RSQRT128, w1 * RSQRT128);
            __half2 h23 = __floats2half2_rn(w2 * RSQRT128, w3 * RSQRT128);
            uint2 o; o.x = *reinterpret_cast<uint32_t*>(&h01); o.y = *reinterpret_cast<uint32_t*>(&h23);
            *reinterpret_cast<uint2*>(XD + (size_t)grp[2 + r] * I + n) = o;
        }
    }
}

template <int ST, int WARPS>
__global__ void __launch_bounds__(32 * WARPS) hy4_moe_gud_clamp_kernel(const int* __restrict__ G, const int* __restrict__ NG,
        MoEArgs a, const __half* __restrict__ XS, __half* __restrict__ XD, int H, int I, int gr, int gsh_off, float clim) {
    extern __shared__ uint32_t smem[];
    pdl_wait();
    pdl_trigger();
    if ((int)blockIdx.y >= NG[0]) return;
    const int* grp = G + (size_t)blockIdx.y * (2 + MOE_GR);
    __nv_bfloat162* gsh = reinterpret_cast<__nv_bfloat162*>(smem + gsh_off);
    const int cb = blockIdx.x;
    for (int mat = 0; mat < 2; ++mat) {
        if (mat) __syncthreads();
        switch (a.kb[grp[0] * 3 + mat]) {
            case 2: hy4_moe_gud_clamp_body<2, ST, WARPS>(grp, cb, mat, a, XS, XD, H, I, smem, gsh, gr, clim); break;
            case 3: hy4_moe_gud_clamp_body<3, ST, WARPS>(grp, cb, mat, a, XS, XD, H, I, smem, gsh, gr, clim); break;
            case 4: hy4_moe_gud_clamp_body<4, ST, WARPS>(grp, cb, mat, a, XS, XD, H, I, smem, gsh, gr, clim); break;
            case 5: hy4_moe_gud_clamp_body<5, ST, WARPS>(grp, cb, mat, a, XS, XD, H, I, smem, gsh, gr, clim); break;
            case 6: hy4_moe_gud_clamp_body<6, ST, WARPS>(grp, cb, mat, a, XS, XD, H, I, smem, gsh, gr, clim); break;
            case 8: hy4_moe_gud_clamp_body<8, ST, WARPS>(grp, cb, mat, a, XS, XD, H, I, smem, gsh, gr, clim); break;
            case 7: hy4_moe_gud_clamp_body<7, ST, WARPS>(grp, cb, mat, a, XS, XD, H, I, smem, gsh, gr, clim); break;
            case 15: hy4_moe_gud_clamp_body<15, ST, WARPS>(grp, cb, mat, a, XS, XD, H, I, smem, gsh, gr, clim); break;
            case 25: hy4_moe_gud_clamp_body<25, ST, WARPS>(grp, cb, mat, a, XS, XD, H, I, smem, gsh, gr, clim); break;
            case 35: hy4_moe_gud_clamp_body<35, ST, WARPS>(grp, cb, mat, a, XS, XD, H, I, smem, gsh, gr, clim); break;
            default: break;
        }
    }
}

#define HY4_PICK_GUD (g_moe_warps == 4                                                                                  \
    ? (g_moe_st == 2 ? hy4_moe_gud_clamp_kernel<2, 4> : (g_moe_st == 3 ? hy4_moe_gud_clamp_kernel<3, 4> : hy4_moe_gud_clamp_kernel<4, 4>)) \
    : (g_moe_st == 2 ? hy4_moe_gud_clamp_kernel<2, 8> : (g_moe_st == 3 ? hy4_moe_gud_clamp_kernel<3, 8> : hy4_moe_gud_clamp_kernel<4, 8>)))

void hy4_moe_gud_clamp(torch::Tensor g, torch::Tensor ng, torch::Tensor tr, torch::Tensor kb, torch::Tensor su,
                       torch::Tensor sv, torch::Tensor xs, torch::Tensor xd, int64_t kbmax, double lim) {
    const at::cuda::OptionalCUDAGuard guard(xs.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int P = xd.size(0), I = xd.size(1), H = xs.size(2);
    TORCH_CHECK(xs.dtype() == torch::kHalf && xs.is_contiguous() && xs.size(0) >= P && xs.size(1) == 2, "xs fp16 [P, 2, H]");
    TORCH_CHECK(xd.dtype() == torch::kHalf && xd.is_contiguous(), "xd fp16 [P, I]");
    TORCH_CHECK(H % 128 == 0 && I % 128 == 0, "H, I multiples of 128");
    const size_t base = (moe_s_smem((int)kbmax) + 15) / 16 * 16;
    const size_t smem = base + (size_t)g_moe_gr * 32 * 2 * 4;
    auto kern = HY4_PICK_GUD;
    TORCH_CHECK(smem <= 96 * 1024, "fused gate|up shared memory");
    moe_group_attrs(kern, (int)cudaSharedmemCarveoutMaxShared);
    const float clim = lim > 0.0 ? (float)at::BFloat16((float)lim) : 0.0f;
    launch(kern, dim3(I / 128, P), dim3(32 * g_moe_warps), smem, st, (const int*)g.data_ptr(), (const int*)ng.data_ptr(),
        moe_args(tr, kb, su, sv), (const __half*)xs.data_ptr(), (__half*)xd.data_ptr(), H, I, g_moe_gr, (int)(base / 4), clim);
}

// ------------------------------------------------------------------- SPD-367: prefill pair_silu_rot + fused SwiGLU clamp
__device__ __forceinline__ size_t hy4_frag_at(int r, int k, int KT) {
    const int rr = r & 15, kk = k & 15;
    const int lane = (rr & 7) * 4 + ((kk & 7) >> 1), reg = (rr >> 3) + 2 * (kk >> 3);
    return (((((size_t)(r >> 4) * KT + (k >> 4)) * 32 + lane) * 4 + reg) << 1) + (kk & 1);
}

__device__ __forceinline__ void hy4_store_frag4(__half* XH, int r, int k, int KT, float v0, float v1, float v2, float v3) {
    *reinterpret_cast<__half2*>(XH + hy4_frag_at(r, k, KT)) = __floats2half2_rn(v0 * RSQRT128, v1 * RSQRT128);
    *reinterpret_cast<__half2*>(XH + hy4_frag_at(r, k + 2, KT)) = __floats2half2_rn(v2 * RSQRT128, v3 * RSQRT128);
}

__global__ void __launch_bounds__(128) hy4_pair_silu_rot_clamp_kernel(const __nv_bfloat16* __restrict__ Y,
        const int* __restrict__ EID, const int* __restrict__ PROW, MoEArgs a, __half* __restrict__ XH, int I, float clim) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int blk = blockIdx.y * 4 + warp;
    if (blk * 128 >= I) return;
    const int i = blockIdx.x, r = PROW[i];
    const int k = blk * 128 + 4 * lane;
    const __nv_bfloat16* yg = Y + (size_t)r * 2 * I;
    const uint2 gr = *reinterpret_cast<const uint2*>(yg + k);
    const uint2 ur = *reinterpret_cast<const uint2*>(yg + I + k);
    const uint2 sr = *reinterpret_cast<const uint2*>(a.su[EID[i] * 3 + 2] + k);
    float gv[4] = {bf_lo(gr.x), bf_hi(gr.x), bf_lo(gr.y), bf_hi(gr.y)};
    float uv[4] = {bf_lo(ur.x), bf_hi(ur.x), bf_lo(ur.y), bf_hi(ur.y)};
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
    const __half2 s01 = *reinterpret_cast<const __half2*>(&sr.x), s23 = *reinterpret_cast<const __half2*>(&sr.y);
    float v0 = v[0] * __low2float(s01), v1 = v[1] * __high2float(s01);
    float v2 = v[2] * __low2float(s23), v3 = v[3] * __high2float(s23);
    wht128(v0, v1, v2, v3, lane);
    hy4_store_frag4(XH, r, k, I / 16, v0, v1, v2, v3);
}

void hy4_pair_silu_rot_clamp(torch::Tensor y, torch::Tensor eid, torch::Tensor prow, torch::Tensor tr, torch::Tensor kb,
                             torch::Tensor su, torch::Tensor sv, torch::Tensor xh, double lim) {
    const at::cuda::OptionalCUDAGuard guard(y.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int P = eid.numel(), I = xh.size(2);
    TORCH_CHECK(y.dtype() == torch::kBFloat16 && y.is_contiguous() && y.size(1) == 2 * I, "y bf16 [R, 2 I]");
    TORCH_CHECK(xh.dtype() == torch::kHalf && xh.is_contiguous() && xh.size(0) == 1 && I % 128 == 0, "xh fp16 [1, R, I]");
    const float clim = lim > 0.0 ? (float)at::BFloat16((float)lim) : 0.0f;
    launch(hy4_pair_silu_rot_clamp_kernel, dim3(P, (I + 511) / 512), dim3(128), 0, st,
        (const __nv_bfloat16*)y.data_ptr(), (const int*)eid.data_ptr(), (const int*)prow.data_ptr(),
        moe_args(tr, kb, su, sv), (__half*)xh.data_ptr(), I, clim);
}

// ------------------------------------------------------------------- SPD-372: SM121a 3.5-bit fast dequant (kb == 35)
// Exact bit-identical replacement for dq8_frac<3> (kb == 35) on bits 0..15 consumed by dec2:
// hoists (i0, i1, i2, o0) once per thread before the K-loop and uses hardware shf.r.wrap.b32 (__funnelshift_r).
__device__ __forceinline__ void hy4_dq35_init(int lane, int& i0, int& i1, int& i2, int& o0) {
    const int s0 = (28 * lane + 883) % 896;
    i0 = s0 >> 5;
    o0 = s0 & 31;
    i1 = (i0 + 1 < 28) ? (i0 + 1) : 0;
    i2 = (i1 + 1 < 28) ? (i1 + 1) : 0;
}

__device__ __forceinline__ void dq8_frac35_fast(const uint32_t* ptr, int i0, int i1, int i2, int o0,
                                                FragB& frag0, FragB& frag1) {
    const uint32_t a = ptr[i0], b = ptr[i1], c = ptr[i2];
    constexpr int D[8] = {0, 4, 7, 11, 14, 18, 21, 25};
    uint32_t w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = o0 + D[j];
        w[j] = r < 32 ? fshift(b, a, 48 - r) : fshift(c, b, 80 - r);
    }
    frag0.r[0] = dec2(w[0], w[1]); frag0.r[1] = dec2(w[2], w[3]);
    frag1.r[0] = dec2(w[4], w[5]); frag1.r[1] = dec2(w[6], w[7]);
}

// ------------------------------------------------------------------- Wave 2/3: Wide Streamed MoE (GR=8/16/32) + M=1 Fused
// Uses BOTH lo (rows 0..7) and hi (rows 8..15) halves of m16n8k16 (MT=1 -> GR=8/16, MT=2 -> GR=32),
// sequential 8+8 reduction (halving SMEM from 36.9/32.8 KB -> 21.0/16.9 KB for 4-5 CTAs/SM),
// fast hardware funnel-shift dequant for kb==35 (`dq8_frac35_fast`), 1-launch 64-bit counting sort + group builder,
// grouped `suh`-reusing gu_stage (strided X), and 10.9 KB 6-CTA/SM M=1 fused kernels -> 0-bit diff.
static constexpr int HY4_MOE_MAX_GR = 32;

__global__ void __launch_bounds__(1024) hy4_moe_groups_wide_par_kernel(const int* __restrict__ IDS,
        const int* __restrict__ ORDER, int P, int* __restrict__ G, int* __restrict__ NG, int GR) {
    __shared__ int sa[1024], sb[1024], se[1024];
    pdl_wait();
    pdl_trigger();
    const int i = threadIdx.x;
    const int p = i < P ? (ORDER ? ORDER[i] : i) : 0;
    const int e = i < P ? IDS[p] : -1;
    const bool valid = e >= 0;
    se[i] = e;
    sa[i] = valid ? 1 : 0;
    sb[i] = valid ? i : -1;
    __syncthreads();
    block_scan_1024(sa, i, false);
    block_scan_1024(sb, i, true);
    const int C = sa[i];
    const int pv = i > 0 ? sb[i - 1] : -1;
    const bool opens = valid && (pv < 0 || se[pv] != e);
    __syncthreads();
    sb[i] = opens ? C : (-2147483647 - 1);
    __syncthreads();
    block_scan_1024(sb, i, true);
    const int place = C - sb[i];
    const int slot = place % GR;
    __syncthreads();
    sa[i] = (valid && slot == 0) ? 1 : 0;
    __syncthreads();
    block_scan_1024(sa, i, false);
    const int g = sa[i] - 1;
    int* gg = G + (size_t)(g < 0 ? 0 : g) * (2 + HY4_MOE_MAX_GR);
    if (valid && slot == 0) { gg[0] = e; gg[1] = 0; }
    __syncthreads();
    if (valid) { gg[2 + slot] = p; atomicMax(&gg[1], slot + 1); }
    if (i == 1023) NG[0] = sa[1023];
}

__global__ void __launch_bounds__(32) hy4_moe_groups_wide_kernel(const int* __restrict__ IDS,
        const int* __restrict__ ORDER, int P, int* __restrict__ G, int* __restrict__ NG, int GR) {
    pdl_wait();
    pdl_trigger();
    if (threadIdx.x != 0) return;
    int ng = 0, cur = -1;
    int* g = G;
    for (int i = 0; i < P; ++i) {
        const int p = ORDER ? ORDER[i] : i;
        const int e = IDS[p];
        if (e < 0) continue;
        if (ng == 0 || e != cur || g[1] == GR) {
            g = G + (size_t)ng * (2 + HY4_MOE_MAX_GR);
            g[0] = e; g[1] = 0;
            ++ng; cur = e;
        }
        g[2 + g[1]] = p;
        g[1] += 1;
    }
    NG[0] = ng;
}

void hy4_moe_groups_wide(torch::Tensor ids, torch::Tensor order, torch::Tensor g, torch::Tensor ng, int64_t gr) {
    const at::cuda::OptionalCUDAGuard guard(ids.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int P = ids.numel();
    TORCH_CHECK(ids.dtype() == torch::kInt && (order.numel() == P || order.numel() == 0), "ids/order int32");
    TORCH_CHECK(g.dtype() == torch::kInt && g.size(0) >= P && g.size(1) == 2 + HY4_MOE_MAX_GR && ng.numel() == 1, "groups");
    TORCH_CHECK(gr >= 1 && gr <= HY4_MOE_MAX_GR, "gr 1..32");
    if (P <= 1024) {
        launch(hy4_moe_groups_wide_par_kernel, dim3(1), dim3(1024), 0, st, (const int*)ids.data_ptr(),
            order.numel() ? (const int*)order.data_ptr() : (const int*)nullptr, P, (int*)g.data_ptr(),
            (int*)ng.data_ptr(), (int)gr);
        return;
    }
    launch(hy4_moe_groups_wide_kernel, dim3(1), dim3(32), 0, st, (const int*)ids.data_ptr(),
        order.numel() ? (const int*)order.data_ptr() : (const int*)nullptr, P, (int*)g.data_ptr(),
        (int*)ng.data_ptr(), (int)gr);
}

// Single-launch 64-bit counting sort + wide group table builder for distinct per-row top-k IDs:
// replaces FK.expert_order (torch.sort) + hy4_moe_groups_wide for M <= 64, P <= 1024, E <= 1024 (0-bit diff).
__global__ void __launch_bounds__(1024) hy4_moe_sort_groups_wide_kernel(const int* __restrict__ IDS,
        int M, int S, int E, int* __restrict__ G, int* __restrict__ NG, int GR) {
    __shared__ unsigned long long rows[1024];
    __shared__ int below[1024];
    __shared__ int wsum[32];
    pdl_wait();
    pdl_trigger();
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, P = M * S;
    rows[t] = 0ULL;
    __syncthreads();
    if (t < P) {
        const int e = IDS[t];
        if ((unsigned)e < (unsigned)E) {
            const int m = t / S;
            atomicOr(&rows[e], 1ULL << m);
        }
    }
    __syncthreads();
    const int cnt = (t < E) ? __popcll(rows[t]) : 0;
    const int own = (((cnt + GR - 1) / GR) << 16) | cnt;
    int v = own;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += y;
    }
    if (lane == 31) wsum[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int w = wsum[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += y;
        }
        wsum[lane] = w;
    }
    __syncthreads();
    below[t] = v - own + (warp > 0 ? wsum[warp - 1] : 0);
    __syncthreads();
    if (t < P) {
        const int e = IDS[t];
        if ((unsigned)e < (unsigned)E) {
            const int m = t / S;
            const unsigned long long rmask = rows[e];
            const unsigned long long lower = (1ULL << m) - 1ULL;
            const int place = __popcll(rmask & lower);
            const int gi = (below[e] >> 16) + place / GR;
            const int slot = place % GR;
            int* g = G + (size_t)gi * (2 + HY4_MOE_MAX_GR);
            g[2 + slot] = t;
            if (slot == 0) {
                g[0] = e;
                g[1] = min(GR, __popcll(rmask) - place);
            }
        }
    }
    if (t == 0) NG[0] = wsum[31] >> 16;
}

void hy4_moe_sort_groups_wide(torch::Tensor ids, int64_t E, torch::Tensor g, torch::Tensor ng, int64_t gr) {
    const at::cuda::OptionalCUDAGuard guard(ids.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(ids.dtype() == torch::kInt && ids.dim() == 2 && ids.is_contiguous(), "ids int32 [M, k]");
    const int M = (int)ids.size(0), S = (int)ids.size(1), P = M * S;
    TORCH_CHECK(M >= 1 && M <= 64 && P <= 1024 && E >= 1 && E <= 1024, "M<=64, P<=1024, E<=1024");
    TORCH_CHECK(g.dtype() == torch::kInt && g.size(0) >= P && g.size(1) == 2 + HY4_MOE_MAX_GR && ng.numel() == 1, "groups");
    TORCH_CHECK(gr >= 1 && gr <= HY4_MOE_MAX_GR, "gr 1..32");
    launch(hy4_moe_sort_groups_wide_kernel, dim3(1), dim3(1024), 0, st,
        (const int*)ids.data_ptr(), M, S, (int)E, (int*)g.data_ptr(), (int*)ng.data_ptr(), (int)gr);
}

// Grouped gate|up input staging: 1 CTA per group reads suh_gate[e] & suh_up[e] ONCE into regs and reads X[m] ONCE
// across gate+up, accepting strided X (eliminates 41 .contiguous() copies on z = y_mg[:, o0:o0+n0], 0-bit diff).
__global__ void __launch_bounds__(128) hy4_moe_gu_stage_grouped_kernel(const __nv_bfloat16* __restrict__ X, int ldx,
        const int* __restrict__ G, const int* __restrict__ NG, int S, MoEArgs a, __half* __restrict__ XS, int H) {
    pdl_wait();
    pdl_trigger();
    const int gy = (int)blockIdx.x;
    if (gy >= NG[0]) return;
    const int* grp = G + (size_t)gy * (2 + HY4_MOE_MAX_GR);
    const int e = grp[0], R = grp[1];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const __half* suh_g = a.su[e * 3 + 0];
    const __half* suh_u = a.su[e * 3 + 1];
    for (int blk = warp; blk * 128 < H; blk += 4) {
        const int k = blk * 128 + 4 * lane;
        const uint2 sg = *reinterpret_cast<const uint2*>(suh_g + k);
        const uint2 su = *reinterpret_cast<const uint2*>(suh_u + k);
        const __half2 sg01 = *reinterpret_cast<const __half2*>(&sg.x), sg23 = *reinterpret_cast<const __half2*>(&sg.y);
        const __half2 su01 = *reinterpret_cast<const __half2*>(&su.x), su23 = *reinterpret_cast<const __half2*>(&su.y);
        const float gs0 = __low2float(sg01), gs1 = __high2float(sg01), gs2 = __low2float(sg23), gs3 = __high2float(sg23);
        const float us0 = __low2float(su01), us1 = __high2float(su01), us2 = __low2float(su23), us3 = __high2float(su23);
        for (int r = 0; r < R; ++r) {
            const int p = grp[2 + r];
            const int m = p / S;
            const uint2 xr = *reinterpret_cast<const uint2*>(X + (size_t)m * ldx + k);
            const float x0 = __uint_as_float(xr.x << 16), x1 = __uint_as_float(xr.x & 0xffff0000u);
            const float x2 = __uint_as_float(xr.y << 16), x3 = __uint_as_float(xr.y & 0xffff0000u);
            {
                float v0 = x0 * gs0, v1 = x1 * gs1, v2 = x2 * gs2, v3 = x3 * gs3;
                wht128(v0, v1, v2, v3, lane);
                __half2 o01 = __floats2half2_rn(v0 * RSQRT128, v1 * RSQRT128);
                __half2 o23 = __floats2half2_rn(v2 * RSQRT128, v3 * RSQRT128);
                uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
                *reinterpret_cast<uint2*>(XS + ((size_t)p * 2 + 0) * H + k) = o;
            }
            {
                float v0 = x0 * us0, v1 = x1 * us1, v2 = x2 * us2, v3 = x3 * us3;
                wht128(v0, v1, v2, v3, lane);
                __half2 o01 = __floats2half2_rn(v0 * RSQRT128, v1 * RSQRT128);
                __half2 o23 = __floats2half2_rn(v2 * RSQRT128, v3 * RSQRT128);
                uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
                *reinterpret_cast<uint2*>(XS + ((size_t)p * 2 + 1) * H + k) = o;
            }
        }
    }
}

void hy4_moe_gu_stage_grouped(torch::Tensor x, torch::Tensor g, torch::Tensor ng, int64_t S, int64_t max_g,
                              torch::Tensor tr, torch::Tensor kb, torch::Tensor su, torch::Tensor sv,
                              torch::Tensor xs) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int H = (int)x.size(1);
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && x.dim() == 2 && x.stride(1) == 1 && x.stride(0) % 4 == 0, "x bf16 [M, H]");
    TORCH_CHECK(xs.dtype() == torch::kHalf && xs.is_contiguous() && xs.size(1) == 2 && xs.size(2) == H && H % 128 == 0, "xs");
    launch(hy4_moe_gu_stage_grouped_kernel, dim3((unsigned)max_g), dim3(128), 0, st,
        (const __nv_bfloat16*)x.data_ptr(), (int)x.stride(0), (const int*)g.data_ptr(), (const int*)ng.data_ptr(),
        (int)S, moe_args(tr, kb, su, sv), (__half*)xs.data_ptr(), H);
}

template <int KB, int ST, int WARPS, int MT, int GR_MAX>
struct Hy4RowGemmS {
    static constexpr int TW = tile_u32(KB), NTW = 8, SW = NTW * TW;
    static constexpr int AW = GR_MAX * 8;
    static constexpr int STW = SW + AW;
    const uint32_t* T; int ldt, nt0, k0, k1, lane, warp, R;
    const __half* arow0;
    const __half* arow1;
    uint32_t* stage;
    __device__ __forceinline__ Hy4RowGemmS(const uint32_t* T_, int ldt_, int cb, int Kin, uint32_t* stage_all,
                                           const __half* arow0_, const __half* arow1_, int R_)
        : T(T_), ldt(ldt_), nt0(cb * 8), R(R_), arow0(arow0_), arow1(arow1_) {
        lane = threadIdx.x & 31; warp = threadIdx.x >> 5;
        stage = stage_all + (size_t)warp * ST * STW;
        const int kb = Kin / 16, per = (kb + WARPS - 1) / WARPS;
        k0 = min(kb, warp * per); k1 = min(kb, k0 + per);
    }
    __device__ __forceinline__ void issue(int kt, int buf) {
        if (kt < k1) {
            const uint4* src = reinterpret_cast<const uint4*>(T + ((size_t)kt * ldt + nt0) * TW);
            uint4* dst = reinterpret_cast<uint4*>(stage + buf * STW);
            for (int c = lane; c < SW / 4; c += 32) cp_async16(dst + c, src + c);
            if (lane < 2 * R)
                cp_async16(stage + buf * STW + SW + lane * 4, arow0 + kt * 16 + (lane & 1) * 8);
            if constexpr (MT == 2) {
                if (R > 16 && lane < 2 * (R - 16))
                    cp_async16(stage + buf * STW + SW + 128 + lane * 4, arow1 + kt * 16 + (lane & 1) * 8);
            }
        }
        cp_commit();
    }
    __device__ __forceinline__ void issue_first() {
#pragma unroll
        for (int s = 0; s < ST - 1; ++s) issue(k0 + s, s);
    }
    __device__ __forceinline__ void run_acc(float acc[MT][NTW][2][4]) {
        const int g = lane >> 2, t = lane & 3;
        int d35_i0 = 0, d35_i1 = 0, d35_i2 = 0, d35_o0 = 0;
        if constexpr (KB == 35) hy4_dq35_init(lane, d35_i0, d35_i1, d35_i2, d35_o0);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int j = 0; j < NTW; ++j)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int c = 0; c < 4; ++c) acc[mt][j][h][c] = 0.f;
        const bool lo0 = g < R, hi0 = (GR_MAX > 8) && ((g + 8) < R);
        const bool lo1 = (MT == 2) && ((16 + g) < R), hi1 = (MT == 2) && ((24 + g) < R);
        for (int kt = k0; kt < k1; ++kt) {
            const int i = kt - k0;
            issue(kt + ST - 1, (i + ST - 1) % ST);
            cp_wait<ST - 1>();
            __syncwarp();
            const uint32_t* buf = stage + (i % ST) * STW;
            const uint32_t* xlo0 = buf + SW + (lo0 ? g : 0) * 8;
            const uint32_t a0 = lo0 ? xlo0[t] : 0u, a2 = lo0 ? xlo0[t + 4] : 0u;
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (GR_MAX > 8) {
                const uint32_t* xhi0 = buf + SW + (hi0 ? (g + 8) : 0) * 8;
                a1 = hi0 ? xhi0[t] : 0u; a3 = hi0 ? xhi0[t + 4] : 0u;
            }
            uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
            if constexpr (MT == 2) {
                if (R > 16) {
                    const uint32_t* xlo1 = buf + SW + (lo1 ? (16 + g) : 0) * 8;
                    const uint32_t* xhi1 = buf + SW + (hi1 ? (24 + g) : 0) * 8;
                    b0 = lo1 ? xlo1[t] : 0u; b2 = lo1 ? xlo1[t + 4] : 0u;
                    b1 = hi1 ? xhi1[t] : 0u; b3 = hi1 ? xhi1[t + 4] : 0u;
                }
            }
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
                FragB f0, f1;
                if constexpr (KB == 35) dq8_frac35_fast(buf + j * TW, d35_i0, d35_i1, d35_i2, d35_o0, f0, f1);
                else dq_tile<KB>(buf + j * TW, lane * 8, f0, f1);
                mma(acc[0][j][0], a0, a1, a2, a3, f0.r[0], f0.r[1]);
                mma(acc[0][j][1], a0, a1, a2, a3, f1.r[0], f1.r[1]);
                if constexpr (MT == 2) {
                    if (R > 16) {
                        mma(acc[1][j][0], b0, b1, b2, b3, f0.r[0], f0.r[1]);
                        mma(acc[1][j][1], b0, b1, b2, b3, f1.r[0], f1.r[1]);
                    }
                }
            }
            __syncwarp();
        }
        cp_wait<0>();
        __syncthreads();
    }
};

template <int KB, int ST, int WARPS, int MT, int GR_MAX>
__device__ __forceinline__ void hy4_moe_gud_clamp_wide_body(const int* __restrict__ grp, int cb, int mat, MoEArgs a,
        const __half* __restrict__ XS, __half* __restrict__ XD, int H, int I, uint32_t* smem,
        __nv_bfloat162* __restrict__ gsh, float clim) {
    const int e = grp[0], R = grp[1];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int rr0 = min(lane >> 1, R - 1);
    const int rr1 = min(16 + (lane >> 1), R - 1);
    const __half* arow0 = XS + ((size_t)grp[2 + rr0] * 2 + mat) * H;
    const __half* arow1 = (MT == 2) ? (XS + ((size_t)grp[2 + rr1] * 2 + mat) * H) : nullptr;
    float acc[MT][8][2][4];
    {
        Hy4RowGemmS<KB, ST, WARPS, MT, GR_MAX> rg(a.tr[e * 3 + mat], I / 16, cb, H, smem, arow0, arow1, R);
        rg.issue_first();
        rg.run_acc(acc);
    }
    float* red = reinterpret_cast<float*>(smem);
    const int n = cb * 128 + 4 * lane;
    const __half* svh = a.sv[e * 3 + mat];
    const uint2 sv = *reinterpret_cast<const uint2*>(svh + n);
    const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
    // Sequential 8-row slices keep red at 4*8*128*4 = 16 KB (21.0 KB total -> 4 CTAs/SM) and skip slice 1 when R <= 8!
    constexpr int NSLICES = (GR_MAX + 7) / 8;
#pragma unroll
    for (int sl = 0; sl < NSLICES; ++sl) {
        const int r_off = sl * 8;
        const int Rs = min(8, R - r_off);
        if (Rs > 0) {
            if (sl > 0) __syncthreads();
            const int mt = sl >> 1;
            const bool is_hi = (sl & 1) != 0;
            if (g < Rs) {
#pragma unroll
                for (int j = 0; j < 8; ++j)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int col = j * 16 + h * 8 + 2 * t;
                        red[((size_t)warp * 8 + g) * 128 + col] = is_hi ? acc[mt][j][h][2] : acc[mt][j][h][0];
                        red[((size_t)warp * 8 + g) * 128 + col + 1] = is_hi ? acc[mt][j][h][3] : acc[mt][j][h][1];
                    }
            }
            __syncthreads();
            for (int r = warp; r < Rs; r += WARPS) {
                float v0, v1, v2, v3;
                red_rot_row<WARPS>(red, r, lane, v0, v1, v2, v3, 8);
                __nv_bfloat162 o01 = __floats2bfloat162_rn(v0 * RSQRT128 * __low2float(s01), v1 * RSQRT128 * __high2float(s01));
                __nv_bfloat162 o23 = __floats2bfloat162_rn(v2 * RSQRT128 * __low2float(s23), v3 * RSQRT128 * __high2float(s23));
                const int gr_idx = r_off + r;
                if (mat == 0) {
                    gsh[(gr_idx * 32 + lane) * 2] = o01;
                    gsh[(gr_idx * 32 + lane) * 2 + 1] = o23;
                    continue;
                }
                const __nv_bfloat162 g01 = gsh[(gr_idx * 32 + lane) * 2], g23 = gsh[(gr_idx * 32 + lane) * 2 + 1];
                uint2 gr2, ur2;
                gr2.x = *reinterpret_cast<const uint32_t*>(&g01); gr2.y = *reinterpret_cast<const uint32_t*>(&g23);
                ur2.x = *reinterpret_cast<const uint32_t*>(&o01); ur2.y = *reinterpret_cast<const uint32_t*>(&o23);
                const __half* suh = a.su[e * 3 + 2];
                const uint2 sr = *reinterpret_cast<const uint2*>(suh + n);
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
                const __half2 d01 = *reinterpret_cast<const __half2*>(&sr.x), d23 = *reinterpret_cast<const __half2*>(&sr.y);
                float w0 = v[0] * __low2float(d01), w1 = v[1] * __high2float(d01);
                float w2 = v[2] * __low2float(d23), w3 = v[3] * __high2float(d23);
                wht128(w0, w1, w2, w3, lane);
                __half2 h01 = __floats2half2_rn(w0 * RSQRT128, w1 * RSQRT128);
                __half2 h23 = __floats2half2_rn(w2 * RSQRT128, w3 * RSQRT128);
                uint2 o; o.x = *reinterpret_cast<uint32_t*>(&h01); o.y = *reinterpret_cast<uint32_t*>(&h23);
                *reinterpret_cast<uint2*>(XD + (size_t)grp[2 + gr_idx] * I + n) = o;
            }
        }
    }
}

template <int ST, int WARPS, int MT, int GR_MAX>
__global__ void __launch_bounds__(32 * WARPS) hy4_moe_gud_clamp_wide_kernel(const int* __restrict__ G,
        const int* __restrict__ NG, MoEArgs a, const __half* __restrict__ XS, __half* __restrict__ XD,
        int H, int I, int gsh_off, float clim) {
    extern __shared__ uint32_t smem[];
    pdl_wait();
    pdl_trigger();
    if ((int)blockIdx.y >= NG[0]) return;
    const int* grp = G + (size_t)blockIdx.y * (2 + HY4_MOE_MAX_GR);
    __nv_bfloat162* gsh = reinterpret_cast<__nv_bfloat162*>(smem + gsh_off);
    const int cb = blockIdx.x;
    for (int mat = 0; mat < 2; ++mat) {
        if (mat) __syncthreads();
        switch (a.kb[grp[0] * 3 + mat]) {
            case 2: hy4_moe_gud_clamp_wide_body<2, ST, WARPS, MT, GR_MAX>(grp, cb, mat, a, XS, XD, H, I, smem, gsh, clim); break;
            case 3: hy4_moe_gud_clamp_wide_body<3, ST, WARPS, MT, GR_MAX>(grp, cb, mat, a, XS, XD, H, I, smem, gsh, clim); break;
            case 4: hy4_moe_gud_clamp_wide_body<4, ST, WARPS, MT, GR_MAX>(grp, cb, mat, a, XS, XD, H, I, smem, gsh, clim); break;
            case 5: hy4_moe_gud_clamp_wide_body<5, ST, WARPS, MT, GR_MAX>(grp, cb, mat, a, XS, XD, H, I, smem, gsh, clim); break;
            case 6: hy4_moe_gud_clamp_wide_body<6, ST, WARPS, MT, GR_MAX>(grp, cb, mat, a, XS, XD, H, I, smem, gsh, clim); break;
            case 7: hy4_moe_gud_clamp_wide_body<7, ST, WARPS, MT, GR_MAX>(grp, cb, mat, a, XS, XD, H, I, smem, gsh, clim); break;
            case 8: hy4_moe_gud_clamp_wide_body<8, ST, WARPS, MT, GR_MAX>(grp, cb, mat, a, XS, XD, H, I, smem, gsh, clim); break;
            case 15: hy4_moe_gud_clamp_wide_body<15, ST, WARPS, MT, GR_MAX>(grp, cb, mat, a, XS, XD, H, I, smem, gsh, clim); break;
            case 25: hy4_moe_gud_clamp_wide_body<25, ST, WARPS, MT, GR_MAX>(grp, cb, mat, a, XS, XD, H, I, smem, gsh, clim); break;
            case 35: hy4_moe_gud_clamp_wide_body<35, ST, WARPS, MT, GR_MAX>(grp, cb, mat, a, XS, XD, H, I, smem, gsh, clim); break;
            default: break;
        }
    }
}

template <int KB, int ST, int WARPS, int MT, int GR_MAX>
__device__ __forceinline__ void hy4_moe_down_wide_body(const int* __restrict__ grp, int cb, MoEArgs a,
        const __half* __restrict__ XD, float* __restrict__ YD, int H, int I, uint32_t* smem) {
    const int e = grp[0], R = grp[1];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int rr0 = min(lane >> 1, R - 1);
    const int rr1 = min(16 + (lane >> 1), R - 1);
    const __half* arow0 = XD + (size_t)grp[2 + rr0] * I;
    const __half* arow1 = (MT == 2) ? (XD + (size_t)grp[2 + rr1] * I) : nullptr;
    float acc[MT][8][2][4];
    {
        Hy4RowGemmS<KB, ST, WARPS, MT, GR_MAX> rg(a.tr[e * 3 + 2], H / 16, cb, I, smem, arow0, arow1, R);
        rg.issue_first();
        rg.run_acc(acc);
    }
    float* red = reinterpret_cast<float*>(smem);
    const int n = cb * 128 + 4 * lane;
    const __half* svh = a.sv[e * 3 + 2];
    const uint2 sv = *reinterpret_cast<const uint2*>(svh + n);
    const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
    constexpr int NSLICES = (GR_MAX + 7) / 8;
#pragma unroll
    for (int sl = 0; sl < NSLICES; ++sl) {
        const int r_off = sl * 8;
        const int Rs = min(8, R - r_off);
        if (Rs > 0) {
            if (sl > 0) __syncthreads();
            const int mt = sl >> 1;
            const bool is_hi = (sl & 1) != 0;
            if (g < Rs) {
#pragma unroll
                for (int j = 0; j < 8; ++j)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int col = j * 16 + h * 8 + 2 * t;
                        red[((size_t)warp * 8 + g) * 128 + col] = is_hi ? acc[mt][j][h][2] : acc[mt][j][h][0];
                        red[((size_t)warp * 8 + g) * 128 + col + 1] = is_hi ? acc[mt][j][h][3] : acc[mt][j][h][1];
                    }
            }
            __syncthreads();
            for (int r = warp; r < Rs; r += WARPS) {
                float v0, v1, v2, v3;
                red_rot_row<WARPS>(red, r, lane, v0, v1, v2, v3, 8);
                *reinterpret_cast<float4*>(YD + (size_t)grp[2 + r_off + r] * H + n) = make_float4(
                    v0 * RSQRT128 * __low2float(s01), v1 * RSQRT128 * __high2float(s01),
                    v2 * RSQRT128 * __low2float(s23), v3 * RSQRT128 * __high2float(s23));
            }
        }
    }
}

template <int ST, int WARPS, int MT, int GR_MAX>
__global__ void __launch_bounds__(32 * WARPS) hy4_moe_down_group_wide_kernel(const int* __restrict__ G,
        const int* __restrict__ NG, MoEArgs a, const __half* __restrict__ XD, float* __restrict__ YD, int H, int I) {
    extern __shared__ uint32_t smem[];
    pdl_wait();
    pdl_trigger();
    if ((int)blockIdx.y >= NG[0]) return;
    const int* grp = G + (size_t)blockIdx.y * (2 + HY4_MOE_MAX_GR);
    const int cb = blockIdx.x;
    switch (a.kb[grp[0] * 3 + 2]) {
        case 2: hy4_moe_down_wide_body<2, ST, WARPS, MT, GR_MAX>(grp, cb, a, XD, YD, H, I, smem); break;
        case 3: hy4_moe_down_wide_body<3, ST, WARPS, MT, GR_MAX>(grp, cb, a, XD, YD, H, I, smem); break;
        case 4: hy4_moe_down_wide_body<4, ST, WARPS, MT, GR_MAX>(grp, cb, a, XD, YD, H, I, smem); break;
        case 5: hy4_moe_down_wide_body<5, ST, WARPS, MT, GR_MAX>(grp, cb, a, XD, YD, H, I, smem); break;
        case 6: hy4_moe_down_wide_body<6, ST, WARPS, MT, GR_MAX>(grp, cb, a, XD, YD, H, I, smem); break;
        case 7: hy4_moe_down_wide_body<7, ST, WARPS, MT, GR_MAX>(grp, cb, a, XD, YD, H, I, smem); break;
        case 8: hy4_moe_down_wide_body<8, ST, WARPS, MT, GR_MAX>(grp, cb, a, XD, YD, H, I, smem); break;
        case 15: hy4_moe_down_wide_body<15, ST, WARPS, MT, GR_MAX>(grp, cb, a, XD, YD, H, I, smem); break;
        case 25: hy4_moe_down_wide_body<25, ST, WARPS, MT, GR_MAX>(grp, cb, a, XD, YD, H, I, smem); break;
        case 35: hy4_moe_down_wide_body<35, ST, WARPS, MT, GR_MAX>(grp, cb, a, XD, YD, H, I, smem); break;
        default: break;
    }
}

// Dedicated kb==35 specialization with __launch_bounds__(128, 4) (<=128 regs -> 4 CTAs/SM = 16 warps/SM on GB10!)
// Eliminates the 10-case kb switch & mat-loop unrolling that pushed the generic kernel to 244 regs (2 CTAs/SM).
template <int ST, int WARPS, int MT, int GR_MAX>
__global__ void __launch_bounds__(32 * WARPS, 4) hy4_moe_gud_clamp_wide_kb35_kernel(const int* __restrict__ G,
        const int* __restrict__ NG, MoEArgs a, const __half* __restrict__ XS, __half* __restrict__ XD,
        int H, int I, int gsh_off, float clim) {
    extern __shared__ uint32_t smem[];
    pdl_wait();
    pdl_trigger();
    if ((int)blockIdx.y >= NG[0]) return;
    const int* grp = G + (size_t)blockIdx.y * (2 + HY4_MOE_MAX_GR);
    __nv_bfloat162* gsh = reinterpret_cast<__nv_bfloat162*>(smem + gsh_off);
    const int cb = blockIdx.x;
#pragma unroll 1
    for (int mat = 0; mat < 2; ++mat) {
        if (mat) __syncthreads();
        hy4_moe_gud_clamp_wide_body<35, ST, WARPS, MT, GR_MAX>(grp, cb, mat, a, XS, XD, H, I, smem, gsh, clim);
    }
}

template <int ST, int WARPS, int MT, int GR_MAX>
__global__ void __launch_bounds__(32 * WARPS, 4) hy4_moe_down_group_wide_kb35_kernel(const int* __restrict__ G,
        const int* __restrict__ NG, MoEArgs a, const __half* __restrict__ XD, float* __restrict__ YD, int H, int I) {
    extern __shared__ uint32_t smem[];
    pdl_wait();
    pdl_trigger();
    if ((int)blockIdx.y >= NG[0]) return;
    const int* grp = G + (size_t)blockIdx.y * (2 + HY4_MOE_MAX_GR);
    const int cb = blockIdx.x;
    hy4_moe_down_wide_body<35, ST, WARPS, MT, GR_MAX>(grp, cb, a, XD, YD, H, I, smem);
}

void hy4_moe_gud_clamp_wide(torch::Tensor g, torch::Tensor ng, torch::Tensor tr, torch::Tensor kb, torch::Tensor su,
                            torch::Tensor sv, torch::Tensor xs, torch::Tensor xd, int64_t kbmax, double lim,
                            int64_t gr_cap, int64_t max_g, bool all35) {
    const at::cuda::OptionalCUDAGuard guard(xs.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int P = xd.size(0), I = xd.size(1), H = xs.size(2);
    TORCH_CHECK(g_moe_warps == 4 && g_moe_st == 3, "hy4_moe_gud_clamp_wide requires warps=4, st=3");
    TORCH_CHECK(gr_cap == 8 || gr_cap == 16 || gr_cap == 32, "gr_cap 8/16/32");
    TORCH_CHECK(xs.dtype() == torch::kHalf && xs.is_contiguous() && xs.size(0) >= P && xs.size(1) == 2, "xs");
    TORCH_CHECK(xd.dtype() == torch::kHalf && xd.is_contiguous() && H % 128 == 0 && I % 128 == 0, "xd");
    const size_t stages = (size_t)4 * 3 * (8 * tile_u32((int)kbmax) + (size_t)gr_cap * 8) * 4;
    const size_t red = (size_t)4 * 8 * 128 * 4;
    const size_t base = ((stages > red ? stages : red) + 15) / 16 * 16;
    const size_t smem = base + (size_t)gr_cap * 32 * 2 * 4;
    TORCH_CHECK(smem <= 96 * 1024, "hy4_moe_gud_clamp_wide smem");
    const int gy = (max_g > 0 && max_g < P) ? (int)max_g : P;
    const float clim = lim > 0.0 ? (float)at::BFloat16((float)lim) : 0.0f;
    if (all35 && gr_cap == 16) {
        auto kern = hy4_moe_gud_clamp_wide_kb35_kernel<3, 4, 1, 16>;
        moe_group_attrs(kern, (int)cudaSharedmemCarveoutMaxShared);
        launch(kern, dim3(I / 128, gy), dim3(128), smem, st, (const int*)g.data_ptr(), (const int*)ng.data_ptr(),
            moe_args(tr, kb, su, sv), (const __half*)xs.data_ptr(), (__half*)xd.data_ptr(), H, I, (int)(base / 4), clim);
        return;
    }
    if (all35 && gr_cap == 8) {
        auto kern = hy4_moe_gud_clamp_wide_kb35_kernel<3, 4, 1, 8>;
        moe_group_attrs(kern, (int)cudaSharedmemCarveoutMaxShared);
        launch(kern, dim3(I / 128, gy), dim3(128), smem, st, (const int*)g.data_ptr(), (const int*)ng.data_ptr(),
            moe_args(tr, kb, su, sv), (const __half*)xs.data_ptr(), (__half*)xd.data_ptr(), H, I, (int)(base / 4), clim);
        return;
    }
    if (gr_cap == 8) {
        auto kern = hy4_moe_gud_clamp_wide_kernel<3, 4, 1, 8>;
        moe_group_attrs(kern, (int)cudaSharedmemCarveoutMaxShared);
        launch(kern, dim3(I / 128, gy), dim3(128), smem, st, (const int*)g.data_ptr(), (const int*)ng.data_ptr(),
            moe_args(tr, kb, su, sv), (const __half*)xs.data_ptr(), (__half*)xd.data_ptr(), H, I, (int)(base / 4), clim);
    } else if (gr_cap == 16) {
        auto kern = hy4_moe_gud_clamp_wide_kernel<3, 4, 1, 16>;
        moe_group_attrs(kern, (int)cudaSharedmemCarveoutMaxShared);
        launch(kern, dim3(I / 128, gy), dim3(128), smem, st, (const int*)g.data_ptr(), (const int*)ng.data_ptr(),
            moe_args(tr, kb, su, sv), (const __half*)xs.data_ptr(), (__half*)xd.data_ptr(), H, I, (int)(base / 4), clim);
    } else {
        auto kern = hy4_moe_gud_clamp_wide_kernel<3, 4, 2, 32>;
        moe_group_attrs(kern, (int)cudaSharedmemCarveoutMaxShared);
        launch(kern, dim3(I / 128, gy), dim3(128), smem, st, (const int*)g.data_ptr(), (const int*)ng.data_ptr(),
            moe_args(tr, kb, su, sv), (const __half*)xs.data_ptr(), (__half*)xd.data_ptr(), H, I, (int)(base / 4), clim);
    }
}

void hy4_moe_down_group_wide(torch::Tensor g, torch::Tensor ng, torch::Tensor tr, torch::Tensor kb, torch::Tensor su,
                             torch::Tensor sv, torch::Tensor xd, torch::Tensor yd, int64_t kbmax,
                             int64_t gr_cap, int64_t max_g, bool all35) {
    const at::cuda::OptionalCUDAGuard guard(xd.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int P = xd.size(0), I = xd.size(1), H = yd.size(1);
    TORCH_CHECK(g_moe_warps == 4 && g_moe_st == 3, "hy4_moe_down_group_wide requires warps=4, st=3");
    TORCH_CHECK(gr_cap == 8 || gr_cap == 16 || gr_cap == 32, "gr_cap 8/16/32");
    TORCH_CHECK(xd.dtype() == torch::kHalf && xd.is_contiguous() && yd.dtype() == torch::kFloat && yd.is_contiguous(), "xd/yd");
    TORCH_CHECK(H % 128 == 0 && I % 128 == 0 && yd.size(0) == P, "shapes");
    const size_t stages = (size_t)4 * 3 * (8 * tile_u32((int)kbmax) + (size_t)gr_cap * 8) * 4;
    const size_t red = (size_t)4 * 8 * 128 * 4;
    const size_t smem = stages > red ? stages : red;
    TORCH_CHECK(smem <= 96 * 1024, "hy4_moe_down_group_wide smem");
    const int gy = (max_g > 0 && max_g < P) ? (int)max_g : P;
    if (all35 && gr_cap == 16) {
        auto kern = hy4_moe_down_group_wide_kb35_kernel<3, 4, 1, 16>;
        moe_group_attrs(kern, (int)cudaSharedmemCarveoutMaxShared);
        launch(kern, dim3(H / 128, gy), dim3(128), smem, st, (const int*)g.data_ptr(), (const int*)ng.data_ptr(),
            moe_args(tr, kb, su, sv), (const __half*)xd.data_ptr(), (float*)yd.data_ptr(), H, I);
        return;
    }
    if (all35 && gr_cap == 8) {
        auto kern = hy4_moe_down_group_wide_kb35_kernel<3, 4, 1, 8>;
        moe_group_attrs(kern, (int)cudaSharedmemCarveoutMaxShared);
        launch(kern, dim3(H / 128, gy), dim3(128), smem, st, (const int*)g.data_ptr(), (const int*)ng.data_ptr(),
            moe_args(tr, kb, su, sv), (const __half*)xd.data_ptr(), (float*)yd.data_ptr(), H, I);
        return;
    }
    if (gr_cap == 8) {
        auto kern = hy4_moe_down_group_wide_kernel<3, 4, 1, 8>;
        moe_group_attrs(kern, (int)cudaSharedmemCarveoutMaxShared);
        launch(kern, dim3(H / 128, gy), dim3(128), smem, st, (const int*)g.data_ptr(), (const int*)ng.data_ptr(),
            moe_args(tr, kb, su, sv), (const __half*)xd.data_ptr(), (float*)yd.data_ptr(), H, I);
    } else if (gr_cap == 16) {
        auto kern = hy4_moe_down_group_wide_kernel<3, 4, 1, 16>;
        moe_group_attrs(kern, (int)cudaSharedmemCarveoutMaxShared);
        launch(kern, dim3(H / 128, gy), dim3(128), smem, st, (const int*)g.data_ptr(), (const int*)ng.data_ptr(),
            moe_args(tr, kb, su, sv), (const __half*)xd.data_ptr(), (float*)yd.data_ptr(), H, I);
    } else {
        auto kern = hy4_moe_down_group_wide_kernel<3, 4, 2, 32>;
        moe_group_attrs(kern, (int)cudaSharedmemCarveoutMaxShared);
        launch(kern, dim3(H / 128, gy), dim3(128), smem, st, (const int*)g.data_ptr(), (const int*)ng.data_ptr(),
            moe_args(tr, kb, su, sv), (const __half*)xd.data_ptr(), (float*)yd.data_ptr(), H, I);
    }
}

// ------------------------------------------------------------------- Wave 3: M=1 Fused MoE (10.9 KB SMEM, 6 CTAs/SM, dq8_frac35_fast)
// Eliminates YGU, 82 clamp_ launches, 24x redundant rot_in, 12x redundant SiLU+rot_in, and slow dq_tile<35> at C1 plain (0-bit diff).
__global__ void __launch_bounds__(128) hy4_moe_gu_stage_m1_kernel(const __nv_bfloat16* __restrict__ X,
        const int* __restrict__ IDS, MoEArgs a, __half* __restrict__ XS, int H) {
    pdl_wait();
    pdl_trigger();
    const int p = (int)blockIdx.x;
    const int e = IDS[p];
    if (e < 0) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const __half* suh_g = a.su[e * 3 + 0];
    const __half* suh_u = a.su[e * 3 + 1];
    for (int blk = warp; blk * 128 < H; blk += 4) {
        const int k = blk * 128 + 4 * lane;
        const uint2 xr = *reinterpret_cast<const uint2*>(X + k);
        const float x0 = __uint_as_float(xr.x << 16), x1 = __uint_as_float(xr.x & 0xffff0000u);
        const float x2 = __uint_as_float(xr.y << 16), x3 = __uint_as_float(xr.y & 0xffff0000u);
        const uint2 sg = *reinterpret_cast<const uint2*>(suh_g + k);
        const uint2 su = *reinterpret_cast<const uint2*>(suh_u + k);
        const __half2 sg01 = *reinterpret_cast<const __half2*>(&sg.x), sg23 = *reinterpret_cast<const __half2*>(&sg.y);
        const __half2 su01 = *reinterpret_cast<const __half2*>(&su.x), su23 = *reinterpret_cast<const __half2*>(&su.y);
        {
            float v0 = x0 * __low2float(sg01), v1 = x1 * __high2float(sg01);
            float v2 = x2 * __low2float(sg23), v3 = x3 * __high2float(sg23);
            wht128(v0, v1, v2, v3, lane);
            __half2 o01 = __floats2half2_rn(v0 * RSQRT128, v1 * RSQRT128);
            __half2 o23 = __floats2half2_rn(v2 * RSQRT128, v3 * RSQRT128);
            uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
            *reinterpret_cast<uint2*>(XS + ((size_t)p * 2 + 0) * H + k) = o;
        }
        {
            float v0 = x0 * __low2float(su01), v1 = x1 * __high2float(su01);
            float v2 = x2 * __low2float(su23), v3 = x3 * __high2float(su23);
            wht128(v0, v1, v2, v3, lane);
            __half2 o01 = __floats2half2_rn(v0 * RSQRT128, v1 * RSQRT128);
            __half2 o23 = __floats2half2_rn(v2 * RSQRT128, v3 * RSQRT128);
            uint2 o; o.x = *reinterpret_cast<uint32_t*>(&o01); o.y = *reinterpret_cast<uint32_t*>(&o23);
            *reinterpret_cast<uint2*>(XS + ((size_t)p * 2 + 1) * H + k) = o;
        }
    }
}

template <int KB, int ST, int WARPS>
__device__ __forceinline__ void hy4_moe_m1_gemm(const uint32_t* T, int ldt, int cb, int Kin,
        const __half* arow, uint32_t* smem, float* red) {
    constexpr int TW = tile_u32(KB), NTW = 8, SW = NTW * TW, AW = 8, STW = SW + AW;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    uint32_t* stage = smem + (size_t)warp * ST * STW;
    const int nt0 = cb * 8;
    const int kb = Kin / 16, per = (kb + WARPS - 1) / WARPS;
    const int k0 = min(kb, warp * per), k1 = min(kb, k0 + per);
    auto issue = [&](int kt, int buf) {
        if (kt < k1) {
            const uint4* src = reinterpret_cast<const uint4*>(T + ((size_t)kt * ldt + nt0) * TW);
            uint4* dst = reinterpret_cast<uint4*>(stage + buf * STW);
            for (int c = lane; c < SW / 4; c += 32) cp_async16(dst + c, src + c);
            if (lane < 2) cp_async16(stage + buf * STW + SW + lane * 4, arow + kt * 16 + lane * 8);
        }
        cp_commit();
    };
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) issue(k0 + s, s);
    int d35_i0 = 0, d35_i1 = 0, d35_i2 = 0, d35_o0 = 0;
    if constexpr (KB == 35) hy4_dq35_init(lane, d35_i0, d35_i1, d35_i2, d35_o0);
    float acc[NTW][2][4];
#pragma unroll
    for (int j = 0; j < NTW; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[j][h][c] = 0.f;
    for (int kt = k0; kt < k1; ++kt) {
        const int i = kt - k0;
        issue(kt + ST - 1, (i + ST - 1) % ST);
        cp_wait<ST - 1>();
        __syncwarp();
        const uint32_t* buf = stage + (i % ST) * STW;
        const uint32_t* xw = buf + SW;
        const uint32_t a0 = (g == 0) ? xw[t] : 0u, a2 = (g == 0) ? xw[t + 4] : 0u;
#pragma unroll
        for (int j = 0; j < NTW; ++j) {
            FragB f0, f1;
            if constexpr (KB == 35) dq8_frac35_fast(buf + j * TW, d35_i0, d35_i1, d35_i2, d35_o0, f0, f1);
            else dq_tile<KB>(buf + j * TW, lane * 8, f0, f1);
            mma(acc[j][0], a0, 0u, a2, 0u, f0.r[0], f0.r[1]);
            mma(acc[j][1], a0, 0u, a2, 0u, f1.r[0], f1.r[1]);
        }
        __syncwarp();
    }
    cp_wait<0>();
    __syncthreads();
    if (g == 0) {
#pragma unroll
        for (int j = 0; j < NTW; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = j * 16 + h * 8 + 2 * t;
                red[warp * 128 + col] = acc[j][h][0];
                red[warp * 128 + col + 1] = acc[j][h][1];
            }
    }
    __syncthreads();
}

template <int ST, int WARPS>
__global__ void __launch_bounds__(32 * WARPS) hy4_moe_gud_clamp_m1_kernel(const int* __restrict__ IDS,
        MoEArgs a, const __half* __restrict__ XS, __half* __restrict__ XD, int H, int I, float clim) {
    extern __shared__ uint32_t smem[];
    pdl_wait();
    pdl_trigger();
    const int p = (int)blockIdx.y, e = IDS[p], cb = (int)blockIdx.x;
    if (e < 0) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float* red = reinterpret_cast<float*>(smem);
    const int n = cb * 128 + 4 * lane;
    __nv_bfloat162 g01_r{}, g23_r{};
    for (int mat = 0; mat < 2; ++mat) {
        if (mat) __syncthreads();
        const __half* arow = XS + ((size_t)p * 2 + mat) * H;
        switch (a.kb[e * 3 + mat]) {
            case 2: hy4_moe_m1_gemm<2, ST, WARPS>(a.tr[e * 3 + mat], I / 16, cb, H, arow, smem, red); break;
            case 3: hy4_moe_m1_gemm<3, ST, WARPS>(a.tr[e * 3 + mat], I / 16, cb, H, arow, smem, red); break;
            case 4: hy4_moe_m1_gemm<4, ST, WARPS>(a.tr[e * 3 + mat], I / 16, cb, H, arow, smem, red); break;
            case 5: hy4_moe_m1_gemm<5, ST, WARPS>(a.tr[e * 3 + mat], I / 16, cb, H, arow, smem, red); break;
            case 6: hy4_moe_m1_gemm<6, ST, WARPS>(a.tr[e * 3 + mat], I / 16, cb, H, arow, smem, red); break;
            case 7: hy4_moe_m1_gemm<7, ST, WARPS>(a.tr[e * 3 + mat], I / 16, cb, H, arow, smem, red); break;
            case 8: hy4_moe_m1_gemm<8, ST, WARPS>(a.tr[e * 3 + mat], I / 16, cb, H, arow, smem, red); break;
            case 15: hy4_moe_m1_gemm<15, ST, WARPS>(a.tr[e * 3 + mat], I / 16, cb, H, arow, smem, red); break;
            case 25: hy4_moe_m1_gemm<25, ST, WARPS>(a.tr[e * 3 + mat], I / 16, cb, H, arow, smem, red); break;
            case 35: hy4_moe_m1_gemm<35, ST, WARPS>(a.tr[e * 3 + mat], I / 16, cb, H, arow, smem, red); break;
            default: break;
        }
        if (warp == 0) {
            float v0, v1, v2, v3;
            red_rot<WARPS>(red, lane, v0, v1, v2, v3);
            const uint2 sv = *reinterpret_cast<const uint2*>(a.sv[e * 3 + mat] + n);
            const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
            __nv_bfloat162 o01 = __floats2bfloat162_rn(v0 * RSQRT128 * __low2float(s01), v1 * RSQRT128 * __high2float(s01));
            __nv_bfloat162 o23 = __floats2bfloat162_rn(v2 * RSQRT128 * __low2float(s23), v3 * RSQRT128 * __high2float(s23));
            if (mat == 0) {
                g01_r = o01; g23_r = o23;
            } else {
                uint2 gr2, ur2;
                gr2.x = *reinterpret_cast<const uint32_t*>(&g01_r); gr2.y = *reinterpret_cast<const uint32_t*>(&g23_r);
                ur2.x = *reinterpret_cast<const uint32_t*>(&o01); ur2.y = *reinterpret_cast<const uint32_t*>(&o23);
                const uint2 sr = *reinterpret_cast<const uint2*>(a.su[e * 3 + 2] + n);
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
                const __half2 d01 = *reinterpret_cast<const __half2*>(&sr.x), d23 = *reinterpret_cast<const __half2*>(&sr.y);
                float w0 = v[0] * __low2float(d01), w1 = v[1] * __high2float(d01);
                float w2 = v[2] * __low2float(d23), w3 = v[3] * __high2float(d23);
                wht128(w0, w1, w2, w3, lane);
                __half2 h01 = __floats2half2_rn(w0 * RSQRT128, w1 * RSQRT128);
                __half2 h23 = __floats2half2_rn(w2 * RSQRT128, w3 * RSQRT128);
                uint2 o; o.x = *reinterpret_cast<uint32_t*>(&h01); o.y = *reinterpret_cast<uint32_t*>(&h23);
                *reinterpret_cast<uint2*>(XD + (size_t)p * I + n) = o;
            }
        }
    }
}

template <int ST, int WARPS>
__global__ void __launch_bounds__(32 * WARPS) hy4_moe_down_m1_kernel(const int* __restrict__ IDS,
        MoEArgs a, const __half* __restrict__ XD, float* __restrict__ YD, int H, int I) {
    extern __shared__ uint32_t smem[];
    pdl_wait();
    pdl_trigger();
    const int p = (int)blockIdx.y, e = IDS[p], cb = (int)blockIdx.x;
    if (e < 0) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float* red = reinterpret_cast<float*>(smem);
    const __half* arow = XD + (size_t)p * I;
    switch (a.kb[e * 3 + 2]) {
        case 2: hy4_moe_m1_gemm<2, ST, WARPS>(a.tr[e * 3 + 2], H / 16, cb, I, arow, smem, red); break;
        case 3: hy4_moe_m1_gemm<3, ST, WARPS>(a.tr[e * 3 + 2], H / 16, cb, I, arow, smem, red); break;
        case 4: hy4_moe_m1_gemm<4, ST, WARPS>(a.tr[e * 3 + 2], H / 16, cb, I, arow, smem, red); break;
        case 5: hy4_moe_m1_gemm<5, ST, WARPS>(a.tr[e * 3 + 2], H / 16, cb, I, arow, smem, red); break;
        case 6: hy4_moe_m1_gemm<6, ST, WARPS>(a.tr[e * 3 + 2], H / 16, cb, I, arow, smem, red); break;
        case 7: hy4_moe_m1_gemm<7, ST, WARPS>(a.tr[e * 3 + 2], H / 16, cb, I, arow, smem, red); break;
        case 8: hy4_moe_m1_gemm<8, ST, WARPS>(a.tr[e * 3 + 2], H / 16, cb, I, arow, smem, red); break;
        case 15: hy4_moe_m1_gemm<15, ST, WARPS>(a.tr[e * 3 + 2], H / 16, cb, I, arow, smem, red); break;
        case 25: hy4_moe_m1_gemm<25, ST, WARPS>(a.tr[e * 3 + 2], H / 16, cb, I, arow, smem, red); break;
        case 35: hy4_moe_m1_gemm<35, ST, WARPS>(a.tr[e * 3 + 2], H / 16, cb, I, arow, smem, red); break;
        default: break;
    }
    if (warp == 0) {
        float v0, v1, v2, v3;
        red_rot<WARPS>(red, lane, v0, v1, v2, v3);
        const int n = cb * 128 + 4 * lane;
        const uint2 sv = *reinterpret_cast<const uint2*>(a.sv[e * 3 + 2] + n);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
        *reinterpret_cast<float4*>(YD + (size_t)p * H + n) = make_float4(
            v0 * RSQRT128 * __low2float(s01), v1 * RSQRT128 * __high2float(s01),
            v2 * RSQRT128 * __low2float(s23), v3 * RSQRT128 * __high2float(s23));
    }
}

template <int ST, int WARPS>
__global__ void __launch_bounds__(32 * WARPS, 4) hy4_moe_gud_clamp_m1_kb35_kernel(const int* __restrict__ IDS,
        MoEArgs a, const __half* __restrict__ XS, __half* __restrict__ XD, int H, int I, float clim) {
    extern __shared__ uint32_t smem[];
    pdl_wait();
    pdl_trigger();
    const int p = (int)blockIdx.y, e = IDS[p], cb = (int)blockIdx.x;
    if (e < 0) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float* red = reinterpret_cast<float*>(smem);
    const int n = cb * 128 + 4 * lane;
    __nv_bfloat162 g01_r{}, g23_r{};
#pragma unroll 1
    for (int mat = 0; mat < 2; ++mat) {
        if (mat) __syncthreads();
        const __half* arow = XS + ((size_t)p * 2 + mat) * H;
        hy4_moe_m1_gemm<35, ST, WARPS>(a.tr[e * 3 + mat], I / 16, cb, H, arow, smem, red);
        if (warp == 0) {
            float v0, v1, v2, v3;
            red_rot<WARPS>(red, lane, v0, v1, v2, v3);
            const uint2 sv = *reinterpret_cast<const uint2*>(a.sv[e * 3 + mat] + n);
            const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
            __nv_bfloat162 o01 = __floats2bfloat162_rn(v0 * RSQRT128 * __low2float(s01), v1 * RSQRT128 * __high2float(s01));
            __nv_bfloat162 o23 = __floats2bfloat162_rn(v2 * RSQRT128 * __low2float(s23), v3 * RSQRT128 * __high2float(s23));
            if (mat == 0) {
                g01_r = o01; g23_r = o23;
            } else {
                uint2 gr2, ur2;
                gr2.x = *reinterpret_cast<const uint32_t*>(&g01_r); gr2.y = *reinterpret_cast<const uint32_t*>(&g23_r);
                ur2.x = *reinterpret_cast<const uint32_t*>(&o01); ur2.y = *reinterpret_cast<const uint32_t*>(&o23);
                const uint2 sr = *reinterpret_cast<const uint2*>(a.su[e * 3 + 2] + n);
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
                const __half2 d01 = *reinterpret_cast<const __half2*>(&sr.x), d23 = *reinterpret_cast<const __half2*>(&sr.y);
                float w0 = v[0] * __low2float(d01), w1 = v[1] * __high2float(d01);
                float w2 = v[2] * __low2float(d23), w3 = v[3] * __high2float(d23);
                wht128(w0, w1, w2, w3, lane);
                __half2 h01 = __floats2half2_rn(w0 * RSQRT128, w1 * RSQRT128);
                __half2 h23 = __floats2half2_rn(w2 * RSQRT128, w3 * RSQRT128);
                uint2 o; o.x = *reinterpret_cast<uint32_t*>(&h01); o.y = *reinterpret_cast<uint32_t*>(&h23);
                *reinterpret_cast<uint2*>(XD + (size_t)p * I + n) = o;
            }
        }
    }
}

template <int ST, int WARPS>
__global__ void __launch_bounds__(32 * WARPS, 4) hy4_moe_down_m1_kb35_kernel(const int* __restrict__ IDS,
        MoEArgs a, const __half* __restrict__ XD, float* __restrict__ YD, int H, int I) {
    extern __shared__ uint32_t smem[];
    pdl_wait();
    pdl_trigger();
    const int p = (int)blockIdx.y, e = IDS[p], cb = (int)blockIdx.x;
    if (e < 0) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float* red = reinterpret_cast<float*>(smem);
    const __half* arow = XD + (size_t)p * I;
    hy4_moe_m1_gemm<35, ST, WARPS>(a.tr[e * 3 + 2], H / 16, cb, I, arow, smem, red);
    if (warp == 0) {
        float v0, v1, v2, v3;
        red_rot<WARPS>(red, lane, v0, v1, v2, v3);
        const int n = cb * 128 + 4 * lane;
        const uint2 sv = *reinterpret_cast<const uint2*>(a.sv[e * 3 + 2] + n);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x), s23 = *reinterpret_cast<const __half2*>(&sv.y);
        *reinterpret_cast<float4*>(YD + (size_t)p * H + n) = make_float4(
            v0 * RSQRT128 * __low2float(s01), v1 * RSQRT128 * __high2float(s01),
            v2 * RSQRT128 * __low2float(s23), v3 * RSQRT128 * __high2float(s23));
    }
}

void hy4_moe_m1_fused(torch::Tensor x, torch::Tensor ids, torch::Tensor tr, torch::Tensor kb, torch::Tensor su,
                      torch::Tensor sv, torch::Tensor xs, torch::Tensor xd, torch::Tensor yd,
                      int64_t kbmax, double lim, bool all35) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int k = (int)ids.numel(), H = (int)x.size(1), I = (int)xd.size(1);
    TORCH_CHECK(g_moe_warps == 4 && g_moe_st == 3, "hy4_moe_m1_fused requires warps=4, st=3");
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && x.size(0) == 1 && x.stride(1) == 1 && H % 128 == 0 && I % 128 == 0, "x");
    TORCH_CHECK(ids.dtype() == torch::kInt && ids.is_contiguous(), "ids");
    TORCH_CHECK(xs.dtype() == torch::kHalf && xs.is_contiguous() && xd.dtype() == torch::kHalf && xd.is_contiguous(), "xs/xd");
    TORCH_CHECK(yd.dtype() == torch::kFloat && yd.is_contiguous() && yd.size(0) == k && yd.size(1) == H, "yd");
    const MoEArgs args = moe_args(tr, kb, su, sv);
    launch(hy4_moe_gu_stage_m1_kernel, dim3(k), dim3(128), 0, st,
        (const __nv_bfloat16*)x.data_ptr(), (const int*)ids.data_ptr(), args, (__half*)xs.data_ptr(), H);
    const size_t stages = (size_t)4 * 3 * (8 * tile_u32((int)kbmax) + 8) * 4;
    const size_t red = (size_t)4 * 128 * 4;
    const size_t smem = stages > red ? stages : red;
    const float clim = lim > 0.0 ? (float)at::BFloat16((float)lim) : 0.0f;
    if (all35) {
        launch(hy4_moe_gud_clamp_m1_kb35_kernel<3, 4>, dim3(I / 128, k), dim3(128), smem, st,
            (const int*)ids.data_ptr(), args, (const __half*)xs.data_ptr(), (__half*)xd.data_ptr(), H, I, clim);
        launch(hy4_moe_down_m1_kb35_kernel<3, 4>, dim3(H / 128, k), dim3(128), smem, st,
            (const int*)ids.data_ptr(), args, (const __half*)xd.data_ptr(), (float*)yd.data_ptr(), H, I);
    } else {
        launch(hy4_moe_gud_clamp_m1_kernel<3, 4>, dim3(I / 128, k), dim3(128), smem, st,
            (const int*)ids.data_ptr(), args, (const __half*)xs.data_ptr(), (__half*)xd.data_ptr(), H, I, clim);
        launch(hy4_moe_down_m1_kernel<3, 4>, dim3(H / 128, k), dim3(128), smem, st,
            (const int*)ids.data_ptr(), args, (const __half*)xd.data_ptr(), (float*)yd.data_ptr(), H, I);
    }
}
