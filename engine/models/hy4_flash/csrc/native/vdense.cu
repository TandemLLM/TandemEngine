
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

template <int KB>
static void hy4_vdense_launch(const torch::Tensor& x, const torch::Tensor& t, const torch::Tensor& suh,
                              const torch::Tensor& svh, torch::Tensor& y, int heads, int per, int off, cudaStream_t st) {
    constexpr int ST = 3, WARPS = 8, TW = tile_u32(KB);
    const int MH = x.size(0), M = MH / heads, Kin = x.size(1), V = y.size(1);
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
