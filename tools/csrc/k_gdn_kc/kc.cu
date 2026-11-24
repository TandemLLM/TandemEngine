#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <stdint.h>

// The gated delta rule with a decay a key channel (tools/k_gdn_kc.py): fn_seq_kernels' gdn_pre and gdn_rows bodies
// (tools/csrc/fn_seq_kernels/seq.cu) with the gate g = lower sigmoid(exp(A_log[h]) (f + dt_bias[h, k])) one a
// (head, key channel) from fp32 gate rows, beta = sigmoid(b) (rounded to bf16 when asked), and each key row of the
// state decayed by its own exp(g). The tile layout, the reductions and the parked-row fold are seq.cu's.

namespace {

constexpr int DK = 128;   // key and value dims of a head (the tile layout below)

__device__ __forceinline__ float bfr(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
__device__ __forceinline__ float b2f(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" :::); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ------------------------------------------------------------------------------ conv + gates
// grid (nC + nG, M), 256 threads. CTA x < nC: 256 channels of row m, seq.cu's conv: the window [tap3, tap2, tap1,
// x_m], SRC[m][j] a row of the block (>= 0) or state column -1 - SRC, acc = fma over the taps in order,
// y = bf16(silu(acc)); SHIFT (one row): the state becomes [col1, col2, x]. CTA x >= nC: gate value t of row m,
// t < W = H DK the decay g[h, k] (h = t / DK), W <= t < W + H the beta of head t - W.
__global__ void __launch_bounds__(256) kc_pre_kernel(const __nv_bfloat16* __restrict__ X, int ldx,
        __nv_bfloat16* __restrict__ CS, const __nv_bfloat16* __restrict__ W_, const int* __restrict__ SRC,
        __nv_bfloat16* __restrict__ Y, int ldy, int C, int nC,
        const float* __restrict__ AB, int ldab, const float* __restrict__ ALOG,
        const float* __restrict__ DTB, float* __restrict__ G, float* __restrict__ BETA, int H, float lower,
        int beta_bf16, int shift) {
    pdl_wait();
    pdl_trigger();
    const int m = blockIdx.y;
    if ((int)blockIdx.x >= nC) {
        const int W = H * DK;
        const int t = ((int)blockIdx.x - nC) * 256 + threadIdx.x;
        if (t < W) {
            const float f = AB[(size_t)m * ldab + t] + DTB[t];
            const float z = f * ::expf(ALOG[t / DK]);
            G[(size_t)m * W + t] = (1.0f / (1.0f + ::expf(-z))) * lower;
        } else if (t < W + H) {
            const float b = AB[(size_t)m * ldab + t];
            const float be = 1.0f / (1.0f + ::expf(-b));
            BETA[(size_t)m * H + (t - W)] = beta_bf16 ? bfr(be) : be;
        }
        return;
    }
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    const float x = b2f(X[(size_t)m * ldx + c]);
    float tap[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int s = SRC[m * 3 + j];
        tap[j] = s >= 0 ? b2f(X[(size_t)s * ldx + c]) : b2f(CS[(size_t)c * 3 + (-1 - s)]);
    }
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < 3; ++j) acc = fmaf(tap[j], b2f(W_[(size_t)c * 4 + j]), acc);
    acc = fmaf(x, b2f(W_[(size_t)c * 4 + 3]), acc);
    Y[(size_t)m * ldy + c] = __float2bfloat16_rn(acc / (1.0f + ::expf(-acc)));
    if (shift) {
        const __nv_bfloat16 s1 = CS[(size_t)c * 3 + 1], s2 = CS[(size_t)c * 3 + 2];
        CS[(size_t)c * 3 + 0] = s1;
        CS[(size_t)c * 3 + 1] = s2;
        CS[(size_t)c * 3 + 2] = X[(size_t)m * ldx + c];
    }
}

// ------------------------------------------------------------------------------ recurrence
// seq.cu's gdn_row with the decay a key row: lane l holds key rows l + 32 j, so its four rows decay by
// exp(g[h, l + 32 j]); GR is the row's gates [H, DK]. OUT null: no output (a parked row).
__device__ __forceinline__ void kc_row(float (&s)[4][4], const __nv_bfloat16* __restrict__ row, int koff, int voff,
        const float* __restrict__ GR, float beta, int h, int hk, int lane, int c0, __nv_bfloat16* __restrict__ out) {
    float q[4], k[4], eg[4], qq = 0.f, kk = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        q[j] = b2f(row[hk * DK + lane + 32 * j]);
        k[j] = b2f(row[koff + hk * DK + lane + 32 * j]);
        qq = fmaf(q[j], q[j], qq);
        kk = fmaf(k[j], k[j], kk);
        eg[j] = ::expf(GR[h * DK + lane + 32 * j]);
    }
    const float rq = rsqrtf(warp_sum(qq) + 1e-6f) * 0.08838834764831845f;
    const float rk = rsqrtf(warp_sum(kk) + 1e-6f);
#pragma unroll
    for (int j = 0; j < 4; ++j) { q[j] *= rq; k[j] *= rk; }
    float o4[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float p = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) { s[j][c] *= eg[j]; p = fmaf(s[j][c], k[j], p); }
        const float kv = warp_sum(p);
        const float delta = (b2f(row[voff + h * DK + c0 + c]) - kv) * beta;
        float o = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) { s[j][c] = fmaf(k[j], delta, s[j][c]); o = fmaf(s[j][c], q[j], o); }
        o4[c] = warp_sum(o);
    }
    if (out != nullptr && lane == 0) {
#pragma unroll
        for (int c = 0; c < 4; ++c) out[c0 + c] = __float2bfloat16_rn(o4[c]);
    }
}

__device__ __forceinline__ void tile_load(float (&s)[4][4], const float* __restrict__ src, int lane, int c0) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 t = *reinterpret_cast<const float4*>(src + (size_t)(lane + 32 * j) * DK + c0);
        s[j][0] = t.x; s[j][1] = t.y; s[j][2] = t.z; s[j][3] = t.w;
    }
}

__device__ __forceinline__ void tile_store(const float (&s)[4][4], float* __restrict__ dst, int lane, int c0) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
        *reinterpret_cast<float4*>(dst + (size_t)(lane + 32 * j) * DK + c0) = make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
}

// grid (H, DK / 16), 128 threads: CTA (h, vb) owns columns vb 16 .. vb 16 + 15 of head h's state. First the parked
// rows (PRE, *PN of them, read here on the device): the entry tile walked over them and written back. Then the
// block's rows, CTL[m] = (load, save) as seq.cu's: load -1 the previous row's tile, -2 the entry state S, >= 0 a
// scratch slot; save >= 0 leaves the tile there. WRITE: the last row's tile back to S. M = 0 with rows parked is
// the flush: the fold alone.
__global__ void __launch_bounds__(128) kc_rows_kernel(const __nv_bfloat16* __restrict__ QKV, int ldq,
        int koff, int voff, const float* __restrict__ G, const float* __restrict__ BETA,
        float* __restrict__ S, float* __restrict__ STK, const int* __restrict__ CTL, int M,
        __nv_bfloat16* __restrict__ OUT, int H, int REP, int write,
        const __nv_bfloat16* __restrict__ PRE, int ldp, const float* __restrict__ PG, const float* __restrict__ PB,
        const int* __restrict__ PN) {
    pdl_wait();
    pdl_trigger();
    const int h = blockIdx.x, vb = blockIdx.y;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int c0 = vb * 16 + warp * 4;
    const int hk = h / REP;
    const size_t hs = (size_t)h * DK * DK;
    const size_t gw = (size_t)H * DK;
    float s[4][4];
    const int P = PN != nullptr ? *PN : 0;
    if (P > 0) {
        tile_load(s, S + hs, lane, c0);
        for (int p = 0; p < P; ++p)
            kc_row(s, PRE + (size_t)p * ldp, koff, voff, PG + (size_t)p * gw, PB[(size_t)p * H + h], h, hk, lane, c0,
                   nullptr);
        tile_store(s, S + hs, lane, c0);
    }
    for (int m = 0; m < M; ++m) {
        const int ld = CTL[2 * m], sv = CTL[2 * m + 1];
        if (ld != -1 || m == 0)
            tile_load(s, (ld >= 0) ? STK + (size_t)ld * H * DK * DK + hs : S + hs, lane, c0);
        kc_row(s, QKV + (size_t)m * ldq, koff, voff, G + (size_t)m * gw, BETA[(size_t)m * H + h], h, hk, lane, c0,
               OUT + ((size_t)m * H + h) * DK);
        if (sv >= 0) tile_store(s, STK + (size_t)sv * H * DK * DK + hs, lane, c0);
    }
    if (write && M > 0) tile_store(s, S + hs, lane, c0);
}

}  // namespace

static int g_pdl = 1;

template <typename... KArgs, typename... Args>
static void launch(void (*k)(KArgs...), dim3 grid, dim3 block, cudaStream_t st, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = 0; cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = g_pdl;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, k, static_cast<KArgs>(args)...);
    TORCH_CHECK(e == cudaSuccess, "k_gdn_kc launch: ", cudaGetErrorString(e));
}

void kc_set_pdl(int64_t on) { g_pdl = on ? 1 : 0; }

void kc_pre(torch::Tensor x, torch::Tensor cs, torch::Tensor w, torch::Tensor src, torch::Tensor y, torch::Tensor ab,
            torch::Tensor alog, torch::Tensor dtb, torch::Tensor g, torch::Tensor beta, double lower, bool beta_bf16,
            bool shift) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int M = x.size(0), C = y.size(1), H = alog.numel(), W = H * DK;
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && x.stride(1) == 1 && x.size(1) >= C, "x bf16 [M, >= C]");
    TORCH_CHECK(cs.dtype() == torch::kBFloat16 && cs.is_contiguous() && cs.numel() == (int64_t)C * 3, "conv state bf16 [C, 3]");
    TORCH_CHECK(w.dtype() == torch::kBFloat16 && w.is_contiguous() && w.numel() == (int64_t)C * 4, "conv weight bf16 [C, 4]");
    TORCH_CHECK(src.dtype() == torch::kInt && src.is_contiguous() && src.numel() == M * 3, "src int32 [M, 3]");
    TORCH_CHECK(y.dtype() == torch::kBFloat16 && y.is_contiguous() && y.size(0) == M, "y bf16 [M, C]");
    TORCH_CHECK(ab.dtype() == torch::kFloat && ab.stride(1) == 1 && ab.size(0) == M && ab.size(1) == W + H,
                "ab fp32 [M, H 128 + H]");
    TORCH_CHECK(alog.dtype() == torch::kFloat && alog.is_contiguous() && dtb.dtype() == torch::kFloat
                && dtb.is_contiguous() && dtb.numel() == W, "A_log fp32 [H], dt_bias fp32 [H 128]");
    TORCH_CHECK(g.dtype() == torch::kFloat && g.is_contiguous() && g.numel() == (int64_t)M * W, "g fp32 [M, H, 128]");
    TORCH_CHECK(beta.dtype() == torch::kFloat && beta.is_contiguous() && beta.numel() == (int64_t)M * H, "beta fp32 [M, H]");
    TORCH_CHECK(!shift || M == 1, "the state shifts in a one-row call only");
    if (M == 0) return;
    const int nC = (C + 255) / 256, nG = (W + H + 255) / 256;
    launch(kc_pre_kernel, dim3(nC + nG, M), dim3(256), st, (const __nv_bfloat16*)x.data_ptr(), (int)x.stride(0),
        (__nv_bfloat16*)cs.data_ptr(), (const __nv_bfloat16*)w.data_ptr(), (const int*)src.data_ptr(),
        (__nv_bfloat16*)y.data_ptr(), (int)y.stride(0), C, nC, (const float*)ab.data_ptr(), (int)ab.stride(0),
        (const float*)alog.data_ptr(), (const float*)dtb.data_ptr(), (float*)g.data_ptr(), (float*)beta.data_ptr(),
        H, (float)lower, beta_bf16 ? 1 : 0, shift ? 1 : 0);
}

void kc_rows(torch::Tensor qkv, int64_t koff, int64_t voff, torch::Tensor g, torch::Tensor beta, torch::Tensor S,
             torch::Tensor stk, torch::Tensor ctl, torch::Tensor out, int64_t rep, bool write,
             c10::optional<torch::Tensor> pre, c10::optional<torch::Tensor> pg, c10::optional<torch::Tensor> pb,
             c10::optional<torch::Tensor> pn) {
    const at::cuda::OptionalCUDAGuard guard(S.device());
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    const int M = qkv.size(0), H = S.size(-3);
    TORCH_CHECK(qkv.dtype() == torch::kBFloat16 && qkv.stride(1) == 1, "qkv bf16 [M, C]");
    TORCH_CHECK(S.dtype() == torch::kFloat && S.is_contiguous() && S.size(-1) == DK && S.size(-2) == DK, "S fp32 [H, 128, 128]");
    TORCH_CHECK(stk.dtype() == torch::kFloat && stk.is_contiguous(), "scratch fp32");
    TORCH_CHECK(ctl.dtype() == torch::kInt && ctl.is_contiguous() && ctl.numel() == 2 * M, "ctl int32 [M, 2]");
    TORCH_CHECK(g.dtype() == torch::kFloat && g.is_contiguous() && g.numel() == (int64_t)M * H * DK, "g fp32 [M, H, 128]");
    TORCH_CHECK(beta.dtype() == torch::kFloat && beta.is_contiguous() && beta.numel() == (int64_t)M * H, "beta fp32 [M, H]");
    TORCH_CHECK(out.dtype() == torch::kBFloat16 && out.is_contiguous() && out.numel() == (int64_t)M * H * DK, "out bf16 [M, H, 128]");
    const bool has_pre = pn.has_value();
    TORCH_CHECK(!has_pre || (pre.has_value() && pg.has_value() && pb.has_value() && pre->dtype() == torch::kBFloat16
                && pre->stride(1) == 1 && pg->dtype() == torch::kFloat && pg->is_contiguous()
                && pg->size(0) == pre->size(0) && pg->numel() == pre->size(0) * (int64_t)H * DK
                && pb->dtype() == torch::kFloat && pb->is_contiguous() && pn->dtype() == torch::kInt),
                "parked rows: pre bf16 [P, C], pg fp32 [P, H, 128], pb fp32 [P, H], pn int32 [1]");
    if (M == 0 && !has_pre) return;
    launch(kc_rows_kernel, dim3(H, DK / 16), dim3(128), st, (const __nv_bfloat16*)qkv.data_ptr(), (int)qkv.stride(0),
        (int)koff, (int)voff, (const float*)g.data_ptr(), (const float*)beta.data_ptr(), (float*)S.data_ptr(),
        (float*)stk.data_ptr(), (const int*)ctl.data_ptr(), M, (__nv_bfloat16*)out.data_ptr(), H, (int)rep, write ? 1 : 0,
        has_pre ? (const __nv_bfloat16*)pre->data_ptr() : (const __nv_bfloat16*)nullptr, has_pre ? (int)pre->stride(0) : 0,
        has_pre ? (const float*)pg->data_ptr() : (const float*)nullptr, has_pre ? (const float*)pb->data_ptr() : (const float*)nullptr,
        has_pre ? (const int*)pn->data_ptr() : (const int*)nullptr);
}
