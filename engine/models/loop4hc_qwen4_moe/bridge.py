"""CUDA-Graph-safe, bitwise row-invariant FP32 Depth-AttnRes bridges and Loop4-HC residual seam.

Implements:
  - `Loop4HCPreFoldedWorkspaceEntry`: 4-stream Depth-AttnRes workspace entry bridge
  - `Loop4HCPreFoldedCrossPassMixer`: 4-stream Depth-AttnRes cross-pass mixer at QSA exits
  - `apply_loop_cd_hidden`: CUDA-Graph-safe per-stream RMS-matched LoopCD-Hidden extrapolation
  - `LoopAction` & `Loop4HCMixerHC(Qwen4MixerHC)`: opaque `(h, n, lbuf)` residual stream seam
    keeping every tensor operation strictly inside bound `Step`s and always `.clone()`-ing saved
    stream tensors to prevent in-place `inject_norm` aliasing during chunk prefill (`M >= 512`).

Row-invariance contract (`self_check` asserts `torch.equal(got[r], want[i])` for `M=1` vs `M=2..32`):
  - CPU: explicit per-row execution whenever `M > 1`.
  - CUDA (`M <= 32`, `row` and `block` regimes): pure-FP32 per-row Triton kernels (fixed sequential
    K-reduction loop, zero TF32, zero cuBLAS batch-size heuristics, zero host syncs).
  - CUDA (`M > 32`, `chunk` prefill): low-HBM BF16-TC chunk bridges + FP32 Triton norms/attention/gating
    for `bfloat16` residual streams, and pure-FP32 cuBLAS (`allow_tf32=False`) for `float32`/`float16`
    inputs (`Props(False, "G", False)` on the bound chunk step).
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch import nn

from engine.methods.ops.base import Props, Step, check_regime
from engine.models.qwen4_moe.describe import BLOCK_ROWS, Qwen4MixerHC

_R = Props(True, "R", True)
_G = Props(False, "G", False)

ROW_INVARIANT_MAX_M = BLOCK_ROWS

try:
    import triton as _triton
    import triton.language as _tl
    _HAVE_TRITON = True
except Exception:  # noqa: BLE001
    _HAVE_TRITON = False


# ------------------------------------------------------------------ Ref-counted FP32 no-TF32 guard (chunk prefill)
class _Fp32NoTF32:
    """Thread-safe ref-counted guard disabling TF32 for FP32 cuBLAS matmuls on CUDA."""

    _lk = threading.Lock()
    _inside = 0
    _saved_prec: str | None = None

    def __enter__(self):
        cls = type(self)
        with cls._lk:
            if cls._inside == 0:
                prec = torch.get_float32_matmul_precision()
                if prec != "highest":
                    torch.set_float32_matmul_precision("highest")
                cls._saved_prec = prec
            cls._inside += 1
        return self

    def __exit__(self, *exc):
        cls = type(self)
        with cls._lk:
            cls._inside -= 1
            if cls._inside == 0:
                prec = cls._saved_prec
                cls._saved_prec = None
                if prec is not None and prec != "highest":
                    torch.set_float32_matmul_precision(prec)
        return False


# ------------------------------------------------------------------ Pure-FP32 Row-Invariant Triton Kernels
if _HAVE_TRITON:

    @_triton.jit
    def _row_invariant_fp32_mm_kernel(
        X, W_T, Y,
        M, K, N,
        s_xm, s_xk, s_wk, s_wn, s_ym, s_yn,
        BLOCK_N: _tl.constexpr, BLOCK_K: _tl.constexpr,
    ):
        """Pure-FP32 per-row matmul `Y[m, n] = sum_k X[m, k] * W_T[k, n]` with fixed K-reduction order."""
        pid_m = _tl.program_id(0)
        pid_n = _tl.program_id(1)
        rn = pid_n * BLOCK_N + _tl.arange(0, BLOCK_N)
        mn = rn < N
        acc = _tl.zeros((BLOCK_N,), dtype=_tl.float32)
        for k0 in range(0, K, BLOCK_K):
            rk = k0 + _tl.arange(0, BLOCK_K)
            mk = rk < K
            x_vec = _tl.load(X + pid_m * s_xm + rk * s_xk, mask=mk, other=0.0).to(_tl.float32)
            w_blk = _tl.load(
                W_T + rk[:, None] * s_wk + rn[None, :] * s_wn,
                mask=mk[:, None] & mn[None, :],
                other=0.0,
            ).to(_tl.float32)
            acc += _tl.sum(x_vec[:, None] * w_blk, axis=0)
        _tl.store(Y + pid_m * s_ym + rn * s_yn, acc, mask=mn)

    @_triton.jit
    def _row_invariant_fp32_stream_proj_kernel(
        X, W, BIAS, Y,
        N_ROWS, HC, D, Q,
        s_xr, s_xd, s_wh, s_wd, s_wq, s_bh, s_bq, s_yr, s_yq,
        HAS_BIAS: _tl.constexpr, BLOCK_N: _tl.constexpr, BLOCK_K: _tl.constexpr,
    ):
        """Per-stream FP32 projection `Y[r, q] = sum_d X[r, d] * W[r % HC, d, q] (+ BIAS[r % HC, q])`."""
        pid_r = _tl.program_id(0)
        pid_n = _tl.program_id(1)
        h = pid_r % HC
        rn = pid_n * BLOCK_N + _tl.arange(0, BLOCK_N)
        mn = rn < Q
        acc = _tl.zeros((BLOCK_N,), dtype=_tl.float32)
        for k0 in range(0, D, BLOCK_K):
            rk = k0 + _tl.arange(0, BLOCK_K)
            mk = rk < D
            x_vec = _tl.load(X + pid_r * s_xr + rk * s_xd, mask=mk, other=0.0).to(_tl.float32)
            w_blk = _tl.load(
                W + h * s_wh + rk[:, None] * s_wd + rn[None, :] * s_wq,
                mask=mk[:, None] & mn[None, :],
                other=0.0,
            ).to(_tl.float32)
            acc += _tl.sum(x_vec[:, None] * w_blk, axis=0)
        if HAS_BIAS:
            acc += _tl.load(BIAS + h * s_bh + rn * s_bq, mask=mn, other=0.0).to(_tl.float32)
        _tl.store(Y + pid_r * s_yr + rn * s_yq, acc, mask=mn)

    @_triton.jit
    def _row_invariant_rmsnorm_kernel(
        X, W, Y,
        HC, D, s_xr, s_yr, s_wh, eps,
        HAS_W: _tl.constexpr, OUT_DTYPE: _tl.constexpr, BLOCK_D: _tl.constexpr,
    ):
        """1-program-per-row FP32 RMSNorm (optional per-stream weight `W[HC, D]`, configurable output dtype)."""
        pid_r = _tl.program_id(0)
        h = pid_r % HC
        sq_vec = _tl.zeros((BLOCK_D,), dtype=_tl.float32)
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + _tl.arange(0, BLOCK_D)
            mask = offs < D
            xv = _tl.load(X + pid_r * s_xr + offs, mask=mask, other=0.0).to(_tl.float32)
            sq_vec += xv * xv
        inv_rms = _tl.rsqrt(_tl.sum(sq_vec, axis=0) / D + eps)
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + _tl.arange(0, BLOCK_D)
            mask = offs < D
            xv = _tl.load(X + pid_r * s_xr + offs, mask=mask, other=0.0).to(_tl.float32)
            yv = xv * inv_rms
            if HAS_W:
                wv = _tl.load(W + h * s_wh + offs, mask=mask, other=0.0).to(_tl.float32)
                yv = yv * wv
            if OUT_DTYPE == 1:
                _tl.store(Y + pid_r * s_yr + offs, yv.to(_tl.bfloat16), mask=mask)
            elif OUT_DTYPE == 2:
                _tl.store(Y + pid_r * s_yr + offs, yv.to(_tl.float16), mask=mask)
            else:
                _tl.store(Y + pid_r * s_yr + offs, yv, mask=mask)

    @_triton.jit
    def _row_invariant_rms_match_kernel(
        SRC, REF, OUT,
        D, s_sr, s_rr, s_or, eps,
        OUT_DTYPE: _tl.constexpr, BLOCK_D: _tl.constexpr,
    ):
        """1-program-per-row FP32 per-stream RMS match `src * (rms(ref) / rms(src))`."""
        pid_r = _tl.program_id(0)
        ss_vec = _tl.zeros((BLOCK_D,), dtype=_tl.float32)
        rs_vec = _tl.zeros((BLOCK_D,), dtype=_tl.float32)
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + _tl.arange(0, BLOCK_D)
            mask = offs < D
            sv = _tl.load(SRC + pid_r * s_sr + offs, mask=mask, other=0.0).to(_tl.float32)
            rv = _tl.load(REF + pid_r * s_rr + offs, mask=mask, other=0.0).to(_tl.float32)
            ss_vec += sv * sv
            rs_vec += rv * rv
        src_rms = _tl.sqrt(_tl.sum(ss_vec, axis=0) / D + eps)
        ref_rms = _tl.sqrt(_tl.sum(rs_vec, axis=0) / D + eps)
        scale = ref_rms / src_rms
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + _tl.arange(0, BLOCK_D)
            mask = offs < D
            sv = _tl.load(SRC + pid_r * s_sr + offs, mask=mask, other=0.0).to(_tl.float32)
            yv = sv * scale
            if OUT_DTYPE == 1:
                _tl.store(OUT + pid_r * s_or + offs, yv.to(_tl.bfloat16), mask=mask)
            elif OUT_DTYPE == 2:
                _tl.store(OUT + pid_r * s_or + offs, yv.to(_tl.float16), mask=mask)
            else:
                _tl.store(OUT + pid_r * s_or + offs, yv, mask=mask)

    @_triton.jit
    def _row_invariant_qk_softmax_kernel(
        Q_ptr, K_ptr, BIAS_ptr, ALPHA_ptr,
        K_CAND, HC, Q_DIM, scale,
        s_qm, s_qh, s_km, s_kc, s_kh, s_bc, s_bh, s_am, s_ac, s_ah,
        BLOCK_Q: _tl.constexpr,
    ):
        """1-program-per-(row, stream) FP32 Q·K dot product + slot bias + softmax over candidates."""
        pid = _tl.program_id(0)
        m = pid // HC
        h = pid % HC
        max_l = -1e38
        for c in range(K_CAND):
            dot_vec = _tl.zeros((BLOCK_Q,), dtype=_tl.float32)
            for q0 in range(0, Q_DIM, BLOCK_Q):
                rq = q0 + _tl.arange(0, BLOCK_Q)
                mq = rq < Q_DIM
                qv = _tl.load(Q_ptr + m * s_qm + h * s_qh + rq, mask=mq, other=0.0).to(_tl.float32)
                kv = _tl.load(K_ptr + m * s_km + c * s_kc + h * s_kh + rq, mask=mq, other=0.0).to(_tl.float32)
                dot_vec += qv * kv
            bv = _tl.load(BIAS_ptr + c * s_bc + h * s_bh).to(_tl.float32)
            logit = _tl.sum(dot_vec, axis=0) * scale + bv
            _tl.store(ALPHA_ptr + m * s_am + c * s_ac + h * s_ah, logit)
            max_l = _tl.maximum(max_l, logit)
        sum_e = 0.0
        for c in range(K_CAND):
            logit = _tl.load(ALPHA_ptr + m * s_am + c * s_ac + h * s_ah).to(_tl.float32)
            ev = _tl.exp(logit - max_l)
            _tl.store(ALPHA_ptr + m * s_am + c * s_ac + h * s_ah, ev)
            sum_e += ev
        for c in range(K_CAND):
            ev = _tl.load(ALPHA_ptr + m * s_am + c * s_ac + h * s_ah).to(_tl.float32)
            _tl.store(ALPHA_ptr + m * s_am + c * s_ac + h * s_ah, ev / sum_e)

    @_triton.jit
    def _row_invariant_weighted_sum_kernel(
        ALPHA_ptr, CAND_ptr, OUT_ptr,
        K_CAND, HC, H,
        s_am, s_ac, s_ah, s_cm, s_cc, s_ch, s_om, s_oh,
        BLOCK_D: _tl.constexpr,
    ):
        """Per-(row, stream, col-tile) FP32 fixed-order candidate weighted sum `sum_c alpha[m,c,h]*cand[m,c,h,d]`."""
        pid_mh = _tl.program_id(0)
        pid_d = _tl.program_id(1)
        m = pid_mh // HC
        h = pid_mh % HC
        offs = pid_d * BLOCK_D + _tl.arange(0, BLOCK_D)
        mask = offs < H
        acc = _tl.zeros((BLOCK_D,), dtype=_tl.float32)
        for c in range(K_CAND):
            av = _tl.load(ALPHA_ptr + m * s_am + c * s_ac + h * s_ah).to(_tl.float32)
            cv = _tl.load(CAND_ptr + m * s_cm + c * s_cc + h * s_ch + offs, mask=mask, other=0.0).to(_tl.float32)
            acc += av * cv
        _tl.store(OUT_ptr + m * s_om + h * s_oh + offs, acc, mask=mask)

    @_triton.jit
    def _chunk_weighted_sum_direct_kernel(
        ALPHA_ptr, C0_ptr, C1_ptr, C2_ptr, OUT_ptr,
        HC, H,
        s_am, s_ac, s_ah, s_cm, s_ch, s_om, s_oh,
        HAS_C2: _tl.constexpr, OUT_DTYPE: _tl.constexpr, BLOCK_D: _tl.constexpr,
    ):
        """Direct 2- or 3-candidate FP32 weighted sum without materializing a stacked `[M, K, HC, H]` tensor."""
        pid_mh = _tl.program_id(0)
        pid_d = _tl.program_id(1)
        m = pid_mh // HC
        h = pid_mh % HC
        offs = pid_d * BLOCK_D + _tl.arange(0, BLOCK_D)
        mask = offs < H
        a0 = _tl.load(ALPHA_ptr + m * s_am + 0 * s_ac + h * s_ah).to(_tl.float32)
        a1 = _tl.load(ALPHA_ptr + m * s_am + 1 * s_ac + h * s_ah).to(_tl.float32)
        v0 = _tl.load(C0_ptr + m * s_cm + h * s_ch + offs, mask=mask, other=0.0).to(_tl.float32)
        v1 = _tl.load(C1_ptr + m * s_cm + h * s_ch + offs, mask=mask, other=0.0).to(_tl.float32)
        acc = a0 * v0 + a1 * v1
        if HAS_C2:
            a2 = _tl.load(ALPHA_ptr + m * s_am + 2 * s_ac + h * s_ah).to(_tl.float32)
            v2 = _tl.load(C2_ptr + m * s_cm + h * s_ch + offs, mask=mask, other=0.0).to(_tl.float32)
            acc += a2 * v2
        if OUT_DTYPE == 1:
            _tl.store(OUT_ptr + m * s_om + h * s_oh + offs, acc.to(_tl.bfloat16), mask=mask)
        elif OUT_DTYPE == 2:
            _tl.store(OUT_ptr + m * s_om + h * s_oh + offs, acc.to(_tl.float16), mask=mask)
        else:
            _tl.store(OUT_ptr + m * s_om + h * s_oh + offs, acc, mask=mask)

    @_triton.jit
    def _row_invariant_bailout_gate_kernel(
        BASE_ptr, TILDE_ptr, W_ptr, B_ptr, OUT_ptr,
        HC, H, s_bm, s_bh, s_tm, s_th, eps, bailout_max,
        BLOCK_D: _tl.constexpr,
    ):
        """1-program-per-row FP32 per-token bailout gate with per-stream RMSNorm over `H`."""
        pid_m = _tl.program_id(0)
        acc_z = 0.0
        for h in range(HC):
            sq_vec = _tl.zeros((BLOCK_D,), dtype=_tl.float32)
            dot_vec = _tl.zeros((BLOCK_D,), dtype=_tl.float32)
            b_base = BASE_ptr + pid_m * s_bm + h * s_bh
            t_base = TILDE_ptr + pid_m * s_tm + h * s_th
            w_base = W_ptr + h * H
            for d0 in range(0, H, BLOCK_D):
                offs = d0 + _tl.arange(0, BLOCK_D)
                mask = offs < H
                bv = _tl.load(b_base + offs, mask=mask, other=0.0).to(_tl.float32)
                tv = _tl.load(t_base + offs, mask=mask, other=0.0).to(_tl.float32)
                wv = _tl.load(w_base + offs, mask=mask, other=0.0).to(_tl.float32)
                dv = tv - bv
                sq_vec += dv * dv
                dot_vec += dv * wv
            inv_rms = _tl.rsqrt(_tl.sum(sq_vec, axis=0) / H + eps)
            acc_z += _tl.sum(dot_vec, axis=0) * inv_rms
        bias = _tl.load(B_ptr).to(_tl.float32)
        z = acc_z + bias
        ez = _tl.exp(-_tl.abs(z))
        sig = _tl.where(z >= 0.0, 1.0 / (1.0 + ez), ez / (1.0 + ez))
        _tl.store(OUT_ptr + pid_m, bailout_max * sig)

    @_triton.jit
    def _row_invariant_bridge_blend_kernel(
        BASE_ptr, TILDE_ptr, DELTA_ptr, G1_ptr, G2_ptr, BAIL_ptr, OUT_ptr,
        HC, H,
        s_bm, s_bh, s_tm, s_th, s_dm, s_dh, s_gh, s_om, s_oh,
        HAS_BAIL: _tl.constexpr, OUT_DTYPE: _tl.constexpr, BLOCK_D: _tl.constexpr,
    ):
        """Fused FP32 bridge residual blend `(base + b_t*(g1*(tilde - base) + g2*delta)).to(orig_dtype)`."""
        pid_mh = _tl.program_id(0)
        pid_d = _tl.program_id(1)
        m = pid_mh // HC
        h = pid_mh % HC
        offs = pid_d * BLOCK_D + _tl.arange(0, BLOCK_D)
        mask = offs < H
        bv = _tl.load(BASE_ptr + m * s_bm + h * s_bh + offs, mask=mask, other=0.0).to(_tl.float32)
        tv = _tl.load(TILDE_ptr + m * s_tm + h * s_th + offs, mask=mask, other=0.0).to(_tl.float32)
        dv = _tl.load(DELTA_ptr + m * s_dm + h * s_dh + offs, mask=mask, other=0.0).to(_tl.float32)
        g1 = _tl.load(G1_ptr + h * s_gh + offs, mask=mask, other=0.0).to(_tl.float32)
        g2 = _tl.load(G2_ptr + h * s_gh + offs, mask=mask, other=0.0).to(_tl.float32)
        if HAS_BAIL:
            bt = _tl.load(BAIL_ptr + m).to(_tl.float32)
            out = bv + bt * (g1 * (tv - bv) + g2 * dv)
        else:
            out = bv + g1 * (tv - bv) + g2 * dv
        if OUT_DTYPE == 1:
            _tl.store(OUT_ptr + m * s_om + h * s_oh + offs, out.to(_tl.bfloat16), mask=mask)
        elif OUT_DTYPE == 2:
            _tl.store(OUT_ptr + m * s_om + h * s_oh + offs, out.to(_tl.float16), mask=mask)
        else:
            _tl.store(OUT_ptr + m * s_om + h * s_oh + offs, out, mask=mask)

    @_triton.jit
    def _row_invariant_loop_cd_kernel(
        FINAL_ptr, REF_ptr, OMEGA_ptr, OUT_ptr,
        HC, H,
        s_fm, s_fh, s_rm, s_rh, s_om, s_oh, eps,
        OUT_DTYPE: _tl.constexpr, BLOCK_D: _tl.constexpr,
    ):
        """1-program-per-(row, stream) CUDA-Graph-safe per-stream RMS-matched LoopCD-Hidden extrapolation."""
        pid_mh = _tl.program_id(0)
        m = pid_mh // HC
        h = pid_mh % HC
        om = _tl.load(OMEGA_ptr).to(_tl.float32)
        es_vec = _tl.zeros((BLOCK_D,), dtype=_tl.float32)
        ms_vec = _tl.zeros((BLOCK_D,), dtype=_tl.float32)
        for d0 in range(0, H, BLOCK_D):
            offs = d0 + _tl.arange(0, BLOCK_D)
            mask = offs < H
            mf = _tl.load(FINAL_ptr + m * s_fm + h * s_fh + offs, mask=mask, other=0.0).to(_tl.float32)
            rf = _tl.load(REF_ptr + m * s_rm + h * s_rh + offs, mask=mask, other=0.0).to(_tl.float32)
            ex = mf + om * (mf - rf)
            es_vec += ex * ex
            ms_vec += mf * mf
        scale = _tl.sqrt(_tl.sum(ms_vec, axis=0) / H + eps) / _tl.sqrt(_tl.sum(es_vec, axis=0) / H + eps)
        active = om != 0.0
        for d0 in range(0, H, BLOCK_D):
            offs = d0 + _tl.arange(0, BLOCK_D)
            mask = offs < H
            mf = _tl.load(FINAL_ptr + m * s_fm + h * s_fh + offs, mask=mask, other=0.0).to(_tl.float32)
            rf = _tl.load(REF_ptr + m * s_rm + h * s_rh + offs, mask=mask, other=0.0).to(_tl.float32)
            ex = mf + om * (mf - rf)
            out = _tl.where(active, ex * scale, mf)
            if OUT_DTYPE == 1:
                _tl.store(OUT_ptr + m * s_om + h * s_oh + offs, out.to(_tl.bfloat16), mask=mask)
            elif OUT_DTYPE == 2:
                _tl.store(OUT_ptr + m * s_om + h * s_oh + offs, out.to(_tl.float16), mask=mask)
            else:
                _tl.store(OUT_ptr + m * s_om + h * s_oh + offs, out, mask=mask)


def _dtype_code(dt: torch.dtype) -> int:
    if dt == torch.bfloat16:
        return 1
    if dt == torch.float16:
        return 2
    return 0


def _row_invariant_fp32_mm(x_2d: torch.Tensor, w_t: torch.Tensor) -> torch.Tensor:
    """Strictly row-invariant pure-FP32 matrix multiply `x_2d [M, K] @ w_t [K, N]`."""
    M, K = int(x_2d.shape[0]), int(x_2d.shape[1])
    N = int(w_t.shape[1])
    if M == 0:
        return torch.empty((0, N), dtype=torch.float32, device=x_2d.device)
    if x_2d.is_cuda and _HAVE_TRITON:
        xc = x_2d.contiguous()
        wc = w_t.contiguous()
        y = torch.empty((M, N), dtype=torch.float32, device=xc.device)
        bn = 16 if N <= 256 else 64
        bk = 64 if N <= 256 else 32
        grid = (M, (N + bn - 1) // bn)
        _row_invariant_fp32_mm_kernel[grid](
            xc, wc, y, M, K, N,
            xc.stride(0), xc.stride(1), wc.stride(0), wc.stride(1), y.stride(0), y.stride(1),
            BLOCK_N=bn, BLOCK_K=bk, num_warps=4,
        )
        return y
    xf = x_2d.float()
    wf = w_t.float()
    if M == 1:
        return torch.mm(xf, wf)
    if x_2d.is_cuda:
        with _Fp32NoTF32():
            return torch.cat([torch.mm(xf[i:i + 1], wf) for i in range(M)], dim=0)
    return torch.cat([torch.mm(xf[i:i + 1], wf) for i in range(M)], dim=0)


def _row_invariant_stream_proj(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """Row-invariant FP32 per-stream projection `einsum('...hd,hdq->...hq', x, w) (+ bias)`."""
    prefix = x.shape[:-2]
    hc, D = int(x.shape[-2]), int(x.shape[-1])
    Q = int(w.shape[-1])
    n_rows = 1
    for s in prefix:
        n_rows *= int(s)
    n_rows *= hc
    if n_rows == 0:
        return torch.empty((*prefix, hc, Q), dtype=torch.float32, device=x.device)
    if x.is_cuda and _HAVE_TRITON:
        x2 = x.contiguous().view(n_rows, D)
        wc = w.contiguous()
        bc = bias.contiguous() if bias is not None else wc
        y2 = torch.empty((n_rows, Q), dtype=torch.float32, device=x.device)
        bn = 16 if Q <= 256 else 64
        bk = 64
        grid = (n_rows, (Q + bn - 1) // bn)
        _row_invariant_fp32_stream_proj_kernel[grid](
            x2, wc, bc, y2, n_rows, hc, D, Q,
            x2.stride(0), x2.stride(1), wc.stride(0), wc.stride(1), wc.stride(2),
            bc.stride(0), bc.stride(1) if bias is not None else 0,
            y2.stride(0), y2.stride(1),
            HAS_BIAS=(bias is not None), BLOCK_N=bn, BLOCK_K=bk, num_warps=4,
        )
        return y2.view(*prefix, hc, Q)
    out = torch.einsum("...hd,hdq->...hq", x.float(), w.float())
    if bias is not None:
        out = out + bias.float()
    return out


def _row_invariant_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Row-invariant FP32 per-stream RMSNorm `x / rms(x) (* weight)`."""
    orig_shape = x.shape
    hc, D = int(orig_shape[-2]), int(orig_shape[-1])
    n_rows = int(x.numel()) // D if D > 0 else 0
    if n_rows == 0:
        return torch.empty(orig_shape, dtype=out_dtype, device=x.device)
    if x.is_cuda and _HAVE_TRITON:
        x2 = x.contiguous().view(n_rows, D)
        y2 = torch.empty((n_rows, D), dtype=out_dtype, device=x.device)
        wc = weight.contiguous() if weight is not None else x2
        _row_invariant_rmsnorm_kernel[(n_rows,)](
            x2, wc, y2, hc, D, x2.stride(0), y2.stride(0),
            wc.stride(0) if weight is not None else 0, float(eps),
            HAS_W=(weight is not None), OUT_DTYPE=_dtype_code(out_dtype), BLOCK_D=1024, num_warps=4,
        )
        return y2.view(orig_shape)
    xf = x.float()
    y = xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight.float()
    return y.to(out_dtype)


def _row_invariant_rms_match(
    src: torch.Tensor,
    ref: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Row-invariant FP32 per-stream RMS match `src * (rms(ref) / rms(src))`."""
    orig_shape = src.shape
    D = int(orig_shape[-1])
    n_rows = int(src.numel()) // D if D > 0 else 0
    if n_rows == 0:
        return torch.empty(orig_shape, dtype=out_dtype, device=src.device)
    if src.is_cuda and _HAVE_TRITON:
        s2 = src.contiguous().view(n_rows, D)
        r2 = ref.contiguous().view(n_rows, D)
        o2 = torch.empty((n_rows, D), dtype=out_dtype, device=src.device)
        _row_invariant_rms_match_kernel[(n_rows,)](
            s2, r2, o2, D, s2.stride(0), r2.stride(0), o2.stride(0), float(eps),
            OUT_DTYPE=_dtype_code(out_dtype), BLOCK_D=1024, num_warps=4,
        )
        return o2.view(orig_shape)
    sf = src.float()
    rf = ref.float()
    src_rms = torch.sqrt(torch.mean(sf * sf, dim=-1, keepdim=True) + eps)
    ref_rms = torch.sqrt(torch.mean(rf * rf, dim=-1, keepdim=True) + eps)
    return (sf * (ref_rms / src_rms)).to(out_dtype)


def _chunk_depth_attn_direct(
    q: torch.Tensor,
    k: torch.Tensor,
    slot_biases: torch.Tensor,
    cands: List[torch.Tensor],
    scale: float,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Fused FP32 softmax + direct pointer weighted sum (avoids `[M, K, HC, H]` stack copy in chunk prefill)."""
    K_cand = len(cands)
    M, hc, H = int(cands[0].shape[0]), int(cands[0].shape[1]), int(cands[0].shape[2])
    Q_dim = int(q.shape[-1])
    if M == 0:
        return torch.empty((0, hc, H), dtype=out_dtype, device=q.device)
    qc = q.contiguous()
    kc = k.contiguous()
    bc = slot_biases[:K_cand].contiguous()
    alpha = torch.empty((M, K_cand, hc), dtype=torch.float32, device=qc.device)
    _row_invariant_qk_softmax_kernel[(M * hc,)](
        qc, kc, bc, alpha, K_cand, hc, Q_dim, float(scale),
        qc.stride(0), qc.stride(1),
        kc.stride(0), kc.stride(1), kc.stride(2),
        bc.stride(0), bc.stride(1),
        alpha.stride(0), alpha.stride(1), alpha.stride(2),
        BLOCK_Q=64, num_warps=4,
    )
    if K_cand in (2, 3):
        c0 = cands[0].contiguous()
        c1 = cands[1].contiguous()
        c2 = cands[2].contiguous() if K_cand == 3 else c1
        out = torch.empty((M, hc, H), dtype=out_dtype, device=qc.device)
        bd = 256
        _chunk_weighted_sum_direct_kernel[(M * hc, (H + bd - 1) // bd)](
            alpha, c0, c1, c2, out, hc, H,
            alpha.stride(0), alpha.stride(1), alpha.stride(2),
            c0.stride(0), c0.stride(1),
            out.stride(0), out.stride(1),
            HAS_C2=(K_cand == 3), OUT_DTYPE=_dtype_code(out_dtype), BLOCK_D=bd, num_warps=4,
        )
        return out
    return _row_invariant_depth_attn(qc, kc, bc, torch.stack(cands, dim=1), scale).to(out_dtype)


def _row_invariant_depth_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    slot_biases: torch.Tensor,
    cand_stack: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Row-invariant FP32 depth attention over `K` candidates -> `[M, hc, H]`."""
    M, K_cand, hc, H = (int(cand_stack.shape[0]), int(cand_stack.shape[1]),
                        int(cand_stack.shape[2]), int(cand_stack.shape[3]))
    Q_dim = int(q.shape[-1])
    if M == 0:
        return torch.empty((0, hc, H), dtype=torch.float32, device=q.device)
    qc = q.contiguous()
    kc = k.contiguous()
    bc = slot_biases[:K_cand].contiguous()
    cc = cand_stack.contiguous()
    alpha = torch.empty((M, K_cand, hc), dtype=torch.float32, device=qc.device)
    _row_invariant_qk_softmax_kernel[(M * hc,)](
        qc, kc, bc, alpha, K_cand, hc, Q_dim, float(scale),
        qc.stride(0), qc.stride(1),
        kc.stride(0), kc.stride(1), kc.stride(2),
        bc.stride(0), bc.stride(1),
        alpha.stride(0), alpha.stride(1), alpha.stride(2),
        BLOCK_Q=64, num_warps=4,
    )
    out = torch.empty((M, hc, H), dtype=torch.float32, device=qc.device)
    bd = 256
    _row_invariant_weighted_sum_kernel[(M * hc, (H + bd - 1) // bd)](
        alpha, cc, out, K_cand, hc, H,
        alpha.stride(0), alpha.stride(1), alpha.stride(2),
        cc.stride(0), cc.stride(1), cc.stride(2),
        out.stride(0), out.stride(1),
        BLOCK_D=bd, num_warps=4,
    )
    return out


def _row_invariant_bailout_gate(
    base: torch.Tensor,
    tilde: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    bailout_max: float,
    eps: float,
) -> torch.Tensor:
    """Row-invariant FP32 per-token bailout gate with per-stream RMSNorm over `H` -> `[M]`."""
    M, hc, H = int(base.shape[0]), int(base.shape[1]), int(base.shape[2])
    if M == 0:
        return torch.empty((0,), dtype=torch.float32, device=base.device)
    bc = base.contiguous()
    tc = tilde.contiguous()
    wc = w.contiguous()
    bias_c = b.contiguous()
    out = torch.empty((M,), dtype=torch.float32, device=bc.device)
    _row_invariant_bailout_gate_kernel[(M,)](
        bc, tc, wc, bias_c, out,
        hc, H, bc.stride(0), bc.stride(1), tc.stride(0), tc.stride(1),
        float(eps), float(bailout_max),
        BLOCK_D=1024, num_warps=4,
    )
    return out


def _row_invariant_bridge_blend(
    base: torch.Tensor,
    tilde: torch.Tensor,
    delta: torch.Tensor,
    g1: torch.Tensor,
    g2: torch.Tensor,
    out_dtype: torch.dtype,
    bailout: torch.Tensor | None = None,
) -> torch.Tensor:
    """Row-invariant FP32 bridge blend `(base + b_t*(g1*(tilde - base) + g2*delta)).to(out_dtype)`."""
    M, hc, H = int(base.shape[0]), int(base.shape[1]), int(base.shape[2])
    if M == 0:
        return torch.empty((0, hc, H), dtype=out_dtype, device=base.device)
    bc = base.contiguous()
    tc = tilde.contiguous()
    dc = delta.contiguous()
    g1c = g1.contiguous()
    g2c = g2.contiguous()
    bailc = bailout.contiguous() if bailout is not None else bc
    out = torch.empty((M, hc, H), dtype=out_dtype, device=bc.device)
    bd = 256
    _row_invariant_bridge_blend_kernel[(M * hc, (H + bd - 1) // bd)](
        bc, tc, dc, g1c, g2c, bailc, out, hc, H,
        bc.stride(0), bc.stride(1),
        tc.stride(0), tc.stride(1),
        dc.stride(0), dc.stride(1),
        g1c.stride(0),
        out.stride(0), out.stride(1),
        HAS_BAIL=(bailout is not None), OUT_DTYPE=_dtype_code(out_dtype), BLOCK_D=bd, num_warps=4,
    )
    return out


# ------------------------------------------------------------------ Reference FP32 primitives (CPU & chunk)
def _clamp_slot(idx: int, n_slots: int) -> int:
    if n_slots <= 0:
        return 0
    return max(0, min(int(idx), n_slots - 1))


def _unweighted_rmsnorm_fp32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)


def _rms_match_per_stream_fp32(src: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    sf = src.float()
    rf = ref.float()
    src_rms = torch.sqrt(torch.mean(sf * sf, dim=-1, keepdim=True) + eps)
    ref_rms = torch.sqrt(torch.mean(rf * rf, dim=-1, keepdim=True) + eps)
    return sf * (ref_rms / src_rms)


def _bailout_gate_fp32(
    base: torch.Tensor,
    tilde: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    bailout_max: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    """FP32 per-token bailout gate `g_max * sigmoid(w^T flatten(RMSNorm_per_stream(tilde - base)) + b)` -> `[M, 1, 1]`."""
    M = int(base.shape[0])
    d_norm = _unweighted_rmsnorm_fp32(tilde.float() - base.float(), eps=eps).reshape(M, -1)
    z = torch.mm(d_norm, w.float().unsqueeze(-1)) + b.float().reshape(1, 1)
    return (float(bailout_max) * torch.sigmoid(z)).unsqueeze(-1)


def _extract_bailout_tensors(
    tensors: Dict[str, torch.Tensor],
    pfx: str,
    stream_dim: int,
    default_max: float,
) -> tuple[torch.Tensor | None, torch.Tensor | None, float]:
    """Read optional `(bailout_w, bailout_b, bailout_max)` from a Loop4-HC sidecar dict."""
    wk, bk = f"{pfx}bailout_w", f"{pfx}bailout_b"
    has_w, has_b = wk in tensors, bk in tensors
    if has_w != has_b:
        raise ValueError(f"partial bailout gate under {pfx!r}: expected both {wk!r} and {bk!r}")
    if not has_w:
        return None, None, float(default_max)
    bw = tensors[wk].float().reshape(-1)
    bb = tensors[bk].float().reshape(-1)
    if int(bw.numel()) != int(stream_dim):
        raise ValueError(f"{wk!r} has {bw.numel()} elements, expected {stream_dim}")
    if int(bb.numel()) != 1:
        raise ValueError(f"{bk!r} has {bb.numel()} elements, expected 1")
    bmax = float(default_max)
    for mk in (f"{pfx}bailout_max", f"{pfx}bailout_gate_max", "bailout_max", "bailout_gate_max"):
        if mk in tensors:
            bmax = float(tensors[mk].float().reshape(-1)[0].item())
            break
    if not math.isfinite(bmax) or bmax < 0.0:
        raise ValueError(f"bailout_max must be finite and >= 0, got {bmax!r}")
    return bw, bb, bmax


def apply_loop_cd_hidden(
    final_stream: torch.Tensor,
    ref_stream: torch.Tensor,
    omega_buf: torch.Tensor,
    *,
    hc_count: int = 4,
    eps: float = 1e-6,
) -> torch.Tensor:
    """CUDA-Graph-safe, row-invariant per-stream RMS-matched LoopCD-Hidden extrapolation before Coda."""
    orig_dtype = final_stream.dtype
    prefix = final_stream.shape[:-1]
    stream_dim = int(final_stream.shape[-1])
    hidden = stream_dim // hc_count
    M = 1
    for s in prefix:
        M *= int(s)
    if M == 0:
        return torch.empty_like(final_stream)

    f2 = final_stream.reshape(M, hc_count, hidden)
    r2 = ref_stream.reshape(M, hc_count, hidden)
    om = omega_buf.to(device=f2.device, dtype=torch.float32)

    if f2.is_cuda and _HAVE_TRITON and orig_dtype in (torch.float32, torch.bfloat16, torch.float16):
        fc = f2.contiguous()
        rc = r2.contiguous()
        out = torch.empty((M, hc_count, hidden), dtype=orig_dtype, device=fc.device)
        _row_invariant_loop_cd_kernel[(M * hc_count,)](
            fc, rc, om, out, hc_count, hidden,
            fc.stride(0), fc.stride(1),
            rc.stride(0), rc.stride(1),
            out.stride(0), out.stride(1),
            float(eps), OUT_DTYPE=_dtype_code(orig_dtype), BLOCK_D=1024, num_warps=4,
        )
        return out.reshape(*prefix, stream_dim)

    def _single(mf_in: torch.Tensor, rf_in: torch.Tensor) -> torch.Tensor:
        mf = mf_in.float()
        rf = rf_in.float()
        extrap = mf + om * (mf - rf)
        matched = _rms_match_per_stream_fp32(extrap, mf, eps=eps)
        return torch.where(om != 0.0, matched, mf).to(orig_dtype)

    if M == 1 or (f2.is_cuda and M > ROW_INVARIANT_MAX_M):
        return _single(f2, r2).reshape(*prefix, stream_dim)
    out = torch.cat([_single(f2[i:i + 1], r2[i:i + 1]) for i in range(M)], dim=0)
    return out.reshape(*prefix, stream_dim)


# ------------------------------------------------------------------ Pre-Folded Depth-AttnRes Bridges
class Loop4HCPreFoldedWorkspaceEntry(nn.Module):
    """Pre-folded 4-stream Depth-AttnRes WorkspaceEntry for a fixed `(p_idx, rem_idx)`."""

    def __init__(
        self,
        hc_count: int = 4,
        hidden_size: int = 2048,
        rank: int = 128,
        query_dim: int = 64,
        num_candidates: int = 2,
        eps: float = 1e-6,
        use_rms_match_delta: bool = True,
        bailout_max: float = 0.15,
    ) -> None:
        super().__init__()
        self.hc_count = int(hc_count)
        self.hidden_size = int(hidden_size)
        self.stream_dim = self.hc_count * self.hidden_size
        self.rank = min(int(rank), self.stream_dim)
        self.query_dim = int(query_dim)
        self.num_candidates = int(num_candidates)
        self.eps = float(eps)
        self.use_rms_match_delta = bool(use_rms_match_delta)
        self.bailout_max = float(bailout_max)

        self.register_buffer("q_proj", torch.zeros(self.hc_count, self.hidden_size, self.query_dim, dtype=torch.float32))
        self.register_buffer("k_proj", torch.zeros(self.hc_count, self.hidden_size, self.query_dim, dtype=torch.float32))
        self.register_buffer("q_horizon_emb", torch.zeros(self.hc_count, self.query_dim, dtype=torch.float32))
        self.register_buffer("slot_biases", torch.zeros(self.num_candidates, self.hc_count, dtype=torch.float32))
        self.register_buffer("norm_s_w1", torch.ones(self.hc_count, self.hidden_size, dtype=torch.float32))
        self.register_buffer("norm_a_w1", torch.ones(self.hc_count, self.hidden_size, dtype=torch.float32))
        self.register_buffer("entry_a_t", torch.zeros(2 * self.stream_dim, self.rank, dtype=torch.float32))
        self.register_buffer("entry_b_t", torch.zeros(self.rank, self.stream_dim, dtype=torch.float32))
        self.register_buffer("g_open_eff", torch.zeros(self.hc_count, self.hidden_size, dtype=torch.float32))
        self.register_buffer("g_mix_eff", torch.zeros(self.hc_count, self.hidden_size, dtype=torch.float32))
        self.register_buffer("bailout_w", None)
        self.register_buffer("bailout_b", None)

    @property
    def has_bailout(self) -> bool:
        return self.bailout_w is not None and self.bailout_b is not None

    @torch.no_grad()
    def zero_identity_(self) -> None:
        self.g_open_eff.zero_()
        self.g_mix_eff.zero_()

    @torch.no_grad()
    def load_from_ckpt(
        self,
        tensors: Dict[str, torch.Tensor],
        *,
        p_idx: int,
        rem_idx: int,
        dev: torch.device,
        shared: dict | None = None,
    ) -> None:
        pfx = "workspace_entry."
        max_ep = int(tensors[f"{pfx}q_pass_emb"].shape[0])
        pi = _clamp_slot(p_idx, max_ep)
        ri = _clamp_slot(rem_idx, max_ep)

        q_hor = tensors[f"{pfx}q_pass_emb"][pi].float() + tensors[f"{pfx}q_rem_emb"][ri].float()
        bias_list = [tensors[f"{pfx}anchor_logit_bias"].float()]
        sb_src = tensors[f"{pfx}slot_bias"].float()
        for j in range(self.num_candidates - 1):
            bias_list.append(sb_src[_clamp_slot(j, max_ep)])
        slot_biases = torch.stack(bias_list, dim=0)

        g_open = torch.tanh(
            tensors[f"{pfx}g_open_base"].float()
            + tensors[f"{pfx}g_open_pass"][pi].float()
            + tensors[f"{pfx}g_open_rem"][ri].float()
        )
        g_mix = torch.tanh(
            tensors[f"{pfx}g_mix_base"].float()
            + tensors[f"{pfx}g_mix_pass"][pi].float()
            + tensors[f"{pfx}g_mix_rem"][ri].float()
        )

        def _shared_buf(key: str, builder) -> torch.Tensor:
            if shared is None:
                return builder()
            got = shared.get(key)
            if got is None:
                got = shared[key] = builder()
            return got

        self.rank = int(tensors[f"{pfx}entry_a"].shape[0])
        bw, bb, bmax = _extract_bailout_tensors(tensors, pfx, self.stream_dim, self.bailout_max)
        self.bailout_max = bmax
        if shared is not None:
            self.q_proj = _shared_buf("we.q_proj", lambda: tensors[f"{pfx}q_proj"].float().contiguous().to(dev))
            self.k_proj = _shared_buf("we.k_proj", lambda: tensors[f"{pfx}k_proj"].float().contiguous().to(dev))
            self.norm_s_w1 = _shared_buf("we.norm_s_w1", lambda: (1.0 + tensors[f"{pfx}norm_s.weight"].float()).contiguous().to(dev))
            self.norm_a_w1 = _shared_buf("we.norm_a_w1", lambda: (1.0 + tensors[f"{pfx}norm_a.weight"].float()).contiguous().to(dev))
            self.entry_a_t = _shared_buf("we.entry_a_t", lambda: tensors[f"{pfx}entry_a"].float().t().contiguous().to(dev))
            self.entry_b_t = _shared_buf("we.entry_b_t", lambda: tensors[f"{pfx}entry_b"].float().t().contiguous().to(dev))
            self.q_horizon_emb = q_hor.contiguous().to(dev)
            self.slot_biases = slot_biases.contiguous().to(dev)
            self.g_open_eff = g_open.contiguous().to(dev)
            self.g_mix_eff = g_mix.contiguous().to(dev)
            if bw is not None and bb is not None:
                self.bailout_w = _shared_buf("we.bailout_w", lambda: bw.contiguous().to(dev))
                self.bailout_b = _shared_buf("we.bailout_b", lambda: bb.contiguous().to(dev))
            else:
                self.bailout_w = None
                self.bailout_b = None
        else:
            if self.q_proj.is_meta:
                self.to_empty(device=dev)
            elif self.q_proj.device != dev:
                self.to(dev)
            self.q_proj.copy_(tensors[f"{pfx}q_proj"].float().to(dev))
            self.k_proj.copy_(tensors[f"{pfx}k_proj"].float().to(dev))
            self.norm_s_w1.copy_((1.0 + tensors[f"{pfx}norm_s.weight"].float()).to(dev))
            self.norm_a_w1.copy_((1.0 + tensors[f"{pfx}norm_a.weight"].float()).to(dev))
            self.entry_a_t = tensors[f"{pfx}entry_a"].float().t().contiguous().to(dev)
            self.entry_b_t = tensors[f"{pfx}entry_b"].float().t().contiguous().to(dev)
            self.q_horizon_emb.copy_(q_hor.to(dev))
            self.slot_biases.copy_(slot_biases.to(dev))
            self.g_open_eff.copy_(g_open.to(dev))
            self.g_mix_eff.copy_(g_mix.to(dev))
            if bw is not None and bb is not None:
                self.bailout_w = bw.contiguous().to(dev)
                self.bailout_b = bb.contiguous().to(dev)
            else:
                self.bailout_w = None
                self.bailout_b = None
        self._bf16_shared = shared
        self._bf16_cache: tuple | None = None

    def _get_bf16_projs(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = ("we.bf16_projs", self.q_proj.device, self.q_proj.data_ptr(), self.entry_a_t.data_ptr(), self.entry_b_t.data_ptr())
        shared = getattr(self, "_bf16_shared", None)
        if shared is not None and key in shared:
            return shared[key]
        cached = getattr(self, "_bf16_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        projs = (
            self.q_proj.to(torch.bfloat16).contiguous(),
            self.k_proj.to(torch.bfloat16).contiguous(),
            self.entry_a_t[: self.stream_dim].to(torch.bfloat16).contiguous(),
            self.entry_a_t[self.stream_dim :].to(torch.bfloat16).contiguous(),
            self.entry_b_t.to(torch.bfloat16).contiguous(),
        )
        if shared is not None:
            shared[key] = projs
        self._bf16_cache = (key, projs)
        return projs

    def _forward_cuda_chunk_2d(self, anchor_2d: torch.Tensor, prev_2d: List[torch.Tensor]) -> torch.Tensor:
        """Low-HBM BF16-IO + BF16-TC projections + FP32 Triton norms/attention/gating for chunk prefill (`M > 32`)."""
        orig_dtype = anchor_2d.dtype
        M = int(anchor_2d.shape[0])
        hc, H = self.hc_count, self.hidden_size
        io_dt = torch.bfloat16 if orig_dtype == torch.bfloat16 else torch.float32
        af = anchor_2d.reshape(M, hc, H).contiguous()

        cands = [af]
        for s_k in prev_2d:
            sf = s_k.reshape(M, hc, H).contiguous()
            cands.append(_row_invariant_rms_match(sf, af, self.eps, out_dtype=io_dt))

        qp_bf16, kp_bf16, ea_s_bf16, ea_a_bf16, eb_bf16 = self._get_bf16_projs()

        a_unit = _row_invariant_rmsnorm(af, None, self.eps, out_dtype=torch.bfloat16)
        q = torch.bmm(a_unit.transpose(0, 1), qp_bf16).transpose(0, 1).float().contiguous() + self.q_horizon_emb
        k_list = [
            torch.bmm(a_unit.transpose(0, 1), kp_bf16).transpose(0, 1).float()
        ]
        for ci in cands[1:]:
            cu = _row_invariant_rmsnorm(ci, None, self.eps, out_dtype=torch.bfloat16)
            k_list.append(torch.bmm(cu.transpose(0, 1), kp_bf16).transpose(0, 1).float())
        k = torch.stack(k_list, dim=1).contiguous()

        s_tilde = _chunk_depth_attn_direct(q, k, self.slot_biases, cands, 1.0 / math.sqrt(self.query_dim), out_dtype=io_dt)

        ns = _row_invariant_rmsnorm(s_tilde, self.norm_s_w1, self.eps, out_dtype=torch.bfloat16).reshape(M, self.stream_dim)
        na = _row_invariant_rmsnorm(af, self.norm_a_w1, self.eps, out_dtype=torch.bfloat16).reshape(M, self.stream_dim)
        mid = (torch.mm(ns, ea_s_bf16).float() + torch.mm(na, ea_a_bf16).float()).to(torch.bfloat16)
        delta4 = torch.mm(mid, eb_bf16).reshape(M, hc, H).contiguous()
        delta_eff = _row_invariant_rms_match(delta4, af, self.eps, out_dtype=io_dt) if self.use_rms_match_delta else delta4
        bailout = (
            _row_invariant_bailout_gate(af, s_tilde, self.bailout_w, self.bailout_b, self.bailout_max, self.eps)
            if self.has_bailout
            else None
        )

        out4 = _row_invariant_bridge_blend(af, s_tilde, delta_eff, self.g_open_eff, self.g_mix_eff, orig_dtype, bailout=bailout)
        return out4.reshape(M, self.stream_dim)

    def _forward_torch_2d(self, anchor_2d: torch.Tensor, prev_2d: List[torch.Tensor]) -> torch.Tensor:
        orig_dtype = anchor_2d.dtype
        M = int(anchor_2d.shape[0])
        af = anchor_2d.reshape(M, self.hc_count, self.hidden_size).float()

        cands = [af]
        for s_k in prev_2d:
            sf = s_k.reshape(M, self.hc_count, self.hidden_size).float()
            cands.append(_rms_match_per_stream_fp32(sf, af, eps=self.eps))
        cand_stack = torch.stack(cands, dim=-3)

        a_unit = _unweighted_rmsnorm_fp32(af, eps=self.eps)
        q = torch.einsum("...hd,hdq->...hq", a_unit, self.q_proj) + self.q_horizon_emb
        c_unit = _unweighted_rmsnorm_fp32(cand_stack, eps=self.eps)
        k = torch.einsum("...khd,hdq->...khq", c_unit, self.k_proj)

        logits = torch.einsum("...hq,...khq->...kh", q, k) * (1.0 / math.sqrt(self.query_dim))
        logits = logits + self.slot_biases[: cand_stack.shape[-3]]
        alpha = F.softmax(logits, dim=-2)
        s_tilde = torch.einsum("...kh,...khd->...hd", alpha, cand_stack)

        ns = (_unweighted_rmsnorm_fp32(s_tilde, eps=self.eps) * self.norm_s_w1).flatten(-2)
        na = (_unweighted_rmsnorm_fp32(af, eps=self.eps) * self.norm_a_w1).flatten(-2)
        cat_flat = torch.cat([ns, na], dim=-1)
        delta4 = (torch.mm(torch.mm(cat_flat, self.entry_a_t), self.entry_b_t)).reshape_as(af)
        delta_eff = _rms_match_per_stream_fp32(delta4, af, eps=self.eps) if self.use_rms_match_delta else delta4

        if self.has_bailout:
            bt = _bailout_gate_fp32(af, s_tilde, self.bailout_w, self.bailout_b, self.bailout_max, eps=self.eps)
            out4 = af + bt * (self.g_open_eff * (s_tilde - af) + self.g_mix_eff * delta_eff)
        else:
            out4 = af + self.g_open_eff * (s_tilde - af) + self.g_mix_eff * delta_eff
        return out4.flatten(-2).to(orig_dtype)

    def _forward_cuda_rowinv_2d(self, anchor_2d: torch.Tensor, prev_2d: List[torch.Tensor]) -> torch.Tensor:
        orig_dtype = anchor_2d.dtype
        M = int(anchor_2d.shape[0])
        af = anchor_2d.reshape(M, self.hc_count, self.hidden_size).float().contiguous()

        cands = [af]
        for s_k in prev_2d:
            sf = s_k.reshape(M, self.hc_count, self.hidden_size).float().contiguous()
            cands.append(_row_invariant_rms_match(sf, af, self.eps))
        cand_stack = torch.stack(cands, dim=1).contiguous()

        a_unit = _row_invariant_rmsnorm(af, None, self.eps)
        q = _row_invariant_stream_proj(a_unit, self.q_proj, self.q_horizon_emb)
        c_unit = _row_invariant_rmsnorm(cand_stack, None, self.eps)
        k = _row_invariant_stream_proj(c_unit, self.k_proj, None)

        s_tilde = _row_invariant_depth_attn(q, k, self.slot_biases, cand_stack, 1.0 / math.sqrt(self.query_dim))

        ns = _row_invariant_rmsnorm(s_tilde, self.norm_s_w1, self.eps).reshape(M, self.stream_dim)
        na = _row_invariant_rmsnorm(af, self.norm_a_w1, self.eps).reshape(M, self.stream_dim)
        cat_flat = torch.cat([ns, na], dim=-1)
        mid = _row_invariant_fp32_mm(cat_flat, self.entry_a_t)
        delta4 = _row_invariant_fp32_mm(mid, self.entry_b_t).reshape(M, self.hc_count, self.hidden_size)
        delta_eff = _row_invariant_rms_match(delta4, af, self.eps) if self.use_rms_match_delta else delta4
        bailout = (
            _row_invariant_bailout_gate(af, s_tilde, self.bailout_w, self.bailout_b, self.bailout_max, self.eps)
            if self.has_bailout
            else None
        )

        out4 = _row_invariant_bridge_blend(af, s_tilde, delta_eff, self.g_open_eff, self.g_mix_eff, orig_dtype, bailout=bailout)
        return out4.reshape(M, self.stream_dim)

    def forward(self, anchor: torch.Tensor, prev_states: List[torch.Tensor]) -> torch.Tensor:
        prefix = anchor.shape[:-1]
        M = 1
        for s in prefix:
            M *= int(s)
        if M == 0:
            return torch.empty_like(anchor)
        a2 = anchor.reshape(M, self.stream_dim)
        p2 = [s.reshape(M, self.stream_dim) for s in prev_states]
        if a2.is_cuda:
            if M <= ROW_INVARIANT_MAX_M:
                if _HAVE_TRITON and a2.dtype in (torch.float32, torch.bfloat16, torch.float16):
                    out = self._forward_cuda_rowinv_2d(a2, p2)
                else:
                    with _Fp32NoTF32():
                        out = (
                            self._forward_torch_2d(a2, p2)
                            if M == 1
                            else torch.cat([self._forward_torch_2d(a2[i:i + 1], [s[i:i + 1] for s in p2]) for i in range(M)], dim=0)
                        )
            else:
                if _HAVE_TRITON and a2.dtype == torch.bfloat16:
                    out = self._forward_cuda_chunk_2d(a2, p2)
                else:
                    with _Fp32NoTF32():
                        out = self._forward_torch_2d(a2, p2)
            return out.reshape(*prefix, self.stream_dim)

        if M == 1:
            return self._forward_torch_2d(a2, p2).reshape(*prefix, self.stream_dim)
        rows = [self._forward_torch_2d(a2[i:i + 1], [s[i:i + 1] for s in p2]) for i in range(M)]
        return torch.cat(rows, dim=0).reshape(*prefix, self.stream_dim)


class Loop4HCPreFoldedCrossPassMixer(nn.Module):
    """Pre-folded 4-stream Depth-AttnRes CrossPassMixer for a fixed `(layer_id, p_idx, rem_idx)`."""

    def __init__(
        self,
        hc_count: int = 4,
        hidden_size: int = 2048,
        rank: int = 128,
        query_dim: int = 64,
        num_candidates: int = 2,
        eps: float = 1e-6,
        use_rms_match_delta: bool = True,
        bailout_max: float = 0.15,
    ) -> None:
        super().__init__()
        self.hc_count = int(hc_count)
        self.hidden_size = int(hidden_size)
        self.stream_dim = self.hc_count * self.hidden_size
        self.rank = min(int(rank), self.stream_dim)
        self.query_dim = int(query_dim)
        self.num_candidates = int(num_candidates)
        self.eps = float(eps)
        self.use_rms_match_delta = bool(use_rms_match_delta)
        self.bailout_max = float(bailout_max)

        self.register_buffer("q_proj", torch.zeros(self.hc_count, self.hidden_size, self.query_dim, dtype=torch.float32))
        self.register_buffer("k_proj", torch.zeros(self.hc_count, self.hidden_size, self.query_dim, dtype=torch.float32))
        self.register_buffer("q_horizon_emb", torch.zeros(self.hc_count, self.query_dim, dtype=torch.float32))
        self.register_buffer("slot_biases", torch.zeros(self.num_candidates, self.hc_count, dtype=torch.float32))
        self.register_buffer("norm_w1", torch.ones(self.hc_count, self.hidden_size, dtype=torch.float32))
        self.register_buffer("mix_a_t", torch.zeros(self.stream_dim, self.rank, dtype=torch.float32))
        self.register_buffer("mix_b_t", torch.zeros(self.rank, self.stream_dim, dtype=torch.float32))
        self.register_buffer("g_state_eff", torch.zeros(self.hc_count, self.hidden_size, dtype=torch.float32))
        self.register_buffer("gamma_eff", torch.zeros(self.hc_count, self.hidden_size, dtype=torch.float32))
        self.register_buffer("bailout_w", None)
        self.register_buffer("bailout_b", None)

    @property
    def has_bailout(self) -> bool:
        return self.bailout_w is not None and self.bailout_b is not None

    @torch.no_grad()
    def zero_identity_(self) -> None:
        self.g_state_eff.zero_()
        self.gamma_eff.zero_()

    @torch.no_grad()
    def load_from_ckpt(
        self,
        tensors: Dict[str, torch.Tensor],
        *,
        layer_id: int,
        p_idx: int,
        rem_idx: int,
        dev: torch.device,
        shared: dict | None = None,
    ) -> None:
        pfx = f"cross_pass_mixers.{layer_id}."
        max_ep = int(tensors[f"{pfx}q_pass_emb"].shape[0])
        pi = _clamp_slot(p_idx, max_ep)
        ri = _clamp_slot(rem_idx, max_ep)

        q_hor = tensors[f"{pfx}q_pass_emb"][pi].float() + tensors[f"{pfx}q_rem_emb"][ri].float()
        bias_list = [tensors[f"{pfx}self_logit_bias"].float()]
        sb_src = tensors[f"{pfx}slot_bias"].float()
        for j in range(self.num_candidates - 1):
            bias_list.append(sb_src[_clamp_slot(j, max_ep)])
        slot_biases = torch.stack(bias_list, dim=0)

        g_state = torch.tanh(
            tensors[f"{pfx}g_state_base"].float()
            + tensors[f"{pfx}g_state_pass"][pi].float()
            + tensors[f"{pfx}g_state_rem"][ri].float()
        )
        gamma = torch.tanh(
            tensors[f"{pfx}gamma_base"].float()
            + tensors[f"{pfx}gamma_pass"][pi].float()
            + tensors[f"{pfx}gamma_rem"][ri].float()
        )

        def _shared_buf(key: str, builder) -> torch.Tensor:
            if shared is None:
                return builder()
            got = shared.get(key)
            if got is None:
                got = shared[key] = builder()
            return got

        self.rank = int(tensors[f"{pfx}mix_a"].shape[0])
        bw, bb, bmax = _extract_bailout_tensors(tensors, pfx, self.stream_dim, self.bailout_max)
        self.bailout_max = bmax
        if shared is not None:
            self.q_proj = _shared_buf(f"mx.{layer_id}.q_proj", lambda: tensors[f"{pfx}q_proj"].float().contiguous().to(dev))
            self.k_proj = _shared_buf(f"mx.{layer_id}.k_proj", lambda: tensors[f"{pfx}k_proj"].float().contiguous().to(dev))
            self.norm_w1 = _shared_buf(f"mx.{layer_id}.norm_w1", lambda: (1.0 + tensors[f"{pfx}norm.weight"].float()).contiguous().to(dev))
            self.mix_a_t = _shared_buf(f"mx.{layer_id}.mix_a_t", lambda: tensors[f"{pfx}mix_a"].float().t().contiguous().to(dev))
            self.mix_b_t = _shared_buf(f"mx.{layer_id}.mix_b_t", lambda: tensors[f"{pfx}mix_b"].float().t().contiguous().to(dev))
            self.q_horizon_emb = q_hor.contiguous().to(dev)
            self.slot_biases = slot_biases.contiguous().to(dev)
            self.g_state_eff = g_state.contiguous().to(dev)
            self.gamma_eff = gamma.contiguous().to(dev)
            if bw is not None and bb is not None:
                self.bailout_w = _shared_buf(f"mx.{layer_id}.bailout_w", lambda: bw.contiguous().to(dev))
                self.bailout_b = _shared_buf(f"mx.{layer_id}.bailout_b", lambda: bb.contiguous().to(dev))
            else:
                self.bailout_w = None
                self.bailout_b = None
        else:
            if self.q_proj.is_meta:
                self.to_empty(device=dev)
            elif self.q_proj.device != dev:
                self.to(dev)
            self.q_proj.copy_(tensors[f"{pfx}q_proj"].float().to(dev))
            self.k_proj.copy_(tensors[f"{pfx}k_proj"].float().to(dev))
            self.norm_w1.copy_((1.0 + tensors[f"{pfx}norm.weight"].float()).to(dev))
            self.mix_a_t = tensors[f"{pfx}mix_a"].float().t().contiguous().to(dev)
            self.mix_b_t = tensors[f"{pfx}mix_b"].float().t().contiguous().to(dev)
            self.q_horizon_emb.copy_(q_hor.to(dev))
            self.slot_biases.copy_(slot_biases.to(dev))
            self.g_state_eff.copy_(g_state.to(dev))
            self.gamma_eff.copy_(gamma.to(dev))
            if bw is not None and bb is not None:
                self.bailout_w = bw.contiguous().to(dev)
                self.bailout_b = bb.contiguous().to(dev)
            else:
                self.bailout_w = None
                self.bailout_b = None
        self._bf16_shared = shared
        self._bf16_cache: tuple | None = None

    def _get_bf16_projs(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = ("mx.bf16_projs", self.q_proj.device, self.q_proj.data_ptr(), self.mix_a_t.data_ptr(), self.mix_b_t.data_ptr())
        shared = getattr(self, "_bf16_shared", None)
        if shared is not None and key in shared:
            return shared[key]
        cached = getattr(self, "_bf16_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        projs = (
            self.q_proj.to(torch.bfloat16).contiguous(),
            self.k_proj.to(torch.bfloat16).contiguous(),
            self.mix_a_t.to(torch.bfloat16).contiguous(),
            self.mix_b_t.to(torch.bfloat16).contiguous(),
        )
        if shared is not None:
            shared[key] = projs
        self._bf16_cache = (key, projs)
        return projs

    def _forward_cuda_chunk_2d(self, x_2d: torch.Tensor, prev_2d: List[torch.Tensor]) -> torch.Tensor:
        """Low-HBM BF16-IO + BF16-TC projections + FP32 Triton norms/attention/gating for chunk prefill (`M > 32`)."""
        orig_dtype = x_2d.dtype
        M = int(x_2d.shape[0])
        hc, H = self.hc_count, self.hidden_size
        io_dt = torch.bfloat16 if orig_dtype == torch.bfloat16 else torch.float32
        xf = x_2d.reshape(M, hc, H).contiguous()

        cands = [xf]
        for m_k in prev_2d:
            mf = m_k.reshape(M, hc, H).contiguous()
            cands.append(_row_invariant_rms_match(mf, xf, self.eps, out_dtype=io_dt))

        qp_bf16, kp_bf16, ma_bf16, mb_bf16 = self._get_bf16_projs()

        x_unit = _row_invariant_rmsnorm(xf, None, self.eps, out_dtype=torch.bfloat16)
        q = torch.bmm(x_unit.transpose(0, 1), qp_bf16).transpose(0, 1).float().contiguous() + self.q_horizon_emb
        k_list = [
            torch.bmm(x_unit.transpose(0, 1), kp_bf16).transpose(0, 1).float()
        ]
        for ci in cands[1:]:
            cu = _row_invariant_rmsnorm(ci, None, self.eps, out_dtype=torch.bfloat16)
            k_list.append(torch.bmm(cu.transpose(0, 1), kp_bf16).transpose(0, 1).float())
        k = torch.stack(k_list, dim=1).contiguous()

        m_tilde = _chunk_depth_attn_direct(q, k, self.slot_biases, cands, 1.0 / math.sqrt(self.query_dim), out_dtype=io_dt)

        u_flat = _row_invariant_rmsnorm(m_tilde, self.norm_w1, self.eps, out_dtype=torch.bfloat16).reshape(M, self.stream_dim)
        mid = torch.mm(u_flat, ma_bf16)
        delta4 = torch.mm(mid, mb_bf16).reshape(M, hc, H).contiguous()
        delta_eff = _row_invariant_rms_match(delta4, xf, self.eps, out_dtype=io_dt) if self.use_rms_match_delta else delta4
        bailout = (
            _row_invariant_bailout_gate(xf, m_tilde, self.bailout_w, self.bailout_b, self.bailout_max, self.eps)
            if self.has_bailout
            else None
        )

        out4 = _row_invariant_bridge_blend(xf, m_tilde, delta_eff, self.g_state_eff, self.gamma_eff, orig_dtype, bailout=bailout)
        return out4.reshape(M, self.stream_dim)

    def _forward_torch_2d(self, x_2d: torch.Tensor, prev_2d: List[torch.Tensor]) -> torch.Tensor:
        orig_dtype = x_2d.dtype
        M = int(x_2d.shape[0])
        xf = x_2d.reshape(M, self.hc_count, self.hidden_size).float()

        cands = [xf]
        for m_k in prev_2d:
            mf = m_k.reshape(M, self.hc_count, self.hidden_size).float()
            cands.append(_rms_match_per_stream_fp32(mf, xf, eps=self.eps))
        cand_stack = torch.stack(cands, dim=-3)

        x_unit = _unweighted_rmsnorm_fp32(xf, eps=self.eps)
        q = torch.einsum("...hd,hdq->...hq", x_unit, self.q_proj) + self.q_horizon_emb
        c_unit = _unweighted_rmsnorm_fp32(cand_stack, eps=self.eps)
        k = torch.einsum("...khd,hdq->...khq", c_unit, self.k_proj)

        logits = torch.einsum("...hq,...khq->...kh", q, k) * (1.0 / math.sqrt(self.query_dim))
        logits = logits + self.slot_biases[: cand_stack.shape[-3]]
        alpha = F.softmax(logits, dim=-2)
        m_tilde = torch.einsum("...kh,...khd->...hd", alpha, cand_stack)

        u_flat = (_unweighted_rmsnorm_fp32(m_tilde, eps=self.eps) * self.norm_w1).flatten(-2)
        delta4 = (torch.mm(torch.mm(u_flat, self.mix_a_t), self.mix_b_t)).reshape_as(xf)
        delta_eff = _rms_match_per_stream_fp32(delta4, xf, eps=self.eps) if self.use_rms_match_delta else delta4

        if self.has_bailout:
            bt = _bailout_gate_fp32(xf, m_tilde, self.bailout_w, self.bailout_b, self.bailout_max, eps=self.eps)
            out4 = xf + bt * (self.g_state_eff * (m_tilde - xf) + self.gamma_eff * delta_eff)
        else:
            out4 = xf + self.g_state_eff * (m_tilde - xf) + self.gamma_eff * delta_eff
        return out4.flatten(-2).to(orig_dtype)

    def _forward_cuda_rowinv_2d(self, x_2d: torch.Tensor, prev_2d: List[torch.Tensor]) -> torch.Tensor:
        orig_dtype = x_2d.dtype
        M = int(x_2d.shape[0])
        xf = x_2d.reshape(M, self.hc_count, self.hidden_size).float().contiguous()

        cands = [xf]
        for m_k in prev_2d:
            mf = m_k.reshape(M, self.hc_count, self.hidden_size).float().contiguous()
            cands.append(_row_invariant_rms_match(mf, xf, self.eps))
        cand_stack = torch.stack(cands, dim=1).contiguous()

        x_unit = _row_invariant_rmsnorm(xf, None, self.eps)
        q = _row_invariant_stream_proj(x_unit, self.q_proj, self.q_horizon_emb)
        c_unit = _row_invariant_rmsnorm(cand_stack, None, self.eps)
        k = _row_invariant_stream_proj(c_unit, self.k_proj, None)

        m_tilde = _row_invariant_depth_attn(q, k, self.slot_biases, cand_stack, 1.0 / math.sqrt(self.query_dim))

        u_flat = _row_invariant_rmsnorm(m_tilde, self.norm_w1, self.eps).reshape(M, self.stream_dim)
        mid = _row_invariant_fp32_mm(u_flat, self.mix_a_t)
        delta4 = _row_invariant_fp32_mm(mid, self.mix_b_t).reshape(M, self.hc_count, self.hidden_size)
        delta_eff = _row_invariant_rms_match(delta4, xf, self.eps) if self.use_rms_match_delta else delta4
        bailout = (
            _row_invariant_bailout_gate(xf, m_tilde, self.bailout_w, self.bailout_b, self.bailout_max, self.eps)
            if self.has_bailout
            else None
        )

        out4 = _row_invariant_bridge_blend(xf, m_tilde, delta_eff, self.g_state_eff, self.gamma_eff, orig_dtype, bailout=bailout)
        return out4.reshape(M, self.stream_dim)

    def forward(self, x: torch.Tensor, prev_taps: List[torch.Tensor]) -> torch.Tensor:
        prefix = x.shape[:-1]
        M = 1
        for s in prefix:
            M *= int(s)
        if M == 0:
            return torch.empty_like(x)
        x2 = x.reshape(M, self.stream_dim)
        p2 = [t.reshape(M, self.stream_dim) for t in prev_taps]
        if x2.is_cuda:
            if M <= ROW_INVARIANT_MAX_M:
                if _HAVE_TRITON and x2.dtype in (torch.float32, torch.bfloat16, torch.float16):
                    out = self._forward_cuda_rowinv_2d(x2, p2)
                else:
                    with _Fp32NoTF32():
                        out = (
                            self._forward_torch_2d(x2, p2)
                            if M == 1
                            else torch.cat([self._forward_torch_2d(x2[i:i + 1], [t[i:i + 1] for t in p2]) for i in range(M)], dim=0)
                        )
            else:
                if _HAVE_TRITON and x2.dtype == torch.bfloat16:
                    out = self._forward_cuda_chunk_2d(x2, p2)
                else:
                    with _Fp32NoTF32():
                        out = self._forward_torch_2d(x2, p2)
            return out.reshape(*prefix, self.stream_dim)

        if M == 1:
            return self._forward_torch_2d(x2, p2).reshape(*prefix, self.stream_dim)
        rows = [self._forward_torch_2d(x2[i:i + 1], [t[i:i + 1] for t in p2]) for i in range(M)]
        return torch.cat(rows, dim=0).reshape(*prefix, self.stream_dim)


# ------------------------------------------------------------------ Opaque Residual Seam for Loop4-HC
@dataclass(frozen=True)
class LoopAction:
    """Declarative bridge hook executed inside `Loop4HCMixerHC.close_step`."""

    save_anchor: bool = False
    mixer_layer: int | None = None
    mixer: Loop4HCPreFoldedCrossPassMixer | None = None
    save_tap_layer: int | None = None
    clear_tap_layer: int | None = None
    save_exit: bool = False
    workspace_entry: Loop4HCPreFoldedWorkspaceEntry | None = None
    loop_cd_omega_buf: torch.Tensor | None = None
    loop_cd_omega: float = 0.0
    clear_lbuf: bool = False
    pass_idx: int = 0
    phys_layer: int = -1

    @property
    def mutates_h(self) -> bool:
        return (
            self.mixer is not None
            or self.workspace_entry is not None
            or self.loop_cd_omega_buf is not None
        )

    @property
    def uses_bridge_gemm(self) -> bool:
        return self.mixer is not None or self.workspace_entry is not None

    def scalars(self) -> dict:
        out: dict = {"pass_idx": self.pass_idx, "phys_layer": self.phys_layer}
        if self.save_anchor:
            out["save_anchor"] = True
        if self.mixer is not None:
            out["mixer_layer"] = self.mixer_layer
            out["mixer_cands"] = self.mixer.num_candidates
            out["mixer_rank"] = self.mixer.rank
            out["mixer_qdim"] = self.mixer.query_dim
            if not self.mixer.use_rms_match_delta:
                out["mixer_rms_match_delta"] = False
            if self.mixer.has_bailout:
                out["mixer_bailout_max"] = repr(float(self.mixer.bailout_max))
        if self.save_tap_layer is not None:
            out["save_tap_layer"] = self.save_tap_layer
        if self.clear_tap_layer is not None:
            out["clear_tap_layer"] = self.clear_tap_layer
        if self.save_exit:
            out["save_exit"] = True
        if self.workspace_entry is not None:
            out["we_cands"] = self.workspace_entry.num_candidates
            out["we_rank"] = self.workspace_entry.rank
            out["we_qdim"] = self.workspace_entry.query_dim
            if not self.workspace_entry.use_rms_match_delta:
                out["we_rms_match_delta"] = False
            if self.workspace_entry.has_bailout:
                out["we_bailout_max"] = repr(float(self.workspace_entry.bailout_max))
        if self.loop_cd_omega_buf is not None:
            out["loop_cd_omega"] = repr(float(self.loop_cd_omega))
        if self.clear_lbuf:
            out["clear_lbuf"] = True
        return out


class Loop4HCMixerHC(Qwen4MixerHC):
    """4-stream Hyper-Connections residual carrying opaque `(h, n, lbuf)` Loop4-HC stream state.

    Every tensor op runs strictly inside bound `Step`s (`passes/trace.py` clean), and every tensor
    saved into `lbuf` (`anchor`, `exits`, `taps[lid]`) is explicitly `.clone()`d so subsequent
    in-place `KQ.inject_norm(..., inplace=True)` in chunk prefill (`M >= 512`) never aliases saved
    states.
    """

    name = "loop4hc.mixer_hc"

    def __init__(
        self,
        hidden: int,
        streams: int,
        eps: float,
        mixer_layers: tuple[int, ...] = (),
        dtype: torch.dtype = torch.bfloat16,
        fused_mix: bool = False,
        save_anchor_on_begin: bool = False,
        bridge_modules: dict | None = None,
    ):
        super().__init__(hidden, streams, eps, dtype=dtype, fused_mix=fused_mix)
        self.mixer_layers = tuple(int(x) for x in mixer_layers)
        self.save_anchor_on_begin = bool(save_anchor_on_begin)
        self.bridge_modules = bridge_modules or {}

    def weights(self) -> dict:
        out: dict = {}
        for k, v in self.bridge_modules.items():
            if isinstance(v, nn.Module):
                for bn, bt in v.named_buffers():
                    out[f"{k}.{bn}"] = bt
            elif torch.is_tensor(v):
                out[k] = v
        return out

    def begin_step(self, regime: str, device=None) -> Step:
        check_regime(regime)
        base = super().begin_step(regime, device)
        mixer_layers = self.mixer_layers
        save_on_begin = self.save_anchor_on_begin

        def run(ctx, e):
            h, n = base(ctx, e)
            lbuf = {
                "anchor": h.clone() if save_on_begin else None,
                "exits": [],
                "taps": {lid: [] for lid in mixer_layers},
            }
            return h, n, lbuf

        return Step(
            self.name, f"{self.name}.begin/{regime}", run, base.props,
            launches=base.launches,
            scalars=self._sc(mixer_layers=mixer_layers, save_anchor_on_begin=save_on_begin),
            subs=(base,),
        )

    def pre_step(self, regime: str, device=None, step=None) -> Step:
        check_regime(regime)

        def run(ctx, s):
            h, n, lbuf = s
            h2 = step(ctx, h)
            return (h2, n, lbuf) if (h2 is h) else (h2, None, lbuf)

        return Step(self.name, f"{self.name}.pre/{regime}", run, step.props, launches=step.launches, subs=(step,))

    def open_step(
        self,
        regime: str,
        device=None,
        norm=None,
        down=None,
        up=None,
        prequant_fp8: bool = False,
        prequant_nv4: bool = False,
    ) -> Step:
        base = super().open_step(
            regime, device, norm=norm, down=down, up=up,
            prequant_fp8=prequant_fp8, prequant_nv4=prequant_nv4,
        )

        def run(ctx, s):
            h, n, lbuf = s
            x, di, (h2, n2) = base(ctx, (h, n))
            return x, di, (h2, n2, lbuf)

        return Step(
            self.name, f"{self.name}.site/{regime}", run, base.props,
            launches=base.launches, scalars=base.scalars, subs=(base,),
        )

    def close_step(
        self,
        regime: str,
        device=None,
        rank: int = 0,
        next_norm=None,
        loop_action: LoopAction | None = None,
    ) -> Step:
        if loop_action is not None and loop_action.mutates_h and next_norm is not None:
            raise ValueError("next_norm must be None at any site immediately before a Loop4-HC bridge mutation")
        c = self.close(regime, device, rank=rank, next_norm=next_norm)
        if loop_action is None:
            def run_plain(ctx, s, y, di):
                h, n = c(ctx, s[0], y, di)
                return h, n, s[2]

            return Step(
                self.name, c.name, run_plain, c.props,
                launches=c.launches, scalars=c.scalars, subs=(c,),
            )

        act = loop_action
        hc, eps = self.hc, self.eps
        is_cuda = (device is not None and torch.device(device).type == "cuda")
        # In CUDA chunk prefill (`M > 32`), bridge GEMMs use BF16-TC (or FP32 cuBLAS) -> Props(False, "G", False).
        # In row/block (and all CPU regimes), every bridge op is strictly bitwise row-invariant -> Props(True, "R", True).
        props = _G if (regime == "chunk" and is_cuda and act.uses_bridge_gemm) else c.props
        extra_launches: list[str] = []
        if act.save_anchor:
            extra_launches.append("loop4hc_save_anchor")
        if act.mixer is not None:
            extra_launches.append("loop4hc_cross_pass_mixer")
        if act.save_tap_layer is not None:
            extra_launches.append("loop4hc_save_tap")
        if act.save_exit:
            extra_launches.append("loop4hc_save_exit")
        if act.workspace_entry is not None:
            extra_launches.append("loop4hc_workspace_entry")
        if act.loop_cd_omega_buf is not None:
            extra_launches.append("loop4hc_loop_cd")

        def run_bridge(ctx, s, y, di):
            h, n = c(ctx, s[0], y, di)
            prev_buf = s[2]
            lbuf = {
                "anchor": prev_buf["anchor"],
                "exits": list(prev_buf["exits"]),
                "taps": {k: list(v) for k, v in prev_buf["taps"].items()},
            }
            if act.save_anchor:
                lbuf["anchor"] = h.clone()
            if act.mixer is not None:
                h = act.mixer(h, lbuf["taps"][act.mixer_layer])
                n = None
            if act.save_tap_layer is not None:
                lbuf["taps"][act.save_tap_layer].append(h.clone())
            if act.clear_tap_layer is not None:
                lbuf["taps"][act.clear_tap_layer] = []
            if act.save_exit:
                lbuf["exits"].append(h.clone())
            if act.workspace_entry is not None:
                h = act.workspace_entry(lbuf["anchor"], lbuf["exits"])
                n = None
            if act.loop_cd_omega_buf is not None:
                h = apply_loop_cd_hidden(h, lbuf["exits"][0], act.loop_cd_omega_buf, hc_count=hc, eps=eps)
                n = None
            if act.clear_lbuf:
                lbuf = {"anchor": None, "exits": [], "taps": {}}
            return h, n, lbuf

        sc = dict(c.scalars)
        sc["loop_action"] = act.scalars()
        return Step(
            self.name, f"{c.name}.loop4hc", run_bridge, props,
            launches=c.launches + tuple(extra_launches),
            scalars=sc,
            subs=(c,),
        )

    def end_step(
        self,
        regime: str,
        device=None,
        norm=None,
        down=None,
        up=None,
        prequant_fp8: bool = False,
        prequant_nv4: bool = False,
    ) -> Step:
        base = super().end_step(
            regime, device, norm=norm, down=down, up=up,
            prequant_fp8=prequant_fp8, prequant_nv4=prequant_nv4,
        )

        def run(ctx, s):
            h, n, _lbuf = s
            return base(ctx, (h, n))

        return Step(
            self.name, f"{self.name}.end/{regime}", run, base.props,
            launches=base.launches, scalars=base.scalars, subs=(base,),
        )


__all__ = [
    "Loop4HCMixerHC",
    "Loop4HCPreFoldedCrossPassMixer",
    "Loop4HCPreFoldedWorkspaceEntry",
    "LoopAction",
    "ROW_INVARIANT_MAX_M",
    "_row_invariant_fp32_mm",
    "apply_loop_cd_hidden",
]
