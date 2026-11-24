"""A weight read as stored times a prompt chunk's rows, a tile of outputs a program, each output element's own sum in the
row kernel's shape (round 4 P2, ENG-605): Triton, a torch twin.

    gemv(x [M, K] bf16, w [N, K] as stored (bf16, fp16 or fp32), tm=TM, tn=TN) -> fp32 [M, N]
    reference(x, w)                     the products in plain torch, fp32, a row at a time (its bits are not the kernel's)

The row kernel this follows is the one-program-an-element product (engine/models/hy4_flash/kernels.py `_gemv` and its
launch `gemv`; not imported, that file is Hy4-flash's): a program computes x[m] . w[j] in steps of KB =
min(pow2(K), 4096) columns from 16 up, each step the fp32 products of the step's columns summed by `tl.sum` over the
block's threads (8 warps), added to an fp32 accumulator that starts at zero. A prompt chunk of 2,048 rows times a
512-row router is a million such programs, each reading its x row and w row again.

Here a program takes a tile of TM rows by TN outputs and computes each of its TM x TN elements with that program's
body, unchanged: the same step width, the same loads (the column mask only), the same 1-D `tl.sum` over the same
block of threads, the same accumulator. Its x rows and w rows are read once from memory and again from the SM's
cache for the tile's other elements. A row or output past the call's (the last tile's) reads the call's last one, so
the loads keep their mask, and its element is not stored.

What the bits depend on: an element's x row, w row and K, never M, N, the tile or the other elements: each element is
the row kernel's arithmetic on the same block shape (KB, warps). Equal to `_gemv` to the bit is the claim (design EQ);
the compiled kernel's bits are proven on the device only (round4/P2/device-todo.txt: the interpreter on the Spark CPU,
then the GPU on random shapes and on every router of the 4.05 pack's prompt chunks). Out: fp32 only (the stored
products' and the router's form: the sigmoid and bf16 epilogues of `_gemv` are not here).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:          # noqa: BLE001  (a Mac, a CPU venv: the reference only)
    HAVE_TRITON = False

#: the row kernel's block shape (hy4_flash/kernels.py `gemv`: KB = min(_pow2(K), 4096) from 16, num_warps 8; copied,
#: not imported; tests/test_k_gemv_tile.py holds them to that file)
KB_MIN = 16
KB_MAX = 4096
WARPS = 8
#: rows and outputs a program takes (the bits do not depend on them; the device's sweep picks the launch)
TM = 8
TN = 8


def kb_of(K: int) -> int:
    """The row kernel's step width for K columns: the power of two from 16 that covers K, at most 4,096."""
    p = KB_MIN
    while p < K:
        p *= 2
    return min(p, KB_MAX)


if HAVE_TRITON:

    @triton.jit
    def _tile(X, W, OUT, M, K, N, s_x, s_w, KB: tl.constexpr, TM: tl.constexpr, TN: tl.constexpr):
        m0 = tl.program_id(0).to(tl.int64) * TM
        j0 = tl.program_id(1).to(tl.int64) * TN
        for i in tl.static_range(TM):
            m = tl.minimum(m0 + i, M - 1)
            for jj in tl.static_range(TN):
                j = tl.minimum(j0 + jj, N - 1)
                # the row kernel's body (hy4_flash/kernels.py `_gemv`), line for line
                acc = tl.zeros([1], dtype=tl.float32)
                for k0 in range(0, K, KB):
                    k = k0 + tl.arange(0, KB)
                    msk = k < K
                    x = tl.load(X + m * s_x + k, mask=msk, other=0.0).to(tl.float32)
                    w = tl.load(W + j * s_w + k, mask=msk, other=0.0).to(tl.float32)
                    acc += tl.sum(x * w, axis=0)
                tl.store(OUT + m * N + j + tl.arange(0, 1), acc, mask=(m0 + i < M) & (j0 + jj < N))


def gemv(x: torch.Tensor, w: torch.Tensor, tm: int = TM, tn: int = TN) -> torch.Tensor:
    """x [M, K] bf16 @ w [N, K]^T (as stored) -> fp32 [M, N]: a program a tile of tm rows by tn outputs, each element
    the row kernel's sum."""
    M, K = x.shape
    N = w.shape[0]
    out = torch.empty(M, N, dtype=torch.float32, device=x.device)
    if M == 0 or N == 0:
        return out
    _tile[(triton.cdiv(M, tm), triton.cdiv(N, tn))](x, w, out, M, K, N, x.stride(0), w.stride(0), KB=kb_of(K),
                                                    TM=tm, TN=tn, num_warps=WARPS)
    return out


def reference(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The products in torch: both widened to fp32 (exact), summed in fp32 a row at a time; fp32 [M, N]."""
    wf = w.float()
    if x.shape[0] == 0:
        return torch.empty(0, w.shape[0], dtype=torch.float32, device=x.device)
    return torch.cat([F.linear(x[i:i + 1].float(), wf) for i in range(x.shape[0])])
