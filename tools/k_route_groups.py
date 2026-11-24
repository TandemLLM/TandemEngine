"""Grouped expert routing, one program a row (ENG-601): `route.topk`'s rule with groups, on fp32 router logits.

    select(logits [M, E] fp32, bias [E] fp32, k, groups=(G, keep, per), scale=1.0, renorm=True, eps=1e-20,
           sigmoid=True) -> (ids int32 [M, k] best first, wts fp32 [M, k])
    bound(bias, k, groups, scale, renorm, eps) -> select(logits): the op's `select`, its options fixed

The scores s = sigmoid(logits) (`sigmoid=False`: the input is the scores), unrounded; the choice by s + bias; the
experts in G groups of E / G in id order, a group scored by the sum of its `per` best choice scores (best first),
the `keep` best groups kept and the others' experts out of the choice (-inf); then the top k of what stays. The
weights are the chosen scores s (the bias for the choice only), divided by their sum plus eps when `renorm`, times
the scale; the sum runs in choice order.

Every choice is a stable sort's, highest first: a tie goes to the lower group or expert id (tl.argmax's left tie
break), as `route.topk`'s reference sorts. A row is one program and reads only its own logits, so its bits are its
one-row call's. The same body as the bank's ungrouped router (one argmax a slot, the weights summed as chosen), with
the group mask in front of it.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:          # noqa: BLE001  (a CPU venv without Triton)
    HAVE_TRITON = False


def _pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


if HAVE_TRITON:

    @triton.jit
    def _route_groups(LG, BIAS, IDS, WTS, E, EG, scale, eps, EB: tl.constexpr, G: tl.constexpr, GB: tl.constexpr,
                      KEEP: tl.constexpr, PER: tl.constexpr, KK: tl.constexpr, NORM: tl.constexpr,
                      SIG: tl.constexpr):
        m = tl.program_id(0).to(tl.int64)
        e = tl.arange(0, EB)
        msk = e < E
        x = tl.load(LG + m * E + e, mask=msk, other=0.0)
        if SIG:
            s = tl.sigmoid(x)
        else:
            s = x
        c = tl.where(msk, s + tl.load(BIAS + e, mask=msk, other=0.0), float("-inf"))
        gid = e // EG
        gi = tl.arange(0, GB)
        gs = tl.full([GB], float("-inf"), tl.float32)
        for g in tl.static_range(G):
            cg = tl.where(gid == g, c, float("-inf"))
            acc = tl.max(cg, axis=0)
            j = tl.argmax(cg, axis=0)
            for _p in tl.static_range(1, PER):
                cg = tl.where(e == j, float("-inf"), cg)
                j = tl.argmax(cg, axis=0)
                acc = acc + tl.max(cg, axis=0)
            gs = tl.where(gi == g, acc, gs)
        kept = gid < 0
        for _i in tl.static_range(KEEP):
            jg = tl.argmax(gs, axis=0)
            kept = kept | (gid == jg)
            gs = tl.where(gi == jg, float("-inf"), gs)
        c = tl.where(kept, c, float("-inf"))
        tot = tl.zeros([1], dtype=tl.float32)
        for i in tl.static_range(KK):
            j = tl.argmax(c, axis=0)
            w = tl.sum(tl.where(e == j, s, 0.0), axis=0)
            tl.store(IDS + m * KK + i + tl.arange(0, 1), j.to(tl.int32) + tl.zeros([1], dtype=tl.int32))
            tl.store(WTS + m * KK + i + tl.arange(0, 1), w + tl.zeros([1], dtype=tl.float32))
            tot += w
            c = tl.where(e == j, float("-inf"), c)
        kk = tl.arange(0, KK)
        wv = tl.load(WTS + m * KK + kk)
        if NORM:
            # round to nearest: Triton compiles fp32 `/` (and fdiv's ieee_rounding) to an approximate divide on CUDA
            wv = tl.math.div_rn(wv, tot + eps)
        tl.store(WTS + m * KK + kk, wv * scale)


def select(logits: torch.Tensor, bias: torch.Tensor, k: int, groups: tuple, scale: float = 1.0, renorm: bool = True,
           eps: float = 1e-20, sigmoid: bool = True) -> tuple:
    """Rows of fp32 router logits -> (ids int32 [M, k], wts fp32 [M, k]) by the grouped rule (module docstring)."""
    if not HAVE_TRITON:
        raise RuntimeError("k_route_groups needs Triton (on a CPU, its interpreter: TRITON_INTERPRET=1)")
    G, keep, per = (int(v) for v in groups)
    M, E = logits.shape
    if E % G or not 0 < per <= E // G or not 0 < keep <= G or not 0 < k <= keep * (E // G):
        raise ValueError(f"{E} experts in groups {groups} for k={k}: G divides E, a group holds `per`, the kept "
                         "groups hold k")
    if k & (k - 1):
        raise ValueError(f"k={k}: a power of two (the weights' vector)")
    if logits.dtype != torch.float32 or bias.dtype != torch.float32 or bias.numel() != E:
        raise ValueError(f"logits fp32 [M, E] and bias fp32 [E] (got {logits.dtype}, {bias.dtype} [{bias.numel()}])")
    lg, b = logits.contiguous(), bias.contiguous()
    ids = torch.empty(M, k, dtype=torch.int32, device=logits.device)
    wts = torch.empty(M, k, dtype=torch.float32, device=logits.device)
    if M:
        _route_groups[(M,)](lg, b, ids, wts, E, E // G, float(scale), float(eps), EB=_pow2(E), G=G, GB=_pow2(G),
                            KEEP=keep, PER=per, KK=k, NORM=bool(renorm), SIG=bool(sigmoid), num_warps=4)
    return ids, wts


def bound(bias: torch.Tensor, k: int, groups: tuple, scale: float = 1.0, renorm: bool = True,
          eps: float = 1e-20):
    """`route.topk`'s `select` (logits -> ids, wts) with the rule's constants fixed."""
    b = bias.float().contiguous()

    def run(logits):
        return select(logits, b, k, groups, scale, renorm, eps)
    run.__qualname__ = "k_route_groups.select"
    return run
