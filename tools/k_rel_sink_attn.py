"""Model-neutral L2Clip + Low-Rank RelPos Bias + Dynamic Sink Attention reference & sm_121a Triton kernels.

Provides:
- `SPLIT_KV`, `class_of`: context split-K buckets so CUDA graphs never freeze cache length `L`.
- `rel_sink_attn_rows`: graph-safe, split-K deterministic attention for decode and tree verify (`M <= 32`).
- `rel_sink_attn_chunk`: FlashAttention2-style tiled prefill (`O(M)` temp memory up to max_len=262K).
- `rel_sink_attn_reference`: exact PyTorch reference.
"""

from __future__ import annotations

import functools

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:  # noqa: BLE001
    HAVE_TRITON = False

SPLIT_KV = 512
_BLOCK_D = 128
_BLOCK_REL = 16
_ROWS_BN = 32
_CHUNK_BM = 32
_CHUNK_BN = 64


def class_of(rows: int, cap: int, split_kv: int = SPLIT_KV) -> int:
    """Smallest power-of-2 split count `ns >= 1` covering `rows` (up to `cap`)."""
    need = max(1, (int(rows) + split_kv - 1) // split_kv)
    max_ns = max(1, (int(cap) + split_kv - 1) // split_kv)
    ns = 1
    while ns < need and ns < max_ns:
        ns *= 2
    return min(ns, max_ns)


def rel_sink_attn_reference(qh: torch.Tensor, kh: torch.Tensor, vh: torch.Tensor,
                            rel_h: torch.Tensor, rel_proj: torch.Tensor, sinks: torch.Tensor,
                            q_pos: torch.Tensor, kv_pos: torch.Tensor, rel_extent: int,
                            mask_vis: torch.Tensor | None = None) -> torch.Tensor:
    """Exact softmax attention competing with dynamic per-token sink and low-rank relative position bias."""
    Hq, M, D = qh.shape[1], qh.shape[0], qh.shape[2]
    Hk = kh.shape[0]
    rep = Hq // Hk
    k_rep = kh.repeat_interleave(rep, dim=0)
    v_rep = vh.repeat_interleave(rep, dim=0)
    scores = torch.matmul(qh.transpose(0, 1), k_rep.transpose(-1, -2)) * (D ** -0.5)
    dist = q_pos[:, None] - kv_pos[None, :]
    valid = (dist >= 0) & (dist < rel_extent)
    g_idx = dist.clamp(0, rel_extent - 1).unsqueeze(0).expand(Hq, -1, -1)
    rel_logits = torch.matmul(rel_h.transpose(0, 1), rel_proj.to(rel_h.dtype))
    bias = rel_logits.gather(-1, g_idx).masked_fill(~valid.unsqueeze(0), 0.0)
    scores = scores + bias.to(scores.dtype)
    if mask_vis is not None:
        scores = scores.masked_fill(~mask_vis.unsqueeze(0), float("-inf"))
    s = sinks.transpose(0, 1).unsqueeze(-1).to(scores.dtype)
    probs = F.softmax(torch.cat([scores, s], dim=-1).float(), dim=-1)[..., :-1].to(qh.dtype)
    return torch.matmul(probs, v_rep).transpose(0, 1).contiguous().view(M, Hq * D)


if HAVE_TRITON:

    @triton.jit
    def _rel_sink_rows_split(
        Q, KC, VC, KB, VB, RH, RP, SNK, POS, CTL, ANC, PM, PL, PACC, OUT,
        s_qm, s_qh,
        s_kch, s_kcr, s_vch, s_vcr,
        s_kbh, s_kbr, s_vbh, s_vbr,
        s_rh_m, s_rh_h,
        s_rp_h, s_rp_r, s_rp_e,
        s_sk_m, s_sk_h,
        s_ctl, s_anc,
        SCALE,
        HQ: tl.constexpr, REP: tl.constexpr, D: tl.constexpr, D_REL: tl.constexpr,
        REL_EXTENT: tl.constexpr, WINDOW: tl.constexpr, HAS_BLK: tl.constexpr,
        NA: tl.constexpr, SPLIT: tl.constexpr, NS: tl.constexpr,
        BN: tl.constexpr, BD: tl.constexpr, BR: tl.constexpr,
    ):
        r = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        s = tl.program_id(2).to(tl.int64)
        hk = h // REP

        total_kv = tl.load(CTL + r * s_ctl).to(tl.int64)
        L = tl.load(CTL + r * s_ctl + 1).to(tl.int64)
        q_pos = tl.load(POS + r).to(tl.int64)

        kv_lo = tl.maximum(tl.full((), 0, tl.int64), total_kv - WINDOW) if WINDOW > 0 else tl.full((), 0, tl.int64)
        s_start = kv_lo + s * SPLIT
        s_end = total_kv if NS == 1 else tl.minimum(total_kv, s_start + SPLIT)

        d_offs = tl.arange(0, BD)
        d_mask = d_offs < D

        if s_start >= s_end:
            if NS > 1:
                slot = (r * HQ + h) * NS + s
                tl.store(PM + slot, float("-inf"))
                tl.store(PL + slot, 0.0)
                tl.store(PACC + slot * D + d_offs, tl.zeros([BD], dtype=tl.float32), mask=d_mask)
            else:
                tl.store(OUT + r * (HQ * D) + h * D + d_offs, tl.zeros([BD], dtype=tl.bfloat16), mask=d_mask)
            return

        q_vec = tl.load(Q + r * s_qm + h * s_qh + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        r_offs = tl.arange(0, BR)
        r_mask = r_offs < D_REL
        rel_vec = tl.load(RH + r * s_rh_m + h * s_rh_h + r_offs, mask=r_mask, other=0.0).to(tl.float32)

        m_i = -1e38
        have = 0
        l_i = 0.0
        acc = tl.zeros([BD], dtype=tl.float32)

        for n0 in range(s_start, s_end, BN):
            offs_n = n0 + tl.arange(0, BN)
            valid_n = offs_n < s_end
            kv_safe = tl.minimum(offs_n, s_end - 1)
            is_blk = kv_safe >= L
            d_idx = tl.where(is_blk, kv_safe - L, 0)
            anc_slot = tl.load(ANC + r * s_anc + tl.minimum(d_idx, NA - 1), mask=valid_n & is_blk, other=0)

            if HAS_BLK:
                ring_idx = kv_safe % WINDOW
                blk_idx = tl.maximum(anc_slot - L, 0)
                k_c = tl.load(
                    KC + hk * s_kch + ring_idx[:, None] * s_kcr + d_offs[None, :],
                    mask=(valid_n & (~is_blk))[:, None] & d_mask[None, :], other=0.0,
                ).to(tl.float32)
                k_b = tl.load(
                    KB + hk * s_kbh + blk_idx[:, None] * s_kbr + d_offs[None, :],
                    mask=(valid_n & is_blk)[:, None] & d_mask[None, :], other=0.0,
                ).to(tl.float32)
                k_tile = tl.where(is_blk[:, None], k_b, k_c)
                v_c = tl.load(
                    VC + hk * s_vch + ring_idx[:, None] * s_vcr + d_offs[None, :],
                    mask=(valid_n & (~is_blk))[:, None] & d_mask[None, :], other=0.0,
                ).to(tl.float32)
                v_b = tl.load(
                    VB + hk * s_vbh + blk_idx[:, None] * s_vbr + d_offs[None, :],
                    mask=(valid_n & is_blk)[:, None] & d_mask[None, :], other=0.0,
                ).to(tl.float32)
                v_tile = tl.where(is_blk[:, None], v_b, v_c)
            else:
                slot_g = tl.where(is_blk, anc_slot, kv_safe)
                k_tile = tl.load(
                    KC + hk * s_kch + slot_g[:, None] * s_kcr + d_offs[None, :],
                    mask=valid_n[:, None] & d_mask[None, :], other=0.0,
                ).to(tl.float32)
                v_tile = tl.load(
                    VC + hk * s_vch + slot_g[:, None] * s_vcr + d_offs[None, :],
                    mask=valid_n[:, None] & d_mask[None, :], other=0.0,
                ).to(tl.float32)

            qk = tl.sum(k_tile * q_vec[None, :], axis=1) * SCALE
            dist = tl.where(is_blk, (total_kv - 1 - kv_safe).to(tl.int64), q_pos - kv_safe)
            valid_rel = valid_n & (dist >= 0) & (dist < REL_EXTENT)
            dist_clamped = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
            rp_tile = tl.load(
                RP + h * s_rp_h + r_offs[None, :] * s_rp_r + dist_clamped[:, None] * s_rp_e,
                mask=valid_rel[:, None] & r_mask[None, :], other=0.0,
            ).to(tl.float32)
            rel_bias = tl.sum(rp_tile * rel_vec[None, :], axis=1)
            scores = tl.where(valid_n, qk + tl.where(valid_rel, rel_bias, 0.0), float("-inf"))

            m_tile = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_tile) if have else m_tile
            alpha = tl.exp(m_i - m_new) if have else 0.0
            p = tl.where(valid_n, tl.exp(scores - m_new), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
            m_i = m_new
            have = 1

        if NS == 1:
            snk = tl.load(SNK + r * s_sk_m + h * s_sk_h).to(tl.float32)
            m_new = tl.maximum(m_i, snk)
            alpha = tl.exp(m_i - m_new)
            l_new = l_i * alpha + tl.exp(snk - m_new)
            out_vec = (acc * (alpha / l_new)).to(tl.bfloat16)
            tl.store(OUT + r * (HQ * D) + h * D + d_offs, out_vec, mask=d_mask)
        else:
            slot = (r * HQ + h) * NS + s
            tl.store(PM + slot, m_i)
            tl.store(PL + slot, l_i)
            tl.store(PACC + slot * D + d_offs, acc, mask=d_mask)

    @triton.jit
    def _rel_sink_rows_combine(
        PM, PL, PACC, SNK, OUT,
        s_sk_m, s_sk_h,
        HQ: tl.constexpr, D: tl.constexpr, NS: tl.constexpr, BD: tl.constexpr,
    ):
        r = tl.program_id(0)
        h = tl.program_id(1)
        d_offs = tl.arange(0, BD)
        d_mask = d_offs < D
        base = (r * HQ + h) * NS

        m_tot = 0.0
        l_tot = 0.0
        acc = tl.zeros([BD], dtype=tl.float32)
        have = 0

        for s in range(NS):
            l_s = tl.load(PL + base + s)
            if l_s > 0.0:
                m_s = tl.load(PM + base + s)
                o_s = tl.load(PACC + (base + s) * D + d_offs, mask=d_mask, other=0.0)
                if have == 0:
                    m_tot = m_s
                    l_tot = l_s
                    acc = o_s
                    have = 1
                else:
                    m_new = tl.maximum(m_tot, m_s)
                    a1 = tl.exp(m_tot - m_new)
                    a2 = tl.exp(m_s - m_new)
                    m_tot = m_new
                    l_tot = l_tot * a1 + l_s * a2
                    acc = acc * a1 + o_s * a2

        snk = tl.load(SNK + r * s_sk_m + h * s_sk_h).to(tl.float32)
        if have == 0:
            out_vec = tl.zeros([BD], dtype=tl.bfloat16)
        else:
            m_new = tl.maximum(m_tot, snk)
            alpha = tl.exp(m_tot - m_new)
            l_new = l_tot * alpha + tl.exp(snk - m_new)
            out_vec = (acc * (alpha / l_new)).to(tl.bfloat16)
        tl.store(OUT + r * (HQ * D) + h * D + d_offs, out_vec, mask=d_mask)

    @triton.jit
    def _rel_sink_chunk_kernel(
        Q, KC, VC, REL_LG, SNK, QPOS, OUT,
        s_qm, s_qh,
        s_kch, s_kcr, s_vch, s_vcr,
        s_lg_h, s_lg_m, s_lg_e,
        s_sk_m, s_sk_h,
        M, KV_LEN, KV_START,
        SCALE,
        HQ: tl.constexpr, REP: tl.constexpr, D: tl.constexpr,
        REL_EXTENT: tl.constexpr, WINDOW: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
    ):
        bm = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        hk = h // REP
        m0 = bm * BM
        offs_m = m0 + tl.arange(0, BM).to(tl.int64)
        mask_m = offs_m < M
        d_offs = tl.arange(0, BD).to(tl.int64)
        d_mask = d_offs < D

        q_pos = tl.load(QPOS + offs_m, mask=mask_m, other=-1).to(tl.int64)
        q_blk = tl.load(
            Q + offs_m[:, None] * s_qm + h * s_qh + d_offs[None, :],
            mask=mask_m[:, None] & d_mask[None, :], other=0.0,
        )

        # Conservative KV range covered by any query row in this BM block
        q_last_idx = tl.minimum(m0 + BM - 1, M - 1)
        q_first_idx = tl.minimum(m0, M - 1)
        max_qp = tl.load(QPOS + q_last_idx).to(tl.int64)
        min_qp = tl.load(QPOS + q_first_idx).to(tl.int64)
        j_hi = tl.minimum(KV_LEN, (max_qp - KV_START + 1).to(tl.int32))
        j_lo = tl.maximum(0, (min_qp - KV_START - WINDOW + 1).to(tl.int32)) if WINDOW > 0 else 0

        m_i = tl.full([BM], -1e38, dtype=tl.float32)
        l_i = tl.zeros([BM], dtype=tl.float32)
        acc = tl.zeros([BM, BD], dtype=tl.float32)

        offs_n0 = tl.arange(0, BN).to(tl.int64)
        for j0 in range(j_lo, j_hi, BN):
            offs_n = j0 + offs_n0
            valid_n = offs_n < j_hi
            kv_pos = KV_START + offs_n

            k_blk = tl.load(
                KC + hk * s_kch + offs_n[None, :] * s_kcr + d_offs[:, None],
                mask=valid_n[None, :] & d_mask[:, None], other=0.0,
            )
            scores = tl.dot(q_blk, k_blk).to(tl.float32) * SCALE

            dist = q_pos[:, None] - kv_pos[None, :]
            causal = (dist >= 0) & valid_n[None, :]
            if WINDOW > 0:
                causal = causal & (dist < WINDOW)

            # Skip relative bias load when the entire tile has dist >= REL_EXTENT
            tile_min_dist = min_qp - (KV_START + j0 + BN - 1)
            if tile_min_dist < REL_EXTENT:
                valid_rel = causal & (dist < REL_EXTENT)
                d_clamped = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
                bias = tl.load(
                    REL_LG + h * s_lg_h + offs_m[:, None] * s_lg_m + d_clamped * s_lg_e,
                    mask=mask_m[:, None] & valid_rel, other=0.0,
                ).to(tl.float32)
                scores = scores + tl.where(valid_rel, bias, 0.0)

            scores = tl.where(causal, scores, float("-inf"))
            m_tile = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_tile)
            # If row had zero valid keys so far and in this tile, avoid exp(-inf - (-inf))
            safe_m = tl.where(m_new > -1e30, m_new, 0.0)
            alpha = tl.where(m_i > -1e30, tl.exp(m_i - safe_m), 0.0)
            p = tl.where(causal, tl.exp(scores - safe_m[:, None]), 0.0)

            v_blk = tl.load(
                VC + hk * s_vch + offs_n[:, None] * s_vcr + d_offs[None, :],
                mask=valid_n[:, None] & d_mask[None, :], other=0.0,
            )
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v_blk.dtype), v_blk).to(tl.float32)
            m_i = tl.where(m_new > -1e30, m_new, -1e38)

        snk = tl.load(SNK + offs_m * s_sk_m + h * s_sk_h, mask=mask_m, other=0.0).to(tl.float32)
        m_new = tl.maximum(m_i, snk)
        alpha = tl.where(m_i > -1e30, tl.exp(m_i - m_new), 0.0)
        l_new = l_i * alpha + tl.exp(snk - m_new)
        out_blk = (acc * (alpha / l_new)[:, None]).to(tl.bfloat16)
        tl.store(OUT + offs_m[:, None] * (HQ * D) + h * D + d_offs[None, :], out_blk,
                 mask=mask_m[:, None] & d_mask[None, :])


def rel_sink_attn_rows(
    qh: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    rel_h: torch.Tensor,
    rel_proj: torch.Tensor,
    sinks: torch.Tensor,
    pos: torch.Tensor,
    ctl: torch.Tensor,
    anc: torch.Tensor,
    ns: int,
    window: int = 0,
    rel_extent: int = 1024,
    k_blk: torch.Tensor | None = None,
    v_blk: torch.Tensor | None = None,
    bufs: dict | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Graph-safe, split-K deterministic attention for decode & verify (`M <= 32`).

    Inputs:
      qh: [M, Hq, D] bf16; k_cache/v_cache: [Hk, cap, D] bf16;
      rel_h: [M, Hq, d_rel] bf16; rel_proj: [Hq, d_rel, rel_extent];
      sinks: [M, Hq]; pos: [M] int64; ctl: [M, 2] int32; anc: [M, NA] int32.
    """
    M, Hq, D = qh.shape
    if M == 0:
        return torch.empty(0, Hq * D, dtype=qh.dtype, device=qh.device)
    assert HAVE_TRITON and qh.is_cuda, "rel_sink_attn_rows requires CUDA + Triton"
    Hk = k_cache.shape[0]
    rep = Hq // Hk
    d_rel = rel_h.shape[-1]
    BD = max(16, triton.next_power_of_2(D))
    BR = max(16, triton.next_power_of_2(d_rel))
    if window > 0:
        ns = max(1, (int(window) + SPLIT_KV - 1) // SPLIT_KV) if bufs is not None else 1
    else:
        ns = int(ns)
    has_blk = (window > 0)
    kb = k_blk if has_blk else k_cache
    vb = v_blk if has_blk else v_cache

    if out is None:
        out = torch.empty(M, Hq * D, dtype=torch.bfloat16, device=qh.device)

    n_partials = M * Hq * ns
    if ns > 1:
        b = bufs if bufs is not None else {}
        pm = b.get("pm")
        if pm is None or pm.shape[0] < n_partials:
            cap_rows = max(M, int(b.get("rows") or M))
            cap = cap_rows * Hq * ns
            pm = torch.empty(cap, dtype=torch.float32, device=qh.device)
            pl = torch.empty(cap, dtype=torch.float32, device=qh.device)
            pacc = torch.empty(cap, D, dtype=torch.float32, device=qh.device)
            if bufs is not None:
                b.update(pm=pm, pl=pl, pacc=pacc, rows=cap_rows)
        else:
            pl, pacc = b["pl"], b["pacc"]
        pm_v, pl_v, pacc_v = pm[:n_partials], pl[:n_partials], pacc[:n_partials]
    else:
        pm_v = pl_v = pacc_v = qh  # unused when NS == 1

    if rel_proj.ndim == 2:
        s_rp_h, s_rp_r, s_rp_e = 0, rel_proj.stride(0), rel_proj.stride(1)
    else:
        s_rp_h, s_rp_r, s_rp_e = rel_proj.stride(0), rel_proj.stride(1), rel_proj.stride(2)

    _rel_sink_rows_split[(M, Hq, ns)](
        qh, k_cache, v_cache, kb, vb, rel_h, rel_proj, sinks, pos, ctl, anc,
        pm_v, pl_v, pacc_v, out,
        qh.stride(0), qh.stride(1),
        k_cache.stride(0), k_cache.stride(1), v_cache.stride(0), v_cache.stride(1),
        kb.stride(0), kb.stride(1), vb.stride(0), vb.stride(1),
        rel_h.stride(0), rel_h.stride(1),
        s_rp_h, s_rp_r, s_rp_e,
        sinks.stride(0), sinks.stride(1),
        ctl.stride(0), anc.stride(0),
        float(D) ** -0.5,
        HQ=Hq, REP=rep, D=D, D_REL=d_rel, REL_EXTENT=int(rel_extent),
        WINDOW=int(window), HAS_BLK=has_blk, NA=int(anc.shape[1]),
        SPLIT=SPLIT_KV, NS=ns, BN=_ROWS_BN, BD=BD, BR=BR,
        num_warps=4,
    )
    if ns > 1:
        _rel_sink_rows_combine[(M, Hq)](
            pm_v, pl_v, pacc_v, sinks, out,
            sinks.stride(0), sinks.stride(1),
            HQ=Hq, D=D, NS=ns, BD=BD, num_warps=4,
        )
    return out


def rel_sink_attn_chunk(
    qh: torch.Tensor,
    k_vis: torch.Tensor,
    v_vis: torch.Tensor,
    rel_h: torch.Tensor,
    rel_proj: torch.Tensor,
    sinks: torch.Tensor,
    q_pos: torch.Tensor,
    kv_start: int = 0,
    window: int = 0,
    rel_extent: int = 1024,
) -> torch.Tensor:
    """Tiled Triton FlashAttention2 + RelPosBias + Dynamic Sink for chunk prefill."""
    M, Hq, D = qh.shape
    if M == 0:
        return torch.empty(0, Hq * D, dtype=qh.dtype, device=qh.device)
    assert HAVE_TRITON and qh.is_cuda, "rel_sink_attn_chunk requires CUDA + Triton"
    Hk, kv_len, _ = k_vis.shape
    rep = Hq // Hk
    BD = max(16, triton.next_power_of_2(D))
    rel_lg = torch.matmul(rel_h.transpose(0, 1), rel_proj.to(rel_h.dtype)).contiguous()  # [Hq, M, rel_extent]
    out = torch.empty(M, Hq * D, dtype=torch.bfloat16, device=qh.device)
    _rel_sink_chunk_kernel[(triton.cdiv(M, _CHUNK_BM), Hq)](
        qh, k_vis, v_vis, rel_lg, sinks, q_pos, out,
        qh.stride(0), qh.stride(1),
        k_vis.stride(0), k_vis.stride(1), v_vis.stride(0), v_vis.stride(1),
        rel_lg.stride(0), rel_lg.stride(1), rel_lg.stride(2),
        sinks.stride(0), sinks.stride(1),
        M, kv_len, int(kv_start),
        float(D) ** -0.5,
        HQ=Hq, REP=rep, D=D, REL_EXTENT=int(rel_extent), WINDOW=int(window),
        BM=_CHUNK_BM, BN=_CHUNK_BN, BD=BD,
        num_warps=4, num_stages=2,
    )
    return out


__all__ = [
    "SPLIT_KV",
    "class_of",
    "rel_sink_attn_chunk",
    "rel_sink_attn_reference",
    "rel_sink_attn_rows",
]
