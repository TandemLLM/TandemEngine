"""Model-neutral L2Clip + Low-Rank RelPos Bias + Dynamic Sink Attention reference & sm_121a Triton kernels.

Provides:
- `SPLIT_KV`, `class_of`: context split-K buckets so CUDA graphs never freeze cache length `L`.
- `rel_sink_attn_rows`: graph-safe, split-K deterministic attention for decode and tree verify (`M <= 64`),
  with GQA + multi-row Tensor-Core KV sharing that preserves bitwise `M=1 == M=K` row invariance.
- `rel_sink_attn_chunk`: 2-phase FlashAttention2-style tiled prefill (`BM=128, BN=64`, unmasked interior loops).
- `rel_sink_attn_reference`: exact PyTorch reference.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:  # noqa: BLE001
    HAVE_TRITON = False

SPLIT_KV = 512
_SWA_SPLIT_KV = 256
_SWA_NS = 6  # covers window=1024 + up to 96 block rows across 256-aligned buckets
_BLOCK_D = 128
_BLOCK_REL = 16
_ROWS_BN = 64
_LOG2E = 1.4426950408889634

# Reusable scratch for rel_lg [Hq, M, rel_extent] to avoid per-layer allocator churn.
_REL_LG_CACHE: dict[tuple, torch.Tensor] = {}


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
    def _rel_logits_rows_kernel(
        RH, RP, OUT,
        s_rh_m, s_rh_h,
        s_rp_h, s_rp_r, s_rp_e,
        s_out_m, s_out_h,
        M,
        D_REL: tl.constexpr, REL_EXTENT: tl.constexpr,
        BE: tl.constexpr, BR: tl.constexpr,
    ):
        """Row-invariant [M, Hq, D_REL] @ [Hq, D_REL, REL_EXTENT] -> [M, Hq, REL_EXTENT] bf16."""
        h = tl.program_id(0).to(tl.int64)
        eb = tl.program_id(1).to(tl.int64)
        e_offs = eb * BE + tl.arange(0, BE).to(tl.int64)
        e_mask = e_offs < REL_EXTENT
        r_offs = tl.arange(0, BR).to(tl.int64)
        r_mask = r_offs < D_REL

        rp = tl.load(
            RP + h * s_rp_h + r_offs[:, None] * s_rp_r + e_offs[None, :] * s_rp_e,
            mask=r_mask[:, None] & e_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        for m in range(0, M):
            rh = tl.load(
                RH + m * s_rh_m + h * s_rh_h + r_offs,
                mask=r_mask,
                other=0.0,
            ).to(tl.float32)
            lg = tl.sum(rh[:, None] * rp, axis=0).to(tl.bfloat16)
            tl.store(
                OUT + m * s_out_m + h * s_out_h + e_offs,
                lg,
                mask=e_mask,
            )

    @triton.jit
    def _rel_sink_rows_split_tc(
        Q, KC, VC, KB, VB, REL_LG, SNK, POS, CTL, ANC, PM, PL, PACC, OUT,
        s_qm, s_qh,
        s_kch, s_kcr, s_vch, s_vcr,
        s_kbh, s_kbr, s_vbh, s_vbr,
        s_lg_m, s_lg_h,
        s_sk_m, s_sk_h,
        s_ctl, s_anc,
        M,
        SCALE_L2,
        HQ: tl.constexpr, REP: tl.constexpr, D: tl.constexpr,
        REL_EXTENT: tl.constexpr, WINDOW: tl.constexpr, HAS_BLK: tl.constexpr,
        NA: tl.constexpr, SPLIT: tl.constexpr, NS: tl.constexpr,
        BM_Q: tl.constexpr, G: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
    ):
        """GQA + multi-row Tensor-Core split-K attention with bit-exact row invariance (M=1 == M=K)."""
        rg = tl.program_id(0).to(tl.int64)
        hk = tl.program_id(1).to(tl.int64)
        s = tl.program_id(2).to(tl.int64)

        r0 = rg * G
        q_slots = tl.arange(0, BM_Q).to(tl.int64)
        q_g = q_slots // REP
        q_rep = q_slots % REP
        q_valid = (q_slots < G * REP) & ((r0 + q_g) < M)
        r_idx = tl.minimum(r0 + q_g, M - 1)
        h_idx = hk * REP + q_rep

        d_offs = tl.arange(0, BD).to(tl.int64)
        d_mask = d_offs < D

        total_kv = tl.load(CTL + r_idx * s_ctl, mask=q_valid, other=0).to(tl.int64)
        L = tl.load(CTL + r0 * s_ctl + 1).to(tl.int64)
        q_pos = tl.load(POS + r_idx, mask=q_valid, other=0).to(tl.int64)

        if WINDOW > 0:
            kv_lo = tl.maximum(tl.zeros([BM_Q], dtype=tl.int64), total_kv - WINDOW)
            min_kv_lo = tl.min(tl.where(q_valid, kv_lo, 1 << 60), axis=0)
            if NS == 1:
                s_start = (min_kv_lo // BN) * BN
                row_lo = kv_lo
                row_hi = total_kv
            else:
                base = (min_kv_lo // SPLIT) * SPLIT
                s_start = base + s * SPLIT
                row_lo = tl.maximum(kv_lo, s_start)
                row_hi = tl.minimum(total_kv, s_start + SPLIT)
        else:
            s_start = s * SPLIT
            row_lo = tl.full([BM_Q], s_start, dtype=tl.int64)
            if NS == 1:
                row_hi = total_kv
            else:
                row_hi = tl.minimum(total_kv, s_start + SPLIT)

        max_hi = tl.max(tl.where(q_valid, row_hi, 0), axis=0)

        if s_start >= max_hi:
            if NS > 1:
                slot = (r_idx * HQ + h_idx) * NS + s
                tl.store(PM + slot, float("-inf"), mask=q_valid)
                tl.store(PL + slot, 0.0, mask=q_valid)
                tl.store(
                    PACC + slot[:, None] * D + d_offs[None, :],
                    tl.zeros([BM_Q, BD], dtype=tl.float32),
                    mask=q_valid[:, None] & d_mask[None, :],
                )
            else:
                tl.store(
                    OUT + r_idx[:, None] * (HQ * D) + h_idx[:, None] * D + d_offs[None, :],
                    tl.zeros([BM_Q, BD], dtype=tl.bfloat16),
                    mask=q_valid[:, None] & d_mask[None, :],
                )
            return

        q_mat = tl.load(
            Q + r_idx[:, None] * s_qm + h_idx[:, None] * s_qh + d_offs[None, :],
            mask=q_valid[:, None] & d_mask[None, :],
            other=0.0,
        )

        min_q_pos = tl.min(tl.where(q_valid, q_pos, 1 << 60), axis=0)

        m_i = tl.full([BM_Q], -1e38, dtype=tl.float32)
        l_i = tl.zeros([BM_Q], dtype=tl.float32)
        acc = tl.zeros([BM_Q, BD], dtype=tl.float32)

        offs_n0 = tl.arange(0, BN).to(tl.int64)
        LOG2E: tl.constexpr = 1.4426950408889634

        for n0 in range(s_start, max_hi, BN):
            offs_n = n0 + offs_n0
            in_range_n = offs_n < max_hi
            valid_tile = q_valid[:, None] & (offs_n[None, :] >= row_lo[:, None]) & (offs_n[None, :] < row_hi[:, None])
            is_blk_n = offs_n >= L

            # Determine whether this tile has any non-chain tree divergence.
            n_diff = 0
            if n0 + BN > L:
                d_idx_n = tl.where(is_blk_n, offs_n - L, 0)
                anc_slot = tl.load(
                    ANC + r_idx[:, None] * s_anc + tl.minimum(d_idx_n[None, :], NA - 1),
                    mask=valid_tile & is_blk_n[None, :],
                    other=offs_n[None, :],
                ).to(tl.int64)
                n_diff = tl.sum((valid_tile & is_blk_n[None, :] & (anc_slot != offs_n[None, :])).to(tl.int32))

            if n_diff == 0:
                # Unified shared-KV load + identical arithmetic for both past cache and chain block tiles
                # (guarantees identical FMA scheduling across M=1 and M=2..64).
                if n0 + BN <= L:
                    if HAS_BLK:
                        slot_c = offs_n % WINDOW
                    else:
                        slot_c = offs_n
                    k_t = tl.load(
                        KC + hk * s_kch + slot_c[None, :] * s_kcr + d_offs[:, None],
                        mask=in_range_n[None, :] & d_mask[:, None],
                        other=0.0,
                    )
                    v_tile = tl.load(
                        VC + hk * s_vch + slot_c[:, None] * s_vcr + d_offs[None, :],
                        mask=in_range_n[:, None] & d_mask[None, :],
                        other=0.0,
                    )
                elif HAS_BLK:
                    ring_c = offs_n % WINDOW
                    blk_c = tl.maximum(offs_n - L, 0)
                    k_c = tl.load(
                        KC + hk * s_kch + ring_c[None, :] * s_kcr + d_offs[:, None],
                        mask=(in_range_n & (~is_blk_n))[None, :] & d_mask[:, None],
                        other=0.0,
                    )
                    k_b = tl.load(
                        KB + hk * s_kbh + blk_c[None, :] * s_kbr + d_offs[:, None],
                        mask=(in_range_n & is_blk_n)[None, :] & d_mask[:, None],
                        other=0.0,
                    )
                    k_t = tl.where(is_blk_n[None, :], k_b, k_c)
                    v_c = tl.load(
                        VC + hk * s_vch + ring_c[:, None] * s_vcr + d_offs[None, :],
                        mask=(in_range_n & (~is_blk_n))[:, None] & d_mask[None, :],
                        other=0.0,
                    )
                    v_b = tl.load(
                        VB + hk * s_vbh + blk_c[:, None] * s_vbr + d_offs[None, :],
                        mask=(in_range_n & is_blk_n)[:, None] & d_mask[None, :],
                        other=0.0,
                    )
                    v_tile = tl.where(is_blk_n[:, None], v_b, v_c)
                else:
                    k_t = tl.load(
                        KC + hk * s_kch + offs_n[None, :] * s_kcr + d_offs[:, None],
                        mask=in_range_n[None, :] & d_mask[:, None],
                        other=0.0,
                    )
                    v_tile = tl.load(
                        VC + hk * s_vch + offs_n[:, None] * s_vcr + d_offs[None, :],
                        mask=in_range_n[:, None] & d_mask[None, :],
                        other=0.0,
                    )

                scores = tl.dot(q_mat, k_t).to(tl.float32) * SCALE_L2
                if min_q_pos - (n0 + BN - 1) < REL_EXTENT:
                    dist = tl.where(is_blk_n[None, :], total_kv[:, None] - 1 - offs_n[None, :], q_pos[:, None] - offs_n[None, :])
                    valid_rel = valid_tile & (dist >= 0) & (dist < REL_EXTENT)
                    d_clamped = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
                    bias = tl.load(
                        REL_LG + r_idx[:, None] * s_lg_m + h_idx[:, None] * s_lg_h + d_clamped,
                        mask=valid_rel,
                        other=0.0,
                    ).to(tl.float32)
                    scores = scores + tl.where(valid_rel, bias * LOG2E, 0.0)

                scores = tl.where(valid_tile, scores, float("-inf"))
                m_tile = tl.max(scores, axis=1)
                row_has = m_tile > -1e30
                m_new = tl.where(row_has, tl.maximum(m_i, m_tile), m_i)
                safe_m = tl.where(m_new > -1e30, m_new, 0.0)
                alpha = tl.where(row_has & (m_i > -1e30), tl.exp2(m_i - safe_m), tl.where(row_has, 0.0, 1.0))
                p = tl.where(valid_tile, tl.exp2(scores - safe_m[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile).to(tl.float32)
                m_i = m_new
            else:
                # Non-chain speculative tree: process each row's exact ancestor K/V with identical MMA shape.
                d_idx_n = tl.where(is_blk_n, offs_n - L, 0)
                for gi in range(G):
                    rr = r0 + gi
                    if rr < M:
                        slot_mask = q_valid & (q_g == gi)
                        rr_hi = tl.load(CTL + rr * s_ctl).to(tl.int64)
                        if NS > 1:
                            rr_hi = tl.minimum(rr_hi, s_start + SPLIT)
                        in_rr = offs_n < rr_hi
                        anc_g = tl.load(
                            ANC + rr * s_anc + tl.minimum(d_idx_n, NA - 1),
                            mask=in_rr & is_blk_n,
                            other=0,
                        ).to(tl.int64)
                        if HAS_BLK:
                            ring_g = offs_n % WINDOW
                            blk_g = tl.maximum(anc_g - L, 0)
                            k_c = tl.load(
                                KC + hk * s_kch + ring_g[None, :] * s_kcr + d_offs[:, None],
                                mask=(in_rr & (~is_blk_n))[None, :] & d_mask[:, None],
                                other=0.0,
                            )
                            k_b = tl.load(
                                KB + hk * s_kbh + blk_g[None, :] * s_kbr + d_offs[:, None],
                                mask=(in_rr & is_blk_n)[None, :] & d_mask[:, None],
                                other=0.0,
                            )
                            k_tg = tl.where(is_blk_n[None, :], k_b, k_c)
                            v_c = tl.load(
                                VC + hk * s_vch + ring_g[:, None] * s_vcr + d_offs[None, :],
                                mask=(in_rr & (~is_blk_n))[:, None] & d_mask[None, :],
                                other=0.0,
                            )
                            v_b = tl.load(
                                VB + hk * s_vbh + blk_g[:, None] * s_vbr + d_offs[None, :],
                                mask=(in_rr & is_blk_n)[:, None] & d_mask[None, :],
                                other=0.0,
                            )
                            v_tg = tl.where(is_blk_n[:, None], v_b, v_c)
                        else:
                            slot_g = tl.where(is_blk_n, anc_g, offs_n)
                            k_tg = tl.load(
                                KC + hk * s_kch + slot_g[None, :] * s_kcr + d_offs[:, None],
                                mask=in_rr[None, :] & d_mask[:, None],
                                other=0.0,
                            )
                            v_tg = tl.load(
                                VC + hk * s_vch + slot_g[:, None] * s_vcr + d_offs[None, :],
                                mask=in_rr[:, None] & d_mask[None, :],
                                other=0.0,
                            )

                        scores_g = tl.dot(q_mat, k_tg).to(tl.float32) * SCALE_L2
                        if min_q_pos - (n0 + BN - 1) < REL_EXTENT:
                            dist_g = tl.where(is_blk_n[None, :], total_kv[:, None] - 1 - offs_n[None, :], q_pos[:, None] - offs_n[None, :])
                            valid_g = valid_tile & slot_mask[:, None]
                            valid_rel_g = valid_g & (dist_g >= 0) & (dist_g < REL_EXTENT)
                            d_clamped_g = tl.minimum(tl.maximum(dist_g, 0), REL_EXTENT - 1)
                            bias_g = tl.load(
                                REL_LG + r_idx[:, None] * s_lg_m + h_idx[:, None] * s_lg_h + d_clamped_g,
                                mask=valid_rel_g,
                                other=0.0,
                            ).to(tl.float32)
                            scores_g = scores_g + tl.where(valid_rel_g, bias_g * LOG2E, 0.0)
                        else:
                            valid_g = valid_tile & slot_mask[:, None]
                        scores_g = tl.where(valid_g, scores_g, float("-inf"))
                        m_tile_g = tl.max(scores_g, axis=1)
                        row_has_g = m_tile_g > -1e30
                        m_new_g = tl.where(row_has_g, tl.maximum(m_i, m_tile_g), m_i)
                        safe_m_g = tl.where(m_new_g > -1e30, m_new_g, 0.0)
                        alpha_g = tl.where(row_has_g & (m_i > -1e30), tl.exp2(m_i - safe_m_g), tl.where(row_has_g, 0.0, 1.0))
                        p_g = tl.where(valid_g, tl.exp2(scores_g - safe_m_g[:, None]), 0.0)
                        l_new_g = l_i * alpha_g + tl.sum(p_g, axis=1)
                        acc_new_g = acc * alpha_g[:, None] + tl.dot(p_g.to(v_tg.dtype), v_tg).to(tl.float32)

                        m_i = tl.where(slot_mask, m_new_g, m_i)
                        l_i = tl.where(slot_mask, l_new_g, l_i)
                        acc = tl.where(slot_mask[:, None], acc_new_g, acc)

        if NS == 1:
            snk = tl.load(SNK + r_idx * s_sk_m + h_idx * s_sk_h, mask=q_valid, other=0.0).to(tl.float32) * LOG2E
            m_new = tl.maximum(m_i, snk)
            alpha = tl.where(m_i > -1e30, tl.exp2(m_i - m_new), 0.0)
            l_new = l_i * alpha + tl.exp2(snk - m_new)
            out_mat = (acc * (alpha / l_new)[:, None]).to(tl.bfloat16)
            tl.store(
                OUT + r_idx[:, None] * (HQ * D) + h_idx[:, None] * D + d_offs[None, :],
                out_mat,
                mask=q_valid[:, None] & d_mask[None, :],
            )
        else:
            slot = (r_idx * HQ + h_idx) * NS + s
            tl.store(PM + slot, m_i, mask=q_valid)
            tl.store(PL + slot, l_i, mask=q_valid)
            tl.store(
                PACC + slot[:, None] * D + d_offs[None, :],
                acc,
                mask=q_valid[:, None] & d_mask[None, :],
            )

    @triton.jit
    def _rel_sink_rows_multi_split_tc(
        Q, KC_PTRS, VC_PTRS, KB_PTRS, VB_PTRS, REL_LG, SNK,
        POS_PTRS, CTL_PTRS, ANC_PTRS, M_OFFS,
        PM, PL, PACC, OUT,
        s_qm, s_qh,
        s_kch, s_kcr, s_vch, s_vcr,
        s_kbh, s_kbr, s_vbh, s_vbr,
        s_lg_m, s_lg_h,
        s_sk_m, s_sk_h,
        s_ctl, s_anc,
        N_RG_LANE,
        SCALE_L2,
        HQ: tl.constexpr, REP: tl.constexpr, D: tl.constexpr,
        REL_EXTENT: tl.constexpr, WINDOW: tl.constexpr, HAS_BLK: tl.constexpr,
        NA: tl.constexpr, SPLIT: tl.constexpr, NS: tl.constexpr,
        BM_Q: tl.constexpr, G: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
    ):
        """Multi-lane batched GQA + Tensor-Core split-K attention (1 launch across all B lanes, bit-exact M=1==M=K)."""
        pid0 = tl.program_id(0).to(tl.int64)
        lane_id = pid0 // N_RG_LANE
        rg = pid0 % N_RG_LANE
        hk = tl.program_id(1).to(tl.int64)
        s = tl.program_id(2).to(tl.int64)

        m0_lane = tl.load(M_OFFS + lane_id).to(tl.int64)
        m1_lane = tl.load(M_OFFS + lane_id + 1).to(tl.int64)
        M = m1_lane - m0_lane
        r0 = rg * G
        if r0 >= M:
            return

        KC = tl.load(KC_PTRS + lane_id).to(tl.pointer_type(tl.bfloat16))
        VC = tl.load(VC_PTRS + lane_id).to(tl.pointer_type(tl.bfloat16))
        KB = tl.load(KB_PTRS + lane_id).to(tl.pointer_type(tl.bfloat16))
        VB = tl.load(VB_PTRS + lane_id).to(tl.pointer_type(tl.bfloat16))
        POS = tl.load(POS_PTRS + lane_id).to(tl.pointer_type(tl.int64))
        CTL = tl.load(CTL_PTRS + lane_id).to(tl.pointer_type(tl.int32))
        ANC = tl.load(ANC_PTRS + lane_id).to(tl.pointer_type(tl.int32))

        q_slots = tl.arange(0, BM_Q).to(tl.int64)
        q_g = q_slots // REP
        q_rep = q_slots % REP
        q_valid = (q_slots < G * REP) & ((r0 + q_g) < M)
        r_loc = tl.minimum(r0 + q_g, M - 1)
        r_glob = m0_lane + r_loc
        h_idx = hk * REP + q_rep

        d_offs = tl.arange(0, BD).to(tl.int64)
        d_mask = d_offs < D

        total_kv = tl.load(CTL + r_loc * s_ctl, mask=q_valid, other=0).to(tl.int64)
        L = tl.load(CTL + r0 * s_ctl + 1).to(tl.int64)
        q_pos = tl.load(POS + r_loc, mask=q_valid, other=0).to(tl.int64)

        if WINDOW > 0:
            kv_lo = tl.maximum(tl.zeros([BM_Q], dtype=tl.int64), total_kv - WINDOW)
            min_kv_lo = tl.min(tl.where(q_valid, kv_lo, 1 << 60), axis=0)
            if NS == 1:
                s_start = (min_kv_lo // BN) * BN
                row_lo = kv_lo
                row_hi = total_kv
            else:
                base = (min_kv_lo // SPLIT) * SPLIT
                s_start = base + s * SPLIT
                row_lo = tl.maximum(kv_lo, s_start)
                row_hi = tl.minimum(total_kv, s_start + SPLIT)
        else:
            s_start = s * SPLIT
            row_lo = tl.full([BM_Q], s_start, dtype=tl.int64)
            if NS == 1:
                row_hi = total_kv
            else:
                row_hi = tl.minimum(total_kv, s_start + SPLIT)

        max_hi = tl.max(tl.where(q_valid, row_hi, 0), axis=0)

        if s_start >= max_hi:
            if NS > 1:
                slot = (r_glob * HQ + h_idx) * NS + s
                tl.store(PM + slot, float("-inf"), mask=q_valid)
                tl.store(PL + slot, 0.0, mask=q_valid)
                tl.store(
                    PACC + slot[:, None] * D + d_offs[None, :],
                    tl.zeros([BM_Q, BD], dtype=tl.float32),
                    mask=q_valid[:, None] & d_mask[None, :],
                )
            else:
                tl.store(
                    OUT + r_glob[:, None] * (HQ * D) + h_idx[:, None] * D + d_offs[None, :],
                    tl.zeros([BM_Q, BD], dtype=tl.bfloat16),
                    mask=q_valid[:, None] & d_mask[None, :],
                )
            return

        q_mat = tl.load(
            Q + r_glob[:, None] * s_qm + h_idx[:, None] * s_qh + d_offs[None, :],
            mask=q_valid[:, None] & d_mask[None, :],
            other=0.0,
        )

        min_q_pos = tl.min(tl.where(q_valid, q_pos, 1 << 60), axis=0)

        m_i = tl.full([BM_Q], -1e38, dtype=tl.float32)
        l_i = tl.zeros([BM_Q], dtype=tl.float32)
        acc = tl.zeros([BM_Q, BD], dtype=tl.float32)

        offs_n0 = tl.arange(0, BN).to(tl.int64)
        LOG2E: tl.constexpr = 1.4426950408889634

        for n0 in range(s_start, max_hi, BN):
            offs_n = n0 + offs_n0
            in_range_n = offs_n < max_hi
            valid_tile = q_valid[:, None] & (offs_n[None, :] >= row_lo[:, None]) & (offs_n[None, :] < row_hi[:, None])
            is_blk_n = offs_n >= L

            n_diff = 0
            if n0 + BN > L:
                d_idx_n = tl.where(is_blk_n, offs_n - L, 0)
                anc_slot = tl.load(
                    ANC + r_loc[:, None] * s_anc + tl.minimum(d_idx_n[None, :], NA - 1),
                    mask=valid_tile & is_blk_n[None, :],
                    other=offs_n[None, :],
                ).to(tl.int64)
                n_diff = tl.sum((valid_tile & is_blk_n[None, :] & (anc_slot != offs_n[None, :])).to(tl.int32))

            if n_diff == 0:
                if n0 + BN <= L:
                    if HAS_BLK:
                        slot_c = offs_n % WINDOW
                    else:
                        slot_c = offs_n
                    k_t = tl.load(
                        KC + hk * s_kch + slot_c[None, :] * s_kcr + d_offs[:, None],
                        mask=in_range_n[None, :] & d_mask[:, None],
                        other=0.0,
                    )
                    v_tile = tl.load(
                        VC + hk * s_vch + slot_c[:, None] * s_vcr + d_offs[None, :],
                        mask=in_range_n[:, None] & d_mask[None, :],
                        other=0.0,
                    )
                elif HAS_BLK:
                    ring_c = offs_n % WINDOW
                    blk_c = tl.maximum(offs_n - L, 0)
                    k_c = tl.load(
                        KC + hk * s_kch + ring_c[None, :] * s_kcr + d_offs[:, None],
                        mask=(in_range_n & (~is_blk_n))[None, :] & d_mask[:, None],
                        other=0.0,
                    )
                    k_b = tl.load(
                        KB + hk * s_kbh + blk_c[None, :] * s_kbr + d_offs[:, None],
                        mask=(in_range_n & is_blk_n)[None, :] & d_mask[:, None],
                        other=0.0,
                    )
                    k_t = tl.where(is_blk_n[None, :], k_b, k_c)
                    v_c = tl.load(
                        VC + hk * s_vch + ring_c[:, None] * s_vcr + d_offs[None, :],
                        mask=(in_range_n & (~is_blk_n))[:, None] & d_mask[None, :],
                        other=0.0,
                    )
                    v_b = tl.load(
                        VB + hk * s_vbh + blk_c[:, None] * s_vbr + d_offs[None, :],
                        mask=(in_range_n & is_blk_n)[:, None] & d_mask[None, :],
                        other=0.0,
                    )
                    v_tile = tl.where(is_blk_n[:, None], v_b, v_c)
                else:
                    k_t = tl.load(
                        KC + hk * s_kch + offs_n[None, :] * s_kcr + d_offs[:, None],
                        mask=in_range_n[None, :] & d_mask[:, None],
                        other=0.0,
                    )
                    v_tile = tl.load(
                        VC + hk * s_vch + offs_n[:, None] * s_vcr + d_offs[None, :],
                        mask=in_range_n[:, None] & d_mask[None, :],
                        other=0.0,
                    )

                scores = tl.dot(q_mat, k_t).to(tl.float32) * SCALE_L2
                if min_q_pos - (n0 + BN - 1) < REL_EXTENT:
                    dist = tl.where(is_blk_n[None, :], total_kv[:, None] - 1 - offs_n[None, :], q_pos[:, None] - offs_n[None, :])
                    valid_rel = valid_tile & (dist >= 0) & (dist < REL_EXTENT)
                    d_clamped = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
                    bias = tl.load(
                        REL_LG + r_glob[:, None] * s_lg_m + h_idx[:, None] * s_lg_h + d_clamped,
                        mask=valid_rel,
                        other=0.0,
                    ).to(tl.float32)
                    scores = scores + tl.where(valid_rel, bias * LOG2E, 0.0)

                scores = tl.where(valid_tile, scores, float("-inf"))
                m_tile = tl.max(scores, axis=1)
                row_has = m_tile > -1e30
                m_new = tl.where(row_has, tl.maximum(m_i, m_tile), m_i)
                safe_m = tl.where(m_new > -1e30, m_new, 0.0)
                alpha = tl.where(row_has & (m_i > -1e30), tl.exp2(m_i - safe_m), tl.where(row_has, 0.0, 1.0))
                p = tl.where(valid_tile, tl.exp2(scores - safe_m[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile).to(tl.float32)
                m_i = m_new
            else:
                d_idx_n = tl.where(is_blk_n, offs_n - L, 0)
                for gi in range(G):
                    rr = r0 + gi
                    if rr < M:
                        slot_mask = q_valid & (q_g == gi)
                        rr_hi = tl.load(CTL + rr * s_ctl).to(tl.int64)
                        if NS > 1:
                            rr_hi = tl.minimum(rr_hi, s_start + SPLIT)
                        in_rr = offs_n < rr_hi
                        anc_g = tl.load(
                            ANC + rr * s_anc + tl.minimum(d_idx_n, NA - 1),
                            mask=in_rr & is_blk_n,
                            other=0,
                        ).to(tl.int64)
                        if HAS_BLK:
                            ring_g = offs_n % WINDOW
                            blk_g = tl.maximum(anc_g - L, 0)
                            k_c = tl.load(
                                KC + hk * s_kch + ring_g[None, :] * s_kcr + d_offs[:, None],
                                mask=(in_rr & (~is_blk_n))[None, :] & d_mask[:, None],
                                other=0.0,
                            )
                            k_b = tl.load(
                                KB + hk * s_kbh + blk_g[None, :] * s_kbr + d_offs[:, None],
                                mask=(in_rr & is_blk_n)[None, :] & d_mask[:, None],
                                other=0.0,
                            )
                            k_tg = tl.where(is_blk_n[None, :], k_b, k_c)
                            v_c = tl.load(
                                VC + hk * s_vch + ring_g[:, None] * s_vcr + d_offs[None, :],
                                mask=(in_rr & (~is_blk_n))[:, None] & d_mask[None, :],
                                other=0.0,
                            )
                            v_b = tl.load(
                                VB + hk * s_vbh + blk_g[:, None] * s_vbr + d_offs[None, :],
                                mask=(in_rr & is_blk_n)[:, None] & d_mask[None, :],
                                other=0.0,
                            )
                            v_tg = tl.where(is_blk_n[:, None], v_b, v_c)
                        else:
                            slot_g = tl.where(is_blk_n, anc_g, offs_n)
                            k_tg = tl.load(
                                KC + hk * s_kch + slot_g[None, :] * s_kcr + d_offs[:, None],
                                mask=in_rr[None, :] & d_mask[:, None],
                                other=0.0,
                            )
                            v_tg = tl.load(
                                VC + hk * s_vch + slot_g[:, None] * s_vcr + d_offs[None, :],
                                mask=in_rr[:, None] & d_mask[None, :],
                                other=0.0,
                            )

                        scores_g = tl.dot(q_mat, k_tg).to(tl.float32) * SCALE_L2
                        if min_q_pos - (n0 + BN - 1) < REL_EXTENT:
                            dist_g = tl.where(is_blk_n[None, :], total_kv[:, None] - 1 - offs_n[None, :], q_pos[:, None] - offs_n[None, :])
                            valid_g = valid_tile & slot_mask[:, None]
                            valid_rel_g = valid_g & (dist_g >= 0) & (dist_g < REL_EXTENT)
                            d_clamped_g = tl.minimum(tl.maximum(dist_g, 0), REL_EXTENT - 1)
                            bias_g = tl.load(
                                REL_LG + r_glob[:, None] * s_lg_m + h_idx[:, None] * s_lg_h + d_clamped_g,
                                mask=valid_rel_g,
                                other=0.0,
                            ).to(tl.float32)
                            scores_g = scores_g + tl.where(valid_rel_g, bias_g * LOG2E, 0.0)
                        else:
                            valid_g = valid_tile & slot_mask[:, None]
                        scores_g = tl.where(valid_g, scores_g, float("-inf"))
                        m_tile_g = tl.max(scores_g, axis=1)
                        row_has_g = m_tile_g > -1e30
                        m_new_g = tl.where(row_has_g, tl.maximum(m_i, m_tile_g), m_i)
                        safe_m_g = tl.where(m_new_g > -1e30, m_new_g, 0.0)
                        alpha_g = tl.where(row_has_g & (m_i > -1e30), tl.exp2(m_i - safe_m_g), tl.where(row_has_g, 0.0, 1.0))
                        p_g = tl.where(valid_g, tl.exp2(scores_g - safe_m_g[:, None]), 0.0)
                        l_new_g = l_i * alpha_g + tl.sum(p_g, axis=1)
                        acc_new_g = acc * alpha_g[:, None] + tl.dot(p_g.to(v_tg.dtype), v_tg).to(tl.float32)

                        m_i = tl.where(slot_mask, m_new_g, m_i)
                        l_i = tl.where(slot_mask, l_new_g, l_i)
                        acc = tl.where(slot_mask[:, None], acc_new_g, acc)

        if NS == 1:
            snk = tl.load(SNK + r_glob * s_sk_m + h_idx * s_sk_h, mask=q_valid, other=0.0).to(tl.float32) * LOG2E
            m_new = tl.maximum(m_i, snk)
            alpha = tl.where(m_i > -1e30, tl.exp2(m_i - m_new), 0.0)
            l_new = l_i * alpha + tl.exp2(snk - m_new)
            out_mat = (acc * (alpha / l_new)[:, None]).to(tl.bfloat16)
            tl.store(
                OUT + r_glob[:, None] * (HQ * D) + h_idx[:, None] * D + d_offs[None, :],
                out_mat,
                mask=q_valid[:, None] & d_mask[None, :],
            )
        else:
            slot = (r_glob * HQ + h_idx) * NS + s
            tl.store(PM + slot, m_i, mask=q_valid)
            tl.store(PL + slot, l_i, mask=q_valid)
            tl.store(
                PACC + slot[:, None] * D + d_offs[None, :],
                acc,
                mask=q_valid[:, None] & d_mask[None, :],
            )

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
        LOG2E: tl.constexpr = 1.4426950408889634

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
                    a1 = tl.exp2(m_tot - m_new)
                    a2 = tl.exp2(m_s - m_new)
                    m_tot = m_new
                    l_tot = l_tot * a1 + l_s * a2
                    acc = acc * a1 + o_s * a2

        snk = tl.load(SNK + r * s_sk_m + h * s_sk_h).to(tl.float32) * LOG2E
        if have == 0:
            out_vec = tl.zeros([BD], dtype=tl.bfloat16)
        else:
            m_new = tl.maximum(m_tot, snk)
            alpha = tl.exp2(m_tot - m_new)
            l_new = l_tot * alpha + tl.exp2(snk - m_new)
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
        SCALE_L2,
        HQ: tl.constexpr, REP: tl.constexpr, D: tl.constexpr,
        REL_EXTENT: tl.constexpr, WINDOW: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
    ):
        """Multi-phase FlashAttention2 + RelPosBias + Dynamic Sink prefill kernel.

        Grid is (Hq, cdiv(M, BM)) so sibling GQA heads sharing a KV head execute simultaneously
        and hit the same K/V cache lines in L2.
        - Global (WINDOW == 0): Phase 1 runs unmasked, bias-free exp2 FlashAttention over all past tiles
          with dist >= REL_EXTENT; Phase 2 handles the remaining <= 1024 + BM causal/rel-bias tiles.
        - SWA (WINDOW > 0): Splits [j_lo, j_hi) into left boundary, unmasked full-rel interior, and right boundary.
        """
        h = tl.program_id(0).to(tl.int64)
        bm = tl.program_id(1).to(tl.int64)
        hk = h // REP
        m0 = bm * BM
        offs_m = m0 + tl.arange(0, BM).to(tl.int64)
        mask_m = offs_m < M
        d_offs = tl.arange(0, BD).to(tl.int64)
        d_mask = d_offs < D
        FULL_D: tl.constexpr = (D == BD)
        LOG2E: tl.constexpr = 1.4426950408889634

        q_pos = tl.load(QPOS + offs_m, mask=mask_m, other=-1).to(tl.int64)
        q_blk = tl.load(
            Q + offs_m[:, None] * s_qm + h * s_qh + d_offs[None, :],
            mask=mask_m[:, None] if FULL_D else (mask_m[:, None] & d_mask[None, :]),
            other=0.0,
        )

        max_qp = tl.max(tl.where(mask_m, q_pos, -1), axis=0)
        min_qp = tl.min(tl.where(mask_m, q_pos, 1 << 60), axis=0)
        j_hi = tl.minimum(KV_LEN, (max_qp - KV_START + 1).to(tl.int32))
        j_lo = tl.maximum(0, (min_qp - KV_START - WINDOW + 1).to(tl.int32)) if WINDOW > 0 else 0

        m_i = tl.full([BM], -1e38, dtype=tl.float32)
        l_i = tl.zeros([BM], dtype=tl.float32)
        acc = tl.zeros([BM, BD], dtype=tl.float32)

        offs_n0 = tl.arange(0, BN).to(tl.int64)
        k_base = KC + hk * s_kch + d_offs[:, None]
        v_base = VC + hk * s_vch + d_offs[None, :]
        rel_base = REL_LG + h * s_lg_h + offs_m[:, None] * s_lg_m

        if WINDOW == 0:
            # Global Phase 1: unmasked, bias-free FlashAttention2 loop over all tiles with dist >= REL_EXTENT.
            fast_lim = tl.minimum(j_hi, (min_qp - KV_START - REL_EXTENT + 1).to(tl.int32))
            n_fast = tl.maximum(0, (fast_lim - j_lo) // BN)
            j_fast_end = j_lo + n_fast * BN
            for j0 in range(j_lo, j_fast_end, BN):
                offs_n = j0 + offs_n0
                if FULL_D:
                    k_blk = tl.load(k_base + offs_n[None, :] * s_kcr)
                else:
                    k_blk = tl.load(k_base + offs_n[None, :] * s_kcr, mask=d_mask[:, None], other=0.0)
                scores = tl.dot(q_blk, k_blk).to(tl.float32) * SCALE_L2
                m_tile = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, m_tile)
                alpha = tl.exp2(m_i - m_new)
                p = tl.exp2(scores - m_new[:, None])
                if FULL_D:
                    v_blk = tl.load(v_base + offs_n[:, None] * s_vcr)
                else:
                    v_blk = tl.load(v_base + offs_n[:, None] * s_vcr, mask=d_mask[None, :], other=0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(v_blk.dtype), v_blk).to(tl.float32)
                m_i = m_new

            # Global Phase 2: causal + rel_bias tail tiles.
            for j0 in range(j_fast_end, j_hi, BN):
                offs_n = j0 + offs_n0
                valid_n = offs_n < j_hi
                kv_pos = KV_START + offs_n

                k_blk = tl.load(
                    k_base + offs_n[None, :] * s_kcr,
                    mask=valid_n[None, :] if FULL_D else (valid_n[None, :] & d_mask[:, None]),
                    other=0.0,
                )
                scores = tl.dot(q_blk, k_blk).to(tl.float32) * SCALE_L2
                dist = q_pos[:, None] - kv_pos[None, :]
                causal = (dist >= 0) & valid_n[None, :]

                tile_min_dist = min_qp - (KV_START + j0 + BN - 1)
                if tile_min_dist < REL_EXTENT:
                    valid_rel = causal & (dist < REL_EXTENT)
                    d_clamped = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
                    bias = tl.load(rel_base + d_clamped * s_lg_e, mask=mask_m[:, None] & valid_rel, other=0.0).to(tl.float32)
                    scores = scores + tl.where(valid_rel, bias * LOG2E, 0.0)

                scores = tl.where(causal, scores, float("-inf"))
                m_tile = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, m_tile)
                safe_m = tl.where(m_new > -1e30, m_new, 0.0)
                alpha = tl.where(m_i > -1e30, tl.exp2(m_i - safe_m), 0.0)
                p = tl.where(causal, tl.exp2(scores - safe_m[:, None]), 0.0)

                v_blk = tl.load(
                    v_base + offs_n[:, None] * s_vcr,
                    mask=valid_n[:, None] if FULL_D else (valid_n[:, None] & d_mask[None, :]),
                    other=0.0,
                )
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(v_blk.dtype), v_blk).to(tl.float32)
                m_i = tl.where(m_new > -1e30, m_new, -1e38)
        else:
            # SWA: split into [j_lo, j_in0) masked, [j_in0, j_in1) unmasked full-rel, [j_in1, j_hi) masked.
            req_in0 = tl.maximum(j_lo, (max_qp - KV_START - WINDOW + 1).to(tl.int32))
            # Align j_in0 up to j_lo + k * BN
            n_left = tl.maximum(0, (req_in0 - j_lo + BN - 1) // BN)
            j_in0 = tl.minimum(j_hi, j_lo + n_left * BN)
            req_in1 = tl.minimum(j_hi, (min_qp - KV_START + 1).to(tl.int32))
            n_mid = tl.maximum(0, (req_in1 - j_in0) // BN) if (WINDOW <= REL_EXTENT) else 0
            j_in1 = j_in0 + n_mid * BN

            # Left boundary tiles (window edge)
            for j0 in range(j_lo, j_in0, BN):
                offs_n = j0 + offs_n0
                valid_n = offs_n < j_hi
                kv_pos = KV_START + offs_n
                k_blk = tl.load(
                    k_base + offs_n[None, :] * s_kcr,
                    mask=valid_n[None, :] if FULL_D else (valid_n[None, :] & d_mask[:, None]),
                    other=0.0,
                )
                scores = tl.dot(q_blk, k_blk).to(tl.float32) * SCALE_L2
                dist = q_pos[:, None] - kv_pos[None, :]
                causal = (dist >= 0) & (dist < WINDOW) & valid_n[None, :]
                valid_rel = causal & (dist < REL_EXTENT)
                d_clamped = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
                bias = tl.load(rel_base + d_clamped * s_lg_e, mask=mask_m[:, None] & valid_rel, other=0.0).to(tl.float32)
                scores = tl.where(causal, scores + tl.where(valid_rel, bias * LOG2E, 0.0), float("-inf"))
                m_tile = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, m_tile)
                safe_m = tl.where(m_new > -1e30, m_new, 0.0)
                alpha = tl.where(m_i > -1e30, tl.exp2(m_i - safe_m), 0.0)
                p = tl.where(causal, tl.exp2(scores - safe_m[:, None]), 0.0)
                v_blk = tl.load(
                    v_base + offs_n[:, None] * s_vcr,
                    mask=valid_n[:, None] if FULL_D else (valid_n[:, None] & d_mask[None, :]),
                    other=0.0,
                )
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(v_blk.dtype), v_blk).to(tl.float32)
                m_i = tl.where(m_new > -1e30, m_new, -1e38)

            # Interior SWA tiles: 100% causal, 100% in-window, 100% valid rel_bias!
            for j0 in range(j_in0, j_in1, BN):
                offs_n = j0 + offs_n0
                kv_pos = KV_START + offs_n
                if FULL_D:
                    k_blk = tl.load(k_base + offs_n[None, :] * s_kcr)
                else:
                    k_blk = tl.load(k_base + offs_n[None, :] * s_kcr, mask=d_mask[:, None], other=0.0)
                scores = tl.dot(q_blk, k_blk).to(tl.float32) * SCALE_L2
                dist = q_pos[:, None] - kv_pos[None, :]
                bias = tl.load(rel_base + dist * s_lg_e, mask=mask_m[:, None], other=0.0).to(tl.float32)
                scores = scores + bias * LOG2E
                m_tile = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, m_tile)
                alpha = tl.exp2(m_i - m_new)
                p = tl.exp2(scores - m_new[:, None])
                if FULL_D:
                    v_blk = tl.load(v_base + offs_n[:, None] * s_vcr)
                else:
                    v_blk = tl.load(v_base + offs_n[:, None] * s_vcr, mask=d_mask[None, :], other=0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(v_blk.dtype), v_blk).to(tl.float32)
                m_i = m_new

            # Right boundary tiles (causal diagonal)
            for j0 in range(j_in1, j_hi, BN):
                offs_n = j0 + offs_n0
                valid_n = offs_n < j_hi
                kv_pos = KV_START + offs_n
                k_blk = tl.load(
                    k_base + offs_n[None, :] * s_kcr,
                    mask=valid_n[None, :] if FULL_D else (valid_n[None, :] & d_mask[:, None]),
                    other=0.0,
                )
                scores = tl.dot(q_blk, k_blk).to(tl.float32) * SCALE_L2
                dist = q_pos[:, None] - kv_pos[None, :]
                causal = (dist >= 0) & (dist < WINDOW) & valid_n[None, :]
                valid_rel = causal & (dist < REL_EXTENT)
                d_clamped = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
                bias = tl.load(rel_base + d_clamped * s_lg_e, mask=mask_m[:, None] & valid_rel, other=0.0).to(tl.float32)
                scores = tl.where(causal, scores + tl.where(valid_rel, bias * LOG2E, 0.0), float("-inf"))
                m_tile = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, m_tile)
                safe_m = tl.where(m_new > -1e30, m_new, 0.0)
                alpha = tl.where(m_i > -1e30, tl.exp2(m_i - safe_m), 0.0)
                p = tl.where(causal, tl.exp2(scores - safe_m[:, None]), 0.0)
                v_blk = tl.load(
                    v_base + offs_n[:, None] * s_vcr,
                    mask=valid_n[:, None] if FULL_D else (valid_n[:, None] & d_mask[None, :]),
                    other=0.0,
                )
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(v_blk.dtype), v_blk).to(tl.float32)
                m_i = tl.where(m_new > -1e30, m_new, -1e38)

        snk = tl.load(SNK + offs_m * s_sk_m + h * s_sk_h, mask=mask_m, other=0.0).to(tl.float32) * LOG2E
        m_new = tl.maximum(m_i, snk)
        alpha = tl.where(m_i > -1e30, tl.exp2(m_i - m_new), 0.0)
        l_new = l_i * alpha + tl.exp2(snk - m_new)
        out_blk = (acc * (alpha / l_new)[:, None]).to(tl.bfloat16)
        tl.store(
            OUT + offs_m[:, None] * (HQ * D) + h * D + d_offs[None, :],
            out_blk,
            mask=mask_m[:, None] if FULL_D else (mask_m[:, None] & d_mask[None, :]),
        )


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
    """Graph-safe, split-K deterministic attention for decode & verify (`M <= 64`)."""
    M, Hq, D = qh.shape
    if M == 0:
        return torch.empty(0, Hq * D, dtype=qh.dtype, device=qh.device)
    assert HAVE_TRITON and qh.is_cuda, "rel_sink_attn_rows requires CUDA + Triton"
    Hk = k_cache.shape[0]
    rep = Hq // Hk
    d_rel = rel_h.shape[-1]
    rel_extent = int(rel_extent)
    BD = max(16, triton.next_power_of_2(D))
    BR = max(16, triton.next_power_of_2(d_rel))

    if window > 0:
        if bufs is not None and int(window) >= _SWA_SPLIT_KV:
            split_kv = _SWA_SPLIT_KV
            ns = _SWA_NS
        else:
            split_kv = int(window) + 96
            ns = 1
    else:
        split_kv = SPLIT_KV
        ns = int(ns)

    has_blk = (window > 0)
    kb = k_blk if has_blk else k_cache
    vb = v_blk if has_blk else v_cache

    if out is None:
        out = torch.empty(M, Hq * D, dtype=torch.bfloat16, device=qh.device)

    if rel_proj.ndim == 2:
        s_rp_h, s_rp_r, s_rp_e = 0, rel_proj.stride(0), rel_proj.stride(1)
    else:
        s_rp_h, s_rp_r, s_rp_e = rel_proj.stride(0), rel_proj.stride(1), rel_proj.stride(2)

    rel_lg = torch.empty((M, Hq, rel_extent), dtype=torch.bfloat16, device=qh.device)
    used_tc_rel = False
    if d_rel == 16 and M <= 96 and rel_h.dtype == torch.bfloat16:
        from tools.k_sm121_mma import is_sm12x_cuda, rel_logits_rows_tc_cuda
        if is_sm12x_cuda(qh.device):
            rel_logits_rows_tc_cuda(rel_h, rel_proj, out=rel_lg)
            used_tc_rel = True
    if not used_tc_rel:
        BE = 64
        _rel_logits_rows_kernel[(Hq, triton.cdiv(rel_extent, BE))](
            rel_h, rel_proj, rel_lg,
            rel_h.stride(0), rel_h.stride(1),
            s_rp_h, s_rp_r, s_rp_e,
            rel_lg.stride(0), rel_lg.stride(1),
            M,
            D_REL=d_rel, REL_EXTENT=rel_extent,
            BE=BE, BR=BR,
            num_warps=2,
        )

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
        pm_v = pl_v = pacc_v = qh

    BM_Q = max(32, triton.next_power_of_2(rep))
    G = max(1, BM_Q // rep)
    n_rg = triton.cdiv(M, G)

    _rel_sink_rows_split_tc[(n_rg, Hk, ns)](
        qh, k_cache, v_cache, kb, vb, rel_lg, sinks, pos, ctl, anc,
        pm_v, pl_v, pacc_v, out,
        qh.stride(0), qh.stride(1),
        k_cache.stride(0), k_cache.stride(1), v_cache.stride(0), v_cache.stride(1),
        kb.stride(0), kb.stride(1), vb.stride(0), vb.stride(1),
        rel_lg.stride(0), rel_lg.stride(1),
        sinks.stride(0), sinks.stride(1),
        ctl.stride(0), anc.stride(0),
        M,
        (float(D) ** -0.5) * _LOG2E,
        HQ=Hq, REP=rep, D=D, REL_EXTENT=rel_extent,
        WINDOW=int(window), HAS_BLK=has_blk, NA=int(anc.shape[1]),
        SPLIT=split_kv, NS=ns, BM_Q=BM_Q, G=G, BN=_ROWS_BN, BD=BD,
        num_warps=4, num_stages=2,
    )
    if ns > 1:
        _rel_sink_rows_combine[(M, Hq)](
            pm_v, pl_v, pacc_v, sinks, out,
            sinks.stride(0), sinks.stride(1),
            HQ=Hq, D=D, NS=ns, BD=BD, num_warps=4,
        )
    return out


_MULTI_ATTN_WS: dict[tuple, dict[str, torch.Tensor]] = {}


def rel_sink_attn_rows_multi(
    qh: torch.Tensor,
    rel_h: torch.Tensor,
    rel_proj: torch.Tensor,
    sinks: torch.Tensor,
    kc_ptrs: torch.Tensor,
    vc_ptrs: torch.Tensor,
    kb_ptrs: torch.Tensor,
    vb_ptrs: torch.Tensor,
    pos_ptrs: torch.Tensor,
    ctl_ptrs: torch.Tensor,
    anc_ptrs: torch.Tensor,
    m_offs: torch.Tensor,
    B: int,
    max_m_lane: int,
    Hk: int,
    s_kch: int, s_kcr: int, s_vch: int, s_vcr: int,
    s_kbh: int, s_kbr: int, s_vbh: int, s_vbr: int,
    s_ctl: int, s_anc: int, na: int,
    ns: int,
    window: int = 0,
    rel_extent: int = 1024,
    s_kch_ptrs: torch.Tensor | None = None,
) -> torch.Tensor:
    """1-launch multi-lane batched GQA split-K attention across all B lanes (graph-safe, bit-exact M=1==M=K)."""
    M_tot, Hq, D = qh.shape
    if M_tot == 0:
        return torch.empty(0, Hq * D, dtype=qh.dtype, device=qh.device)
    rep = Hq // Hk
    d_rel = rel_h.shape[-1]
    rel_extent = int(rel_extent)
    BD = max(16, triton.next_power_of_2(D))
    BR = max(16, triton.next_power_of_2(d_rel))

    if window > 0:
        if B == 1 and int(window) >= 256:
            split_kv = int(os.environ.get("QWEN38_SWA_SPLIT_B1", "128"))
            ns = ((int(window) + 96 + split_kv - 1) // split_kv) + 1
        elif B == 2 and int(window) >= 256:
            split_kv = int(os.environ.get("QWEN38_SWA_SPLIT_B2", "256"))
            ns = ((int(window) + 96 + split_kv - 1) // split_kv) + 1
        elif B <= 4 and int(window) >= 512:
            split_kv = int(os.environ.get("QWEN38_SWA_SPLIT_B4", "384"))
            ns = ((int(window) + 96 + split_kv - 1) // split_kv) + 1
        else:
            sb8 = int(os.environ.get("QWEN38_SWA_SPLIT_B8", "0"))
            if sb8 > 0 and sb8 < int(window):
                split_kv = sb8
                ns = ((int(window) + 96 + split_kv - 1) // split_kv) + 1
            else:
                split_kv = int(window) + 96
                ns = 1
    else:
        split_kv = SPLIT_KV
        ns = int(ns)

    has_blk = (window > 0)
    out = torch.empty(M_tot, Hq * D, dtype=torch.bfloat16, device=qh.device)
    rel_lg = torch.empty((M_tot, Hq, rel_extent), dtype=torch.bfloat16, device=qh.device)
    if d_rel == 16 and M_tot <= 96 and rel_h.dtype == torch.bfloat16:
        from tools.k_sm121_mma import rel_logits_rows_tc_cuda
        rel_logits_rows_tc_cuda(rel_h, rel_proj, out=rel_lg)
    else:
        if rel_proj.ndim == 2:
            s_rp_h, s_rp_r, s_rp_e = 0, rel_proj.stride(0), rel_proj.stride(1)
        else:
            s_rp_h, s_rp_r, s_rp_e = rel_proj.stride(0), rel_proj.stride(1), rel_proj.stride(2)
        BE = 64
        _rel_logits_rows_kernel[(Hq, triton.cdiv(rel_extent, BE))](
            rel_h, rel_proj, rel_lg,
            rel_h.stride(0), rel_h.stride(1),
            s_rp_h, s_rp_r, s_rp_e,
            rel_lg.stride(0), rel_lg.stride(1),
            M_tot,
            D_REL=d_rel, REL_EXTENT=rel_extent,
            BE=BE, BR=BR,
            num_warps=2,
        )

    n_partials = M_tot * Hq * ns
    if ns > 1:
        ws_key = (qh.device, Hq, D, ns)
        b = _MULTI_ATTN_WS.get(ws_key)
        if b is None or b["pm"].shape[0] < n_partials:
            cap_rows = max(96, M_tot)
            cap = cap_rows * Hq * ns
            b = _MULTI_ATTN_WS[ws_key] = {
                "pm": torch.empty(cap, dtype=torch.float32, device=qh.device),
                "pl": torch.empty(cap, dtype=torch.float32, device=qh.device),
                "pacc": torch.empty(cap, D, dtype=torch.float32, device=qh.device),
            }
        pm_v, pl_v, pacc_v = b["pm"][:n_partials], b["pl"][:n_partials], b["pacc"][:n_partials]
    else:
        pm_v = pl_v = pacc_v = qh

    if D == 128 and rep in (3, 16) and qh.dtype == torch.bfloat16:
        from tools.k_sm121_mma import is_sm12x_cuda, rel_sink_attn_rows_multi_sm121_cuda
        if is_sm12x_cuda(qh.device):
            return rel_sink_attn_rows_multi_sm121_cuda(
                qh, kc_ptrs, vc_ptrs, kb_ptrs, vb_ptrs, rel_lg, sinks,
                pos_ptrs, ctl_ptrs, anc_ptrs, m_offs,
                pm_v, pl_v, pacc_v, out,
                B, max_m_lane, Hk,
                s_kch, s_kcr, s_vch, s_vcr,
                s_kbh, s_kbr, s_vbh, s_vbr,
                s_ctl, s_anc, int(na),
                int(window), has_blk, rel_extent,
                split_kv, ns, (float(D) ** -0.5) * _LOG2E,
                s_kch_ptrs=s_kch_ptrs,
            )

    BM_Q = max(32, triton.next_power_of_2(rep))
    G = max(1, BM_Q // rep)
    n_rg_lane = triton.cdiv(max_m_lane, G)

    _rel_sink_rows_multi_split_tc[(B * n_rg_lane, Hk, ns)](
        qh, kc_ptrs, vc_ptrs, kb_ptrs, vb_ptrs, rel_lg, sinks,
        pos_ptrs, ctl_ptrs, anc_ptrs, m_offs,
        pm_v, pl_v, pacc_v, out,
        qh.stride(0), qh.stride(1),
        s_kch, s_kcr, s_vch, s_vcr,
        s_kbh, s_kbr, s_vbh, s_vbr,
        rel_lg.stride(0), rel_lg.stride(1),
        sinks.stride(0), sinks.stride(1),
        s_ctl, s_anc,
        n_rg_lane,
        (float(D) ** -0.5) * _LOG2E,
        HQ=Hq, REP=rep, D=D, REL_EXTENT=rel_extent,
        WINDOW=int(window), HAS_BLK=has_blk, NA=int(na),
        SPLIT=split_kv, NS=ns, BM_Q=BM_Q, G=G, BN=_ROWS_BN, BD=BD,
        num_warps=4, num_stages=2,
    )
    if ns > 1:
        _rel_sink_rows_combine[(M_tot, Hq)](
            pm_v, pl_v, pacc_v, sinks, out,
            sinks.stride(0), sinks.stride(1),
            HQ=Hq, D=D, NS=ns, BD=BD, num_warps=4,
        )
    return out


_FI_PREFIX_WS: dict[torch.device, list] = {}


def _run_fi_global_prefix(
    qh: torch.Tensor, k_pre: torch.Tensor, v_pre: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy FlashInfer FA2 (HND layout, causal=False, return_lse=True) with cached plan across all global layers."""
    import flashinfer

    M, Hq, D = qh.shape
    Hk, L_pre, _ = k_pre.shape
    dev = qh.device
    entry = _FI_PREFIX_WS.get(dev)
    if entry is None:
        ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
        wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws, kv_layout="HND", backend="fa2")
        entry = _FI_PREFIX_WS[dev] = [ws, wrapper, None]
    _, wrapper, last_key = entry
    plan_key = (M, L_pre, Hq, Hk, D, qh.dtype, k_pre.dtype)
    if last_key != plan_key:
        qo_indptr = torch.tensor([0, M], dtype=torch.int32)
        kv_indptr = torch.tensor([0, L_pre], dtype=torch.int32)
        wrapper.plan(
            qo_indptr, kv_indptr, Hq, Hk, D,
            causal=False, q_data_type=qh.dtype, kv_data_type=k_pre.dtype,
        )
        entry[2] = plan_key
    return wrapper.run(qh, k_pre, v_pre, return_lse=True)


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
    q_start: int | None = None,
    gate: torch.Tensor | None = None,
    amax_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """SM121a two-split FlashInfer FA2 prefix + fused RelPosBias/Sink/Gate attention (with Triton fallback)."""
    M, Hq, D = qh.shape
    if M == 0:
        return torch.empty(0, Hq * D, dtype=qh.dtype, device=qh.device)
    assert HAVE_TRITON and qh.is_cuda, "rel_sink_attn_chunk requires CUDA + Triton"
    Hk, kv_len, _ = k_vis.shape
    rep = Hq // Hk
    rel_extent = int(rel_extent)
    if (
        M >= 128
        and D == 128
        and rel_h.shape[-1] == 16
        and qh.dtype == torch.bfloat16
        and (rel_extent % 8) == 0
        and (rel_proj.stride(-1) == 1)
    ):
        from tools.k_sm121_mma import is_sm12x_cuda, rel_sink_attn_chunk_sm121_cuda
        if is_sm12x_cuda(qh.device):
            o_pre = lse_pre = None
            k_tail, v_tail, kv_start_tail = k_vis, v_vis, int(kv_start)
            if window == 0:
                qs = int(q_start) if q_start is not None else int(q_pos[0].item())
                l_pre = ((qs - int(kv_start) - rel_extent + 1) // 64) * 64
                if l_pre >= 1024 and l_pre < kv_len:
                    try:
                        o_pre, lse_pre = _run_fi_global_prefix(qh, k_vis[:, :l_pre, :], v_vis[:, :l_pre, :])
                        k_tail = k_vis[:, l_pre:, :]
                        v_tail = v_vis[:, l_pre:, :]
                        kv_start_tail = int(kv_start) + l_pre
                    except Exception:  # noqa: BLE001
                        o_pre = lse_pre = None
            if window > 0 or o_pre is not None or kv_len <= 16384:
                return rel_sink_attn_chunk_sm121_cuda(
                    qh, k_tail, v_tail, rel_h, rel_proj, sinks, q_pos,
                    kv_start=kv_start_tail, window=window, rel_extent=rel_extent,
                    o_pre=o_pre, lse_pre=lse_pre, gate=gate, amax_out=amax_out,
                )
    BD = max(16, triton.next_power_of_2(D))
    scale_l2 = (float(D) ** -0.5) * _LOG2E

    if M < 128:
        bm, bn, warps, stages = 32, 32, 4, 2
    elif window == 0 and kv_len > 8192:
        bm, bn, warps, stages = 128, 64, 8, 2
    else:
        bm, bn, warps, stages = 64, 32, 4, 2

    out = torch.empty(M, Hq * D, dtype=torch.bfloat16, device=qh.device)
    rp_dt = rel_proj if rel_proj.dtype == rel_h.dtype else rel_proj.to(rel_h.dtype)

    # Single reusable rel_lg buffer up to 4096 rows (avoids 8x slab launches & allocator churn).
    slab_m = 4096
    key = (qh.device, Hq, slab_m, rel_extent, rel_h.dtype)
    buf = _REL_LG_CACHE.get(key)
    if buf is None and M <= slab_m:
        buf = torch.empty((Hq, slab_m, rel_extent), dtype=rel_h.dtype, device=qh.device)
        _REL_LG_CACHE[key] = buf

    if M <= slab_m and buf is not None:
        rel_lg = buf[:, :M, :]
        torch.matmul(rel_h.transpose(0, 1), rp_dt, out=rel_lg)
        _rel_sink_chunk_kernel[(Hq, triton.cdiv(M, bm))](
            qh, k_vis, v_vis, rel_lg, sinks, q_pos, out,
            qh.stride(0), qh.stride(1),
            k_vis.stride(0), k_vis.stride(1), v_vis.stride(0), v_vis.stride(1),
            rel_lg.stride(0), rel_lg.stride(1), rel_lg.stride(2),
            sinks.stride(0), sinks.stride(1),
            M, kv_len, int(kv_start),
            scale_l2,
            HQ=Hq, REP=rep, D=D, REL_EXTENT=rel_extent, WINDOW=int(window),
            BM=bm, BN=bn, BD=BD,
            num_warps=warps, num_stages=stages,
        )
        if gate is not None:
            from tools.k_nvfp4_moe import gate_mul_bf16_cuda
            out = gate_mul_bf16_cuda(out, gate)
        if amax_out is not None:
            amax_out.copy_(out.abs().amax().float().view(1))
        return out

    if buf is None:
        buf = torch.empty((Hq, slab_m, rel_extent), dtype=rel_h.dtype, device=qh.device)
        _REL_LG_CACHE[key] = buf
    for m0 in range(0, M, slab_m):
        m1 = min(M, m0 + slab_m)
        ms = m1 - m0
        rel_lg = buf[:, :ms, :]
        torch.matmul(rel_h[m0:m1].transpose(0, 1), rp_dt, out=rel_lg)
        q_sl, snk_sl, qp_sl, out_sl = qh[m0:m1], sinks[m0:m1], q_pos[m0:m1], out[m0:m1]
        _rel_sink_chunk_kernel[(Hq, triton.cdiv(ms, bm))](
            q_sl, k_vis, v_vis, rel_lg, snk_sl, qp_sl, out_sl,
            q_sl.stride(0), q_sl.stride(1),
            k_vis.stride(0), k_vis.stride(1), v_vis.stride(0), v_vis.stride(1),
            rel_lg.stride(0), rel_lg.stride(1), rel_lg.stride(2),
            snk_sl.stride(0), snk_sl.stride(1),
            ms, kv_len, int(kv_start),
            scale_l2,
            HQ=Hq, REP=rep, D=D, REL_EXTENT=rel_extent, WINDOW=int(window),
            BM=bm, BN=bn, BD=BD,
            num_warps=warps, num_stages=stages,
        )
    if gate is not None:
        from tools.k_nvfp4_moe import gate_mul_bf16_cuda
        out = gate_mul_bf16_cuda(out, gate)
    if amax_out is not None:
        amax_out.copy_(out.abs().amax().float().view(1))
    return out


__all__ = [
    "SPLIT_KV",
    "class_of",
    "rel_sink_attn_chunk",
    "rel_sink_attn_reference",
    "rel_sink_attn_rows",
    "rel_sink_attn_rows_multi",
]
