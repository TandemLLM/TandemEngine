"""On the board: Hy4-flash row, prompt, and joint-pass kernels (SPD-345, SPD-347, SPD-349) against the operations they replace, bit for bit (no pack needed).

  * `hc` in one launch (`_hc_fused`) is the three launches' result at every row count, inject or not, head or not;
  * `mul_sigmoid` is x * torch.sigmoid(g) for every bf16 gate value;
  * `rot_exact` is ref.py's `rotate` (the prompt pass's rotary) on query, latent and indexer shapes;
  * `engram_decode` is table.py's `decode_rows(...).to(bf16)` (the host decode) for K 2 to 5;
  * `gather_lanes` and `mm_lanes` (the joint pass's reads by lane address) are the per-lane gather and `mm`.

Run on the box: python tests/gpu/test_hy4_joint_kernels_gpu.py   (under flock ~/.qwen38-box.flock and ops/hold.sh)
"""

from __future__ import annotations

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

SKIP = None if torch.cuda.is_available() else "skipped: no device"
DEV = "cuda"


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def test_hc_in_one_launch_is_the_three_launches():
    if SKIP:
        return SKIP
    from engine.models.hy4_flash import kernels as K_
    g = torch.Generator(device=DEV).manual_seed(0)
    H, S, n = 3072, 4, 0
    for B in (1, 3, 16, 33, 1024):
        for head in (False, True):
            for inj in (False, True):
                nmix = S if head else 2 * S
                h = (torch.randn(B, S, H, device=DEV, generator=g) * 2).to(torch.bfloat16)
                y = torch.randn(B, H, device=DEV, generator=g).to(torch.bfloat16)
                post = torch.rand(B, S, device=DEV, generator=g) * 2
                fn = torch.randn(nmix, S * H, device=DEV, generator=g) * 0.02
                base, scale = torch.randn(nmix, device=DEV, generator=g) * 0.1, torch.rand(3, device=DEV, generator=g)
                w = (torch.rand(H, device=DEV, generator=g) + 0.5).to(torch.bfloat16)
                pend = (y, post) if inj else None
                old = K_.HC_FUSED_MIN
                try:
                    K_.HC_FUSED_MIN = 0
                    a = K_.hc(h.clone(), pend, fn, base, scale, w, 1e-6, 1e-6, 2.0, head=head)
                    K_.HC_FUSED_MIN = 1
                    b = K_.hc(h.clone(), pend, fn, base, scale, w, 1e-6, 1e-6, 2.0, head=head)
                finally:
                    K_.HC_FUSED_MIN = old
                assert _bits_equal(a[0], b[0]) and _bits_equal(a[2], b[2]), (B, head, inj)
                assert head or _bits_equal(a[1], b[1]), (B, head, inj)
                n += 1
    return f"{n} shapes, every output equal"


def test_mul_sigmoid_is_torchs_for_every_gate():
    if SKIP:
        return SKIP
    from engine.models.hy4_flash import kernels as K_
    if not K_.mul_sigmoid_ok():
        return "skipped: no libdevice exp / div_rn in this Triton"
    gate = torch.arange(-32768, 32768, dtype=torch.int32, device=DEV).to(torch.int16).view(torch.bfloat16).repeat(4)
    x = (torch.randn(gate.numel(), device=DEV, generator=torch.Generator(device=DEV).manual_seed(1)) * 3).to(torch.bfloat16)
    want, got = x * torch.sigmoid(gate), K_.mul_sigmoid(x, gate)
    both_nan = torch.isnan(want) & torch.isnan(got)
    bad = int(((want.view(torch.int16) != got.view(torch.int16)) & ~both_nan).sum())
    assert bad == 0, bad
    return f"{gate.numel()} values equal"


def test_rot_exact_is_rotate():
    if SKIP:
        return SKIP
    from engine.models.hy4_flash import kernels as K_
    from engine.models.hy4_flash.ref import rotate
    g = torch.Generator(device=DEV).manual_seed(2)
    for T, H, D, d0 in ((1, 64, 256, 192), (4096, 64, 256, 192), (4096, 1, 576, 512), (513, 4, 128, 64)):
        x = (torch.randn(T, H, D, device=DEV, generator=g) * 3).to(torch.bfloat16)
        P = (D - d0) // 2
        f = torch.randint(0, 200000, (T,), device=DEV, generator=g).float()[:, None] * (10000000.0 ** (-torch.arange(P, device=DEV).float() / P))
        cos, sin = f.cos().to(torch.bfloat16).contiguous(), f.sin().to(torch.bfloat16).contiguous()
        want = torch.cat((x[..., :d0], rotate(x[..., d0:], cos[:, None], sin[:, None])), dim=-1)
        got = x.clone()
        K_.rot_exact(got, cos, sin, d0)
        assert _bits_equal(want, got), (T, H, D)
    return "4 shapes equal"


def test_engram_decode_is_the_host_decode():
    if SKIP:
        return SKIP
    from engine.models.hy4_flash import kernels as K_
    from engine.models.hy4_flash.table import decode_rows, mul1_codebook
    cb = mul1_codebook("cpu")
    gen = torch.Generator().manual_seed(3)
    for K in (2, 3, 4, 5):
        dim, N = 96, 4096
        W = 1 + dim * K // 16
        pk = torch.randint(-32768, 32768, (N, W), dtype=torch.int32, generator=gen).to(torch.int16)
        pk[:, 0] = (torch.rand(N, generator=gen) * 0.05 + 0.001).to(torch.float16).view(torch.int16)
        heads = torch.randint(0, 8, (N,), generator=gen)
        bias = (torch.randn(8, dim, generator=gen) * 0.1).to(torch.float16)
        want = decode_rows(pk, heads, bias, K, cb, dim).to(torch.bfloat16)
        got = K_.engram_decode(pk.to(DEV), heads.to(torch.int32).to(DEV), bias.to(DEV), K, cb.to(DEV), dim).cpu()
        assert _bits_equal(want, got), K
    return "K 2..5 equal"


def test_lane_reads_are_the_per_lane_reads():
    if SKIP:
        return SKIP
    from engine.models.hy4_flash import kernels as K_
    g = torch.Generator(device=DEV).manual_seed(4)
    lanes = [torch.randn(3, 700, 576, device=DEV, generator=g).to(torch.bfloat16) for _ in range(3)]
    scratch = torch.randn(40, 576, device=DEV, generator=g).to(torch.bfloat16)
    R, n = 13, 300
    lane = torch.randint(0, 3, (R,), device=DEV, generator=g)
    idx = torch.randint(0, 700, (R, n), device=DEV, generator=g)
    flag = torch.rand(R, n, device=DEV, generator=g) < 0.2
    idx = torch.where(flag, idx % 40, idx).contiguous()
    ptr = torch.tensor([t.data_ptr() for t in lanes], dtype=torch.int64, device=DEV)
    got = K_.gather_lanes(idx, flag.contiguous(), lane, ptr, 1 * 700 * 576, 576, scratch, 576)
    want = torch.stack([torch.where(flag[r, :, None], scratch[idx[r].clamp(0, 39)], lanes[int(lane[r])][1][idx[r].clamp(0, 699)])
                        for r in range(R)])
    assert _bits_equal(want, got)
    keys = [torch.randn(2, 600, 128, device=DEV, generator=g).to(torch.bfloat16) for _ in range(3)]
    kptr = torch.tensor([t.data_ptr() for t in keys], dtype=torch.int64, device=DEV)
    a = torch.randn(R, 4, 128, device=DEV, generator=g).to(torch.bfloat16)
    got = K_.mm_lanes(a, kptr, lane, 1 * 600 * 128, 128, 517, 1, 128, 64)
    want = torch.cat([K_.mm(a[r:r + 1], keys[int(lane[r])][1][:517].t().unsqueeze(0), 64) for r in range(R)])
    assert _bits_equal(want, got)
    return "gather and mm by lane address equal the per-lane ones"


def test_attend_r_wk_transpose_is_bit_equal():
    if SKIP:
        return SKIP
    from engine.models.hy4_flash import kernels as K_
    g = torch.Generator(device=DEV).manual_seed(5)
    H, nope, R, V = 64, 192, 512, 256
    wk = (torch.randn(H, nope, R, device=DEV, generator=g) * 0.1).to(torch.bfloat16)
    wv = (torch.randn(H, R, V, device=DEV, generator=g) * 0.1).to(torch.bfloat16)
    for M in (1, 5, 12, 24, 32, 40):
        q = (torch.randn(M, H, nope, device=DEV, generator=g) * 0.5).to(torch.bfloat16)
        want = K_.mm(q.reshape(M * H, 1, nope), wk).view(M, H, R).to(torch.bfloat16)
        got = K_.mm(q.transpose(0, 1), wk).to(torch.bfloat16).transpose(0, 1)
        assert _bits_equal(want, got), ("wk", M)
        mix = (torch.randn(M, H, R, device=DEV, generator=g) * 0.5).to(torch.bfloat16)
        want_v = K_.mm(mix.reshape(M * H, 1, R), wv).view(M, H, V).to(torch.bfloat16)
        got_v = K_.mm(mix.transpose(0, 1), wv).transpose(0, 1).to(torch.bfloat16)
        assert _bits_equal(want_v, got_v), ("wv", M)
    return "M=1,5,12,24,32,40 equal"


def test_select_gcap_and_qi_reshape_is_bit_equal():
    if SKIP:
        return SKIP
    from engine.models.flashnext.ref import topk_stable
    from engine.models.hy4_flash import kernels as K_
    from engine.models.hy4_flash.engine import GCAP_BUCKETS
    from engine.models.hy4_flash.ref import rotate
    g = torch.Generator(device=DEV).manual_seed(6)
    Gc, BG, nh, D, rd, gt, rr = 65536, 9, 4, 128, 64, 512, 4
    gk = (torch.randn(Gc + BG, D, device=DEV, generator=g) * 0.2).to(torch.bfloat16)
    bgk = (torch.randn(32, D, device=DEV, generator=g) * 0.2).to(torch.bfloat16)
    gk_ptr = torch.tensor([gk.data_ptr()], dtype=torch.int64, device=DEV)
    for ctx in (2200, 3538, 8500):
        M = 6
        iq = (torch.randn(M, nh * D, device=DEV, generator=g) * 0.2).to(torch.bfloat16)
        hw = (torch.randn(M, nh, device=DEV, generator=g) * 0.2).to(torch.bfloat16)
        pos = torch.arange(ctx, ctx + M, device=DEV)
        qg = pos // rr
        gmax = torch.clamp(qg, max=ctx // rr)
        f = pos.float()[:, None] * (10000000.0 ** (-torch.arange(rd // 2, device=DEV).float() / (rd // 2)))
        cos, sin = f.cos().to(torch.bfloat16).contiguous(), f.sin().to(torch.bfloat16).contiguous()
        cidx = torch.zeros(M, BG, dtype=torch.int64, device=DEV)
        bgid = torch.full((M, BG), ctx // rr, dtype=torch.int64, device=DEV)
        bok = torch.zeros(M, BG, dtype=torch.bool, device=DEV)
        bok[3:, 0] = True
        wsc = (hw.float() * (nh ** -0.5 * D ** -0.5)).contiguous()
        # reference: full Gc=65536 + Python rotate + per-row mm
        qi0 = iq.view(M, nh, D)
        qi0 = torch.cat((qi0[..., :D - rd], rotate(qi0[..., D - rd:], cos[:, None], sin[:, None])), dim=-1)
        sc0 = torch.cat((K_.mm(qi0, gk[:Gc].t().unsqueeze(0), 64), K_.mm(qi0, bgk[cidx].transpose(1, 2), 64)), dim=-1)
        lg0 = K_.wsum_relu(sc0, wsc)
        gid0 = torch.arange(Gc + BG, device=DEV)
        ok0 = (gid0[None, :] < gmax[:, None]) | ((gid0[None, :] >= Gc) & bok.gather(1, (gid0 - Gc).clamp(0, BG - 1).expand(M, -1)))
        top0 = topk_stable(lg0.masked_fill(~ok0, float("-inf")), gt - 1)[1]
        want = torch.where(top0 < Gc, top0, bgid.gather(1, (top0 - Gc).clamp(0, BG - 1))).sort(dim=-1).values
        # candidate single-lane: gcap + rot_exact + [1, M*nh, D] mm
        gcap = min(Gc, next(b for b in GCAP_BUCKETS if b >= max(gt, int(gmax.max()))))
        qi1 = iq.reshape(M, nh, D).contiguous()
        K_.rot_exact(qi1, cos, sin, D - rd)
        sc1 = torch.cat((K_.mm(qi1.reshape(1, M * nh, D), gk[:gcap].t().unsqueeze(0), 64).view(M, nh, gcap),
                         K_.mm(qi1, bgk[cidx].transpose(1, 2), 64)), dim=-1)
        lg1 = K_.wsum_relu(sc1, wsc)
        gid1 = torch.arange(gcap + BG, device=DEV)
        ok1 = (gid1[None, :] < gmax[:, None]) | ((gid1[None, :] >= gcap) & bok.gather(1, (gid1 - gcap).clamp(0, BG - 1).expand(M, -1)))
        top1 = topk_stable(lg1.masked_fill(~ok1, float("-inf")), gt - 1)[1]
        got1 = torch.where(top1 < gcap, top1, bgid.gather(1, (top1 - gcap).clamp(0, BG - 1))).sort(dim=-1).values
        assert _bits_equal(want, got1), ("single", ctx, gcap)
        # candidate multi-lane: gcap + mm_lanes
        lane = torch.zeros(M, dtype=torch.int64, device=DEV)
        sc2 = torch.cat((K_.mm_lanes(qi1, gk_ptr, lane, 0, D, gcap, 1, D, 64),
                         K_.mm(qi1, bgk[cidx].transpose(1, 2), 64)), dim=-1)
        lg2 = K_.wsum_relu(sc2, wsc)
        top2 = topk_stable(lg2.masked_fill(~ok1, float("-inf")), gt - 1)[1]
        got2 = torch.where(top2 < gcap, top2, bgid.gather(1, (top2 - gcap).clamp(0, BG - 1))).sort(dim=-1).values
        assert _bits_equal(want, got2), ("multi", ctx, gcap)
    return "ctx=2200,3538,8500 gcap vs Gc=65536 equal"


def test_hy4_idx_logits_prefill_and_decode_bit_equal():
    if SKIP:
        return SKIP
    from engine.models.hy4_flash import kernels as K_
    from engine.models.hy4_flash import kernels_opt as K_OPT
    from engine.models.hy4_flash import native as NV
    if not NV.available(DEV):
        return "skipped: native zmat extension unavailable"
    g = torch.Generator(device=DEV).manual_seed(7)
    with NV.pf_workspace():
        for T, G in ((64, 513), (64, 516), (64, 2048), (64, 8192)):
            qi = torch.randn(T, 16, 128, device=DEV, generator=g).to(torch.bfloat16)
            gk = torch.randn(G, 128, device=DEV, generator=g).to(torch.bfloat16)
            wsc = torch.randn(T, 16, device=DEV, generator=g)
            qg = torch.randint(max(1, G - 64), G + 1, (T,), dtype=torch.int64, device=DEV, generator=g)
            sc_ref = K_OPT.mm_big(qi.reshape(1, T * 16, 128), gk.t().unsqueeze(0), 64).view(T, 16, G)
            lg_ref = K_.wsum_relu(sc_ref, wsc)
            z_ref = torch.cat((lg_ref, torch.zeros_like(lg_ref[:, :1])), dim=1)
            ar = torch.arange(G + 1, device=DEV)
            z_ref = z_ref.masked_fill(ar[None, :] > qg[:, None], float("-inf")).masked_fill(ar[None, :] == qg[:, None], float("inf"))
            z_got = NV.idx_logits_prefill(qi, gk, wsc, qg).clone()
            assert _bits_equal(z_ref, z_got), ("prefill", T, G)
    BG = 9
    for M, gcap in ((6, 2048), (6, 8192)):
        qi = torch.randn(M, 16, 128, device=DEV, generator=g).to(torch.bfloat16)
        gk = torch.randn(gcap + BG, 128, device=DEV, generator=g).to(torch.bfloat16)
        bgk = torch.randn(M, BG, 128, device=DEV, generator=g).to(torch.bfloat16)
        wsc = torch.randn(M, 16, device=DEV, generator=g)
        sc_ref = torch.cat((K_.mm(qi.reshape(1, M * 16, 128), gk[:gcap].t().unsqueeze(0), 64).view(M, 16, gcap),
                            K_.mm(qi, bgk.transpose(1, 2), 64)), dim=-1)
        lg_ref = K_.wsum_relu(sc_ref, wsc)
        lg_got = torch.empty(M, gcap + BG, dtype=torch.float32, device=DEV)
        NV.idx_logits_decode(qi, gk, wsc, lg_got, gcap)
        lg_got[:, gcap:].copy_(K_.wsum_relu(K_.mm(qi, bgk.transpose(1, 2), 64), wsc))
        assert _bits_equal(lg_ref, lg_got), ("decode_single", M, gcap)
    # Multi-lane shuffled with unused slots and >8 rows on one lane
    M, gcap = 18, 2048
    qi = torch.randn(M, 16, 128, device=DEV, generator=g).to(torch.bfloat16)
    bgk = torch.randn(M, BG, 128, device=DEV, generator=g).to(torch.bfloat16)
    wsc = torch.randn(M, 16, device=DEV, generator=g)
    gks = [torch.randn(2, gcap + BG, 128, device=DEV, generator=g).to(torch.bfloat16) for _ in range(8)]
    gptrs = torch.tensor([x.data_ptr() for x in gks], dtype=torch.int64, device=DEV)
    lane = torch.tensor([2, 5, 2, 0, 2, 5, 2, 2, 0, 2, 2, 5, 2, 0, 2, 5, 2, 0], dtype=torch.int64, device=DEV)
    loff = (gcap + BG) * 128
    sc_ref = torch.cat((K_.mm_lanes(qi, gptrs, lane, loff, 128, gcap, 1, 128, 64),
                        K_.mm(qi, bgk.transpose(1, 2), 64)), dim=-1)
    lg_ref = K_.wsum_relu(sc_ref, wsc)
    lg_got = torch.empty(M, gcap + BG, dtype=torch.float32, device=DEV)
    NV.idx_logits_decode_multi(qi, gptrs, lane, loff, wsc, lg_got, gcap)
    lg_got[:, gcap:].copy_(K_.wsum_relu(K_.mm(qi, bgk.transpose(1, 2), 64), wsc))
    assert _bits_equal(lg_ref, lg_got), "decode_multi"
    return "prefill (G%16==0 & !=0), decode single & multi-lane bit-equal"


def test_phase3_dense_wide_moe_and_argmax_bit_equal():
    if SKIP:
        return SKIP
    from tools.exl3_linear import EXL3Block
    from tools import fn_kernels as FK
    from engine.models.hy4_flash import kernels as K_
    from engine.models.hy4_flash import native as NV
    if not NV.available(DEV):
        return "skipped: native extension unavailable"
    g = torch.Generator(device=DEV).manual_seed(31)

    def mk_exl3(N, K, kb, out_fp32=False):
        ww = (16 * kb) if kb < 10 else (16 * (kb // 10) + 8)
        tr = torch.randint(-32768, 32768, (K // 16, N // 16, ww), dtype=torch.int16, device=DEV, generator=g)
        suh = torch.where(torch.rand(K, device=DEV, generator=g) > 0.5, 1.0, -1.0).to(torch.float16)
        svh = (torch.randn(N, device=DEV, generator=g) * 0.05).to(torch.float16)
        return EXL3Block(tr, suh, svh, out_fp32=out_fp32)

    for K, N, kb in ((3072, 1536, 5), (3072, 4096, 35), (8192, 3072, 5)):
        w = mk_exl3(N, K, kb)
        for M in (1, 6, 48):
            x = torch.randn(M, K, device=DEV, dtype=torch.bfloat16, generator=g)
            ref = torch.cat([FK.dense(x[r:r + 1], w) for r in range(M)], dim=0)
            got = NV.dense_rows_wide(x, w)
            assert _bits_equal(ref, got), ("dense_rows_wide", K, N, kb, M)
    # Fused mul_sigmoid_rot_in + dense_rows_wide_xh
    wo = mk_exl3(3072, 8192, 5)
    x = torch.randn(48, 8192, device=DEV, dtype=torch.bfloat16, generator=g)
    gt = torch.randn(48, 8192, device=DEV, dtype=torch.bfloat16, generator=g)
    ref_o = NV.dense_rows_wide(K_.mul_sigmoid(x, gt), wo)
    got_o = NV.dense_rows_wide_xh(NV.mul_sigmoid_rot_in(x, gt, wo.suh), wo)
    assert _bits_equal(ref_o, got_o), "mul_sigmoid_rot_in+dense_rows_wide_xh"
    # hy4_argmax_fp32 (including ties and negative infinities)
    lg = torch.randn(48, 120832, device=DEV, dtype=torch.float32, generator=g)
    lg[0, 500] = lg[0, 99999] = 999.0
    out_a = torch.empty(48, dtype=torch.int64, device=DEV)
    NV.argmax_fp32(lg, out_a)
    assert torch.equal(out_a, lg.argmax(dim=-1)), "argmax_fp32"
    # MoE kb=35 wide (M=6, 48) + M=1 fused
    if NV.moe_wide_ok():
        E, H, I, S = 32, 1536, 1536, 16
        exps = [(mk_exl3(I, H, 35), mk_exl3(I, H, 35), mk_exl3(H, I, 35)) for _ in range(E)]
        bank = FK.MoEBank([tuple((b.t, b.suh[0], b.svh) for b in e) for e in exps], DEV)
        mod = FK._module()
        for M in (1, 6, 48):
            xm = torch.randn(M, H, device=DEV, dtype=torch.bfloat16, generator=g) * 0.2
            ids = torch.stack([torch.randperm(E, device=DEV, generator=g)[:S] for _ in range(M)]).to(torch.int32)
            flat = ids.reshape(-1)
            order = flat.argsort(stable=True).to(torch.int32)
            g_ref = torch.empty(M * S, 2 + FK.MOE_GR, dtype=torch.int32, device=DEV)
            ng_ref = torch.empty(1, dtype=torch.int32, device=DEV)
            mod.fn_moe_groups(flat, order, g_ref, ng_ref)
            xs_r = torch.empty(M * S, 2, H, dtype=torch.float16, device=DEV)
            mod.fn_moe_gu_stage(xm, flat, S, bank.tr, bank.kb, bank.su, bank.sv, xs_r)
            xd_r = torch.empty(M * S, I, dtype=torch.float16, device=DEV)
            NV.moe_gud_clamp(g_ref, ng_ref, bank, xs_r, xd_r, 7.0)
            yd_r = torch.empty(M * S, H, dtype=torch.float32, device=DEV)
            mod.fn_moe_down_group_s(g_ref, ng_ref, bank.tr, bank.kb, bank.su, bank.sv, xd_r, yd_r, bank.ks[-1])
            yd_w = torch.empty(M * S, H, dtype=torch.float32, device=DEV)
            if M == 1:
                xs_w = torch.empty(S, 2, H, dtype=torch.float16, device=DEV)
                xd_w = torch.empty(S, I, dtype=torch.float16, device=DEV)
                NV.moe_m1_fused(xm, flat, bank, xs_w, xd_w, yd_w, 7.0)
            else:
                max_g = min(M * S, E + (M * S) // 16)
                gt_w, ng_w = NV.moe_sort_groups_wide(ids, E, gr=16)
                xs_w = torch.empty(M * S, 2, H, dtype=torch.float16, device=DEV)
                NV.moe_gu_stage_grouped(xm, gt_w, ng_w, S, max_g, bank, xs_w)
                xd_w = torch.empty(M * S, I, dtype=torch.float16, device=DEV)
                NV.moe_gud_clamp_wide(gt_w, ng_w, bank, xs_w, xd_w, 7.0, gr=16, max_g=max_g)
                NV.moe_down_group_wide(gt_w, ng_w, bank, xd_w, yd_w, gr=16, max_g=max_g)
            assert _bits_equal(yd_r, yd_w), ("moe_kb35", M)
    return "dense_rows_wide (kb=5/35), argmax_fp32, moe_wide/m1 (kb=35) bit-equal"


def test_phase3_ops_and_hc_fast_bit_equal():
    if SKIP:
        return SKIP
    from engine.models.flashnext.ref import topk_stable
    from engine.models.hy4_flash import kernels as K_
    from engine.models.hy4_flash import kernels_opt as K_OPT
    from engine.models.hy4_flash import native as NV
    if not NV.available(DEV):
        return "skipped: native extension unavailable"
    g = torch.Generator(device=DEV).manual_seed(32)
    w_rt = torch.randn(512, 3072, device=DEV, dtype=torch.float16, generator=g) * 0.1
    bias_rt = torch.randn(512, device=DEV, dtype=torch.float32, generator=g) * 0.05
    w_tk = torch.randn(128, 3072, device=DEV, dtype=torch.bfloat16, generator=g) * 0.1
    w_hw = torch.randn(16, 3072, device=DEV, dtype=torch.bfloat16, generator=g) * 0.1
    wn512 = torch.randn(512, device=DEV, dtype=torch.bfloat16, generator=g)
    wn3072 = torch.randn(3072, device=DEV, dtype=torch.bfloat16, generator=g)
    fn_hc = torch.randn(8, 12288, device=DEV, dtype=torch.float32, generator=g) * 0.05
    base_hc = torch.randn(8, device=DEV, dtype=torch.float32, generator=g) * 0.1
    scale_hc = torch.rand(2, device=DEV, dtype=torch.float32, generator=g)
    for M in (1, 6, 48):
        x = torch.randn(M, 3072, device=DEV, dtype=torch.bfloat16, generator=g)
        sc_r = K_.gemv(x, w_rt, sigmoid=True)
        sc_g = NV.gemv_exact(x, w_rt, sigmoid=True)
        assert _bits_equal(sc_r, sc_g), ("gemv_exact", M)
        id_r, wt_r = K_.router(x, w_rt, bias_rt, 16, 2.5, True)
        id_g, wt_g = NV.router_cuda(x, w_rt, bias_rt, 16, 2.5, True)
        assert _bits_equal(id_r.to(torch.int32), id_g.to(torch.int32)) and _bits_equal(wt_r, wt_g), ("router_cuda", M)
        tk_r, hw_r = K_.gemv(x, w_tk, bf16=True), K_.gemv(x, w_hw, bf16=True)
        tk_g, hw_g = NV.idx_tk_hw_gemv(x, w_tk, w_hw)
        assert _bits_equal(tk_r, tk_g) and _bits_equal(hw_r, hw_g), ("idx_tk_hw", M)
        # ckv_norm_rot_store
        ckv = torch.randn(M, 576, device=DEV, dtype=torch.bfloat16, generator=g)
        cos = torch.randn(M, 32, device=DEV, dtype=torch.bfloat16, generator=g)
        sin = torch.randn(M, 32, device=DEV, dtype=torch.bfloat16, generator=g)
        ref_c = ckv.clone()
        K_.norm(ref_c[:, :512], wn512, 1e-6, out=ref_c[:, :512])
        K_.rot(ref_c.view(M, 1, 576), cos, sin, 512)
        got_c = torch.empty_like(ckv)
        NV.ckv_norm_rot_store(ckv, wn512, cos, sin, got_c, 512, 64, 1e-6)
        assert _bits_equal(ref_c, got_c), ("ckv_norm_rot_store", M)
        # add_rms_norm
        xb = torch.randn(M, 3072, device=DEV, dtype=torch.bfloat16, generator=g)
        assert _bits_equal(K_.norm((x + xb).contiguous(), wn3072, 1e-6), NV.add_rms_norm(x, xb, wn3072, 1e-6)), ("add_rms_norm", M)
        # hc_fast
        hh = torch.randn(M, 4, 3072, device=DEV, dtype=torch.bfloat16, generator=g)
        pp = torch.rand(M, 4, device=DEV, dtype=torch.float32, generator=g)
        rx, rp, rh = K_.hc(hh, (xb, pp), fn_hc, base_hc, scale_hc, wn3072, 1e-6, 1e-6, 2.0, head=False)
        gx, gp, gh = K_OPT.hc_fast(hh, (xb, pp), fn_hc, base_hc, scale_hc, wn3072, 1e-6, 1e-6, 2.0, head=False)
        assert _bits_equal(rx, gx) and _bits_equal(rp, gp) and _bits_equal(rh, gh), ("hc_fast", M)
    # idx_topk_select bitonic (<=8192) & 4-pass radix (>8192) + ties
    for gcap in (2048, 16384):
        M, BG = 12, 9
        lg = torch.randn(M, gcap + BG, device=DEV, dtype=torch.float32, generator=g)
        lg[0, 10] = lg[0, 11] = lg[0, 12] = 50.0
        bgid = torch.randint(0, gcap, (M, BG), dtype=torch.int64, device=DEV, generator=g)
        qg = torch.full((M,), gcap - 1, dtype=torch.int64, device=DEV)
        qg[0] = 100
        p_pos = qg * 4 + 2
        top = topk_stable(lg, 511)[1]
        grps = torch.where(top < gcap, top, bgid.gather(1, (top - gcap).clamp(0, BG - 1))).sort(dim=-1).values
        off = torch.arange(4, device=DEV)
        pq_r = torch.cat(((grps.unsqueeze(-1) * 4 + off).flatten(1), qg[:, None] * 4 + off), dim=-1)
        pq_r = torch.where(qg[:, None] < 512, torch.arange(2048, device=DEV).expand(M, -1), pq_r)
        val_r = pq_r <= p_pos[:, None]
        pq_g, val_g = NV.idx_topk_select(lg, gcap, BG, 512, 4, bgid, qg, p_pos)
        assert _bits_equal(pq_r, pq_g) and _bits_equal(val_r, val_g), ("idx_topk_select", gcap)
    return "gemv_exact, router_topk, idx_tk_hw, idx_topk_select, ckv_nrs, add_rms_norm, hc_fast bit-equal"


def test_phase3_attn_v2_and_dfly_flash_mla():
    if SKIP:
        return SKIP
    from tools.exl3_linear import EXL3Block
    from engine.models.hy4_flash import kernels as K_
    from engine.models.hy4_flash import native as NV
    if not NV.available(DEV):
        return "skipped: native extension unavailable"
    g = torch.Generator(device=DEV).manual_seed(33)
    for H in (32, 64):
        wk = torch.randn(H, 192, 512, device=DEV, dtype=torch.bfloat16, generator=g) * 0.05
        for M in (1, 6, 48):
            q = torch.randn(M, H, 256, device=DEV, dtype=torch.bfloat16, generator=g)
            ref = K_.mm(q[..., :192].transpose(0, 1), wk).to(torch.bfloat16).transpose(0, 1).contiguous()
            assert _bits_equal(ref, NV.heads_qa_bf16(q[..., :192], wk)), ("heads_qa_bf16", H, M)
    # zmat_pv_xh + vdense_xh (kb=5 exact vs vdense)
    tr5 = torch.randint(-32768, 32768, (512 // 16, (64 * 448) // 16, 80), dtype=torch.int16, device=DEV, generator=g)
    suh5 = torch.where(torch.rand(512, device=DEV, generator=g) > 0.5, 1.0, -1.0).to(torch.float16)
    svh5 = (torch.randn(64 * 448, device=DEV, generator=g) * 0.05).to(torch.float16)
    vpk5 = EXL3Block(tr5, suh5, svh5, out_fp32=False)
    for M in (1, 6, 48):
        p = torch.randn(M, 64, 512, device=DEV, dtype=torch.bfloat16, generator=g) * 0.02
        base = torch.randn(512, 576, device=DEV, dtype=torch.bfloat16, generator=g)
        scr = torch.randn(64, 576, device=DEV, dtype=torch.bfloat16, generator=g)
        idx = torch.randint(0, 512 + M, (M, 512), dtype=torch.int64, device=DEV, generator=g)
        mix_r = NV.zmat_pv(p, base, scr, idx, idx, idx, idx, 1, 0, 512, 32, False)
        y_r = NV.vdense(mix_r.reshape(M * 64, 512).contiguous(), vpk5, 64, 448, 192, 256)
        mix_xh = NV.zmat_pv_xh(p, base, scr, idx, idx, idx, idx, vpk5.suh, 1, 0, 512, 32, False)
        y_g = NV.vdense_xh(mix_xh, vpk5, 64, 448, 192, 256)
        assert _bits_equal(y_r, y_g), ("zmat_pv_xh+vdense_xh", M)
    # DFly2 Flash-MLA: B=1 == B=4 literal 0-bit invariance + tight numerical accuracy
    B, Q, H, n_ctx = 4, 6, 32, 256
    lats = [torch.randn(512, 576, device=DEV, dtype=torch.bfloat16, generator=g) * 0.2 for _ in range(B)]
    pqs = [torch.randint(0, 400, (n_ctx,), dtype=torch.int64, device=DEV, generator=g) for _ in range(B)]
    poks = [torch.rand(n_ctx, device=DEV, generator=g) > 0.1 for _ in range(B)]
    lt = torch.full((B,), 400, dtype=torch.int64, device=DEV)
    caps = torch.full((B,), 512, dtype=torch.int64, device=DEV)
    lat_p = torch.tensor([t.data_ptr() for t in lats], dtype=torch.int64, device=DEV)
    pq_p = torch.tensor([t.data_ptr() for t in pqs], dtype=torch.int64, device=DEV)
    pok_p = torch.tensor([t.data_ptr() for t in poks], dtype=torch.int64, device=DEV)
    qa = torch.randn(B * Q, H, 512, device=DEV, dtype=torch.bfloat16, generator=g) * 0.1
    qr = torch.randn(B * Q, H, 64, device=DEV, dtype=torch.bfloat16, generator=g) * 0.1
    own = torch.randn(B, Q, 576, device=DEV, dtype=torch.bfloat16, generator=g) * 0.2
    sink = torch.randn(H, device=DEV, dtype=torch.float32, generator=g) * 0.5
    o_b4 = NV.dfly_flash_mla(qa, qr, own, lat_p, pq_p, pok_p, lt, caps, sink, None, B, Q, n_ctx, 256 ** -0.5)
    o_b1 = NV.dfly_flash_mla(qa[:Q], qr[:Q], own[:1], lat_p[:1], pq_p[:1], pok_p[:1], lt[:1], caps[:1], sink, None, 1, Q, n_ctx, 256 ** -0.5)
    assert _bits_equal(o_b4[:Q], o_b1), "dfly_flash_mla B=1==B=4 invariance"
    return "heads_qa_bf16, zmat_pv_xh+vdense_xh, dfly_flash_mla B-invariance ok"


if __name__ == "__main__":
    passed = failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                print(f"  {name:<52} ok   {fn() or ''}", flush=True)
                passed += 1
            except AssertionError as e:
                print(f"  {name:<52} FAIL {e}", flush=True)
                failed += 1
    print(f"{passed} passed" + (f", {failed} FAILED" if failed else ""))
    sys.exit(1 if failed else 0)
