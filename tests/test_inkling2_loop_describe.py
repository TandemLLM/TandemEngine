"""CPU numerical parity (looped & non-looped vs upstream math), selfcheck, pass-state isolation,
chunk-equals-row & NVFP4/MXFP8 quantization tests for `engine/models/inkling2/`."""

from __future__ import annotations

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from engine.methods.formats.mxfp8 import MXFP8MoEBank, dequant_mxfp8_block32  # noqa: E402
from engine.methods.formats.nvfp4 import NVFP4MoEBank, dequant_nvfp4_block16  # noqa: E402
from engine.methods.passes import stage  # noqa: E402
from engine.methods.passes.runtime import Runtime  # noqa: E402
from engine.methods.passes.selfcheck import self_check  # noqa: E402
from engine.models.inkling2 import describe as D  # noqa: E402
from families.inkling2 import build_tiny  # noqa: E402
from tools.k_mxfp8_moe import mxfp8_moe_reference  # noqa: E402
from tools.k_nvfp4_moe import nvfp4_moe_reference  # noqa: E402


def _rms(x: torch.Tensor, w: torch.Tensor | None = None, eps: float = 1e-6) -> torch.Tensor:
    dt = x.dtype
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return ((y * w.float()) if w is not None else y).to(dt)


def _upstream_forward(cfg, W: dict, token_ids: torch.Tensor) -> torch.Tensor:
    """Direct clean PyTorch reimplementation of HF `Inkling2LoopForCausalLM` / `Inkling2ForCausalLM`."""
    T = token_ids.shape[0]
    dtype = W["embed_tokens.weight"].dtype
    eps = cfg.rms_norm_eps
    pos = torch.arange(T, dtype=torch.long)

    def attn_res(blocks, partial, q, nq=1):
        st = torch.cat([blocks, partial.unsqueeze(-2)], dim=-2).float()
        st = _rms(st, eps=eps)
        qf = q.float().view(nq, cfg.hidden_size)
        logits = torch.matmul(st, qf.t()) * (cfg.hidden_size ** -0.5)
        weights = F.softmax(logits.transpose(-1, -2), dim=-1)
        out = torch.matmul(weights, st).unbind(-2)
        return out

    def msg_gate(h, m, lp, kind):
        gp = f"{lp}{kind}_message_gate."
        hf, mf = h.float(), m.float()
        cat = torch.cat([_rms(hf, eps=eps), _rms(mf, eps=eps)], dim=-1)
        z = F.linear(cat.to(W[gp + "down_proj.weight"].dtype), W[gp + "down_proj.weight"]).float()
        fg = torch.tanh(F.linear(z, W[gp + "forget_gate_proj.weight"].float()))
        mg = torch.tanh(F.linear(z, W[gp + "message_gate_proj.weight"].float()))
        return (1.0 - fg) * hf + mg * mf

    def static_conv(x, wc):
        k = wc.shape[-1]
        xf = x.float()
        conv = F.conv1d(xf.t().unsqueeze(0), wc.float(), padding=k - 1, groups=xf.shape[-1])[0, :, :T].t()
        return ((conv + xf) / math.sqrt(k + 1)).to(x.dtype)

    def dyn_conv(x, dyn_in, static_w, proj_w, hk):
        k, C = static_w.shape
        xf = x.float()
        dw = F.linear(dyn_in, proj_w).float().view(T, hk, 1, k)
        w = static_w.float().t().view(hk, C // hk, k) + dw
        ctx = F.pad(xf.t().unsqueeze(0), (k - 1, 0))[..., -(T + k - 1):]
        win = ctx.unfold(-1, k, 1).flip(-1).transpose(1, 2).reshape(T, hk, C // hk, k)
        out = (win * w).sum(-1).reshape(T, C)
        return ((out + xf) / math.sqrt(2 * k + 1)).to(x.dtype)

    def scaled_clip(x, scale, thr):
        dt = x.dtype
        xf = x.float() * scale.float()
        return (xf * (thr / (torch.linalg.vector_norm(xf, dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)).to(dt)

    def clip_only(x, thr):
        dt = x.dtype
        xf = x.float()
        return (xf * (thr / (torch.linalg.vector_norm(xf, dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)).to(dt)

    def log_sc(x):
        dt = x.dtype
        sc = 1.0 + cfg.log_scaling_alpha * torch.log(((pos + 1).float() / cfg.log_scaling_n_floor).clamp(min=1.0))
        return (x.float() * sc.view(T, 1, 1)).to(dt)

    def run_layer(li, h, blocks, msgs):
        p = f"layers.{li}."
        sa = p + "self_attn."
        glob = cfg.is_global(li)
        hq = cfg.num_attention_heads if glob else cfg.swa_num_attention_heads
        hk = cfg.num_key_value_heads if glob else cfg.swa_num_key_value_heads
        D = cfg.head_dim if glob else cfg.swa_head_dim
        rext = cfg.rel_extent if glob else cfg.sliding_window_size
        block_res = h

        if li > 0:
            if glob:
                qh, kh, vh = attn_res(blocks, h, W[p + "attention_input.query"], nq=3)
            else:
                qh = kh = vh = attn_res(blocks, h, W[p + "attention_input.query"], nq=1)[0]
        else:
            qh = kh = vh = h

        if msgs is not None:
            mq, mk, mv, mmlp = msgs.unbind(-2)
            qh = msg_gate(qh, mq, p, "q")
            kh = msg_gate(kh, mk, p, "k")
            vh = msg_gate(vh, mv, p, "v")

        if glob:
            qi = _rms(qh, W[p + "q_input_layernorm.weight"], eps).to(dtype)
            ki = _rms(kh, W[p + "k_input_layernorm.weight"], eps).to(dtype)
            vi = _rms(vh, W[p + "v_input_layernorm.weight"], eps).to(dtype)
        else:
            if msgs is None:
                qi = ki = vi = _rms(qh, W[p + "input_layernorm.weight"], eps).to(dtype)
            else:
                qi = _rms(qh, W[p + "input_layernorm.weight"], eps).to(dtype)
                ki = _rms(kh, W[p + "input_layernorm.weight"], eps).to(dtype)
                vi = _rms(vh, W[p + "input_layernorm.weight"], eps).to(dtype)

        q = F.linear(qi, W[sa + "q_proj.linear.weight"]).view(T, hq, D)
        q = scaled_clip(q, W[sa + "q_proj.norm.scale"], cfg.qk_l2_clip_threshold)
        if glob:
            q = log_sc(q)

        k_raw = F.linear(ki, W[sa + "k_proj.linear.weight"])
        v_raw = F.linear(vi, W[sa + "v_proj.linear.weight"])
        if glob:
            k_c = dyn_conv(k_raw, ki, W[sa + "k_proj.sconv.static_weight"], W[sa + "k_proj.sconv.weight_proj.weight"], hk)
            v_c = dyn_conv(v_raw, vi, W[sa + "v_proj.sconv.static_weight"], W[sa + "v_proj.sconv.weight_proj.weight"], hk)
        else:
            k_c = static_conv(k_raw, W[sa + "k_proj.sconv.conv1d.weight"])
            v_c = static_conv(v_raw, W[sa + "v_proj.sconv.conv1d.weight"])
        k = clip_only(k_c.view(T, hk, D), cfg.qk_l2_clip_threshold).transpose(0, 1)
        v = _rms(v_c.view(T, hk, D), eps=eps).transpose(0, 1)

        rep = hq // hk
        sc = torch.matmul(q.transpose(0, 1), k.repeat_interleave(rep, 0).transpose(-1, -2)) * (D ** -0.5)
        rel = F.linear(qi, W[sa + "relative_position_bias.linear.weight"]).view(T, hq, cfg.d_rel)
        rel = scaled_clip(rel, W[sa + "relative_position_bias.norm.scale"], cfg.rel_l2_clip_threshold)
        if glob:
            rel = log_sc(rel)
        dist = pos[:, None] - pos[None, :]
        rel_lg = torch.matmul(rel.transpose(0, 1), W[sa + "relative_position_bias.proj"].to(rel.dtype))
        bias = rel_lg.gather(-1, dist.clamp(0, rext - 1).unsqueeze(0).expand(hq, -1, -1))
        bias = bias.masked_fill(((dist < 0) | (dist >= rext)).unsqueeze(0), 0.0)
        sc = sc + bias
        mask = (dist >= 0) if glob else ((dist >= 0) & (dist < cfg.sliding_window_size))
        sc = sc.masked_fill(~mask.unsqueeze(0), float("-inf"))
        sinks = F.linear(qi, W[sa + "sink_proj.weight"]).transpose(0, 1).unsqueeze(-1)
        probs = F.softmax(torch.cat([sc, sinks], dim=-1).float(), dim=-1)[..., :-1].to(q.dtype)
        ao = torch.matmul(probs, v.repeat_interleave(rep, 0)).transpose(0, 1).contiguous().view(T, -1)
        gate = torch.sigmoid(F.linear(qi, W[sa + "o_proj.gate_proj.weight"]).float())
        ao = F.linear((ao.float() * gate).to(ao.dtype), W[sa + "o_proj.linear.weight"])
        ao = static_conv(ao, W[p + "post_attention_convolution.conv1d.weight"])

        if li % cfg.n_layers_per_attn_res_block == 0:
            blocks = torch.cat([blocks, block_res.unsqueeze(-2)], dim=-2)
            res = ao.float()
        else:
            res = ao.float() + block_res.float()

        mh = attn_res(blocks, res, W[p + "mlp_input.query"], nq=1)[0]
        if msgs is not None:
            mh = msg_gate(mh, mmlp, p, "mlp")
        mi = _rms(mh, W[p + "post_attention_layernorm.weight"], eps).to(dtype)
        logits_r = F.linear(mi.float(), W[p + "mlp.gate.weight"].float())
        scores_r = torch.sigmoid(logits_r)
        idx = torch.topk(scores_r + W[p + "mlp.gate.e_score_correction_bias"].float(),
                         cfg.num_experts_per_tok, dim=-1, sorted=False).indices
        wts = scores_r.gather(1, idx)
        wts = (wts / (wts.sum(-1, keepdim=True) + 1e-20)) * cfg.routed_scaling_factor
        moe_out = torch.zeros_like(mi, dtype=torch.float32)
        w13, w2 = W[p + "mlp.experts.gate_up_proj"], W[p + "mlp.experts.down_proj"]
        for ex in range(cfg.n_routed_experts):
            ti, pk = torch.where(idx == ex)
            if ti.numel() == 0:
                continue
            gu = F.linear(mi[ti], w13[ex])
            g, u = gu.chunk(2, dim=-1)
            act = ((torch.tanh(g.float() / cfg.mlp_gate_softcap) * cfg.mlp_gate_softcap) * torch.sigmoid(g.float())
                   * (torch.tanh(u.float() / cfg.mlp_up_softcap) * cfg.mlp_up_softcap)).to(dtype)
            d_ex = F.linear(act, w2[ex])
            moe_out.index_add_(0, ti, d_ex.float() * wts[ti, pk, None])
        mo = static_conv(moe_out.to(dtype), W[p + "post_mlp_convolution.conv1d.weight"])
        return (res + mo.float()).to(dtype), blocks

    h = _rms(F.embedding(token_ids, W["embed_tokens.weight"]), W["embed_tokens.embed_norm.weight"], eps).to(dtype)
    blocks = h.new_zeros(T, 0, cfg.hidden_size)
    if not cfg.loop_config:
        for li in range(cfg.num_hidden_layers):
            h, blocks = run_layer(li, h, blocks, None)
    else:
        cs, ce = int(cfg.loop_config["core_start"]), int(cfg.loop_config["core_end"])
        for li in range(cs):
            h, blocks = run_layer(li, h, blocks, None)
        pre_h, pre_blocks = h, blocks
        n_pre = pre_blocks.shape[-2]
        for li in range(cs, ce):
            h, blocks = run_layer(li, h, blocks, None)
        for _ in range(1, cfg.num_passes):
            prev_blk, prev_h = blocks[:, n_pre + 1:, :], h
            h, blocks = pre_h, pre_blocks
            for offset, li in enumerate(range(cs, ce)):
                st = torch.cat([prev_blk, prev_h.unsqueeze(-2)], dim=-2).float()
                st = _rms(st, eps=eps)
                mq = W["message_input.query"][offset].float()
                logits_m = torch.matmul(st, mq.t()) * (cfg.hidden_size ** -0.5)
                msgs = torch.matmul(F.softmax(logits_m.transpose(-1, -2), dim=-1), st)
                h, blocks = run_layer(li, h, blocks, msgs)
        for li in range(ce, cfg.num_hidden_layers):
            h, blocks = run_layer(li, h, blocks, None)

    final_h = attn_res(blocks, h, W["final_input.query"], nq=1)[0]
    final_h = _rms(final_h, W["norm.weight"], eps).to(dtype)
    out_lg = F.linear(final_h, W["lm_head.weight"]).float()
    return torch.tanh(out_lg / cfg.final_logit_softcapping) * cfg.final_logit_softcapping


def test_tree_window_src_matches_chain_window():
    parents = list(range(-1, 11))
    got = np.asarray(D.tree_window_src(parents, 4), dtype=np.int32)
    want = stage.chain_window(12, 3)
    assert np.array_equal(got, want), (got, want)


def test_loop_and_non_loop_parity_fp32():
    tokens = [3, 17, 42, 5, 88, 12, 77, 101, 9, 64]
    for loop in (True, False):
        cfg, loaded, raw = build_tiny(loop=loop, dtype=torch.float32)
        want_logits = _upstream_forward(cfg, raw, torch.tensor(tokens, dtype=torch.long))
        model = D.describe(cfg, loaded, device="cpu", max_len=128, dtype=torch.float32)
        rt = Runtime(model, device="cpu", max_len=128)

        # Prompt pass parity (also across split chunks, testing multi-chunk SWA & SConv boundaries)
        st_chunk = rt.new_state(128)
        got_last = rt.prompt(st_chunk, tokens, head="last", chunk=4)
        diff_last = (got_last[0] - want_logits[-1]).abs().max().item()
        assert diff_last <= 1e-5, f"loop={loop} chunk last logit diff {diff_last}"

        # Decode token-by-token parity across all positions (tests loop reset & SWA ring wrap > 8)
        st_dec = rt.new_state(128)
        dec_logits = []
        for tok in tokens:
            lg = rt.decode(tok, st_dec)["logits"][0].clone()
            st_dec.length += 1
            dec_logits.append(lg)
        dec_logits_t = torch.stack(dec_logits, dim=0)
        diff_dec = (dec_logits_t - want_logits).abs().max().item()
        assert diff_dec <= 1e-5, f"loop={loop} decode all-token diff {diff_dec}"


def test_selfcheck_and_pass_isolation():
    cfg, loaded, _ = build_tiny(loop=True, dtype=torch.float32)
    model = D.describe(cfg, loaded, device="cpu", max_len=128, dtype=torch.float32)
    rt = Runtime(model, device="cpu", max_len=128)
    prompt = [4, 11, 27, 6, 33, 19]
    res = self_check(rt, prompt, steps=6, widths=[2, 4, 6], log=None)
    assert res["ok"], f"self_check failed: {res}"

    # Verify loop passes keep distinct per-visit KV & SConv states (visits 1,2 vs 3,4 vs 5,6)
    st = rt.new_state(128)
    rt.prompt(st, prompt)
    assert not torch.equal(st["k.1"], st["k.3"]) and not torch.equal(st["k.3"], st["k.5"])
    assert not torch.equal(st["ks.1"], st["ks.3"]) and not torch.equal(st["ks.3"], st["ks.5"])
    assert not torch.equal(st["ms.1"], st["ms.3"]) and not torch.equal(st["ms.3"], st["ms.5"])


def test_chunk_equals_row_offgrid_long_context():
    cfg, loaded, _ = build_tiny(loop=True, dtype=torch.float32)
    model = D.describe(cfg, loaded, device="cpu", max_len=128, dtype=torch.float32)
    rt = Runtime(model, device="cpu", max_len=128)
    tokens = [((7 * i + 13) % 110) + 2 for i in range(15)]  # longer than SWA window=8

    st_a = rt.new_state(128)
    lg_a = rt.prompt(st_a, tokens, chunk=6)[-1]
    st_b = rt.new_state(128)
    for tok in tokens:
        lg_b = rt.decode(tok, st_b)["logits"][0].clone()
        st_b.length += 1
    assert torch.allclose(lg_a, lg_b, atol=1e-5, rtol=0.0), (lg_a - lg_b).abs().max().item()


def test_quantized_moe_banks_nvfp4_and_mxfp8():
    g = torch.Generator().manual_seed(9)
    H, I, E = 32, 16, 4
    x = torch.randn(3, H, generator=g)
    idx = torch.tensor([[0, 2], [1, 3], [0, 3]], dtype=torch.int32)
    wts = torch.tensor([[5.0, 3.0], [4.5, 3.5], [6.0, 2.0]], dtype=torch.float32)

    # NVFP4 [1, 16]
    p13 = torch.randint(0, 256, (E, 2 * I, H // 2), generator=g, dtype=torch.uint8)
    s13 = torch.rand((E, 2 * I, H // 16), generator=g).to(torch.float8_e4m3fn)
    p2 = torch.randint(0, 256, (E, H, I // 2), generator=g, dtype=torch.uint8)
    s2 = torch.rand((E, H, I // 16), generator=g).to(torch.float8_e4m3fn)
    s_outer = torch.tensor(0.25, dtype=torch.float32)
    nbank = NVFP4MoEBank(p13, s13, s_outer, p2, s2, s_outer, E=E)
    y_nv = nvfp4_moe_reference(x, idx, wts, nbank)
    assert torch.isfinite(y_nv).all() and y_nv.abs().sum() > 0

    # MXFP8 [32, 32] ue8m0
    q13 = (torch.randn(E, 2 * I, H, generator=g) * 4.0).to(torch.float8_e4m3fn)
    sc13 = torch.randint(120, 134, (E, (2 * I + 31) // 32, (H + 31) // 32), generator=g, dtype=torch.uint8)
    q2 = (torch.randn(E, H, I, generator=g) * 4.0).to(torch.float8_e4m3fn)
    sc2 = torch.randint(120, 134, (E, (H + 31) // 32, (I + 31) // 32), generator=g, dtype=torch.uint8)
    mbank = MXFP8MoEBank(q13, sc13, q2, sc2, E=E)
    y_mx = mxfp8_moe_reference(x, idx, wts, mbank)
    assert torch.isfinite(y_mx).all() and y_mx.abs().sum() > 0
    w_dq = dequant_mxfp8_block32(q13[0], sc13[0])
    assert w_dq.shape == (2 * I, H) and dequant_nvfp4_block16(p13[0], s13[0], s_outer).shape == (2 * I, H)


def test_long_swa_selfcheck_past_window():
    """Verify SWA past sliding_window_size (window=8, context=20) keeps bit-exactness across decode & verify."""
    cfg, loaded, _ = build_tiny(loop=True, dtype=torch.float32)
    model = D.describe(cfg, loaded, device="cpu", max_len=128, dtype=torch.float32)
    rt = Runtime(model, device="cpu", max_len=128)
    prompt = [((5 * i + 7) % 100) + 2 for i in range(20)]
    res = self_check(rt, prompt, steps=8, widths=[2, 4, 8], log=None)
    assert res["ok"], f"long SWA self_check failed: {res}"


def test_cuda_loop_parity_bf16():
    """Verify CUDA BF16 looped model (incl. distinct SWA pass-1/2 msg-gated inputs & W=8 ring) matches upstream."""
    if not torch.cuda.is_available():
        return
    from engine.models.inkling2 import names as N
    cfg, loaded, raw = build_tiny(loop=True, dtype=torch.bfloat16)
    # Give router biases crisp separation so 1-ULP BF16 rounding never flips a near-tie random expert.
    bias_step = torch.arange(cfg.n_routed_experts, dtype=torch.float32) * 0.5
    for li in range(cfg.num_hidden_layers):
        bk = f"layers.{li}.mlp.gate.e_score_correction_bias"
        loaded.W[bk].add_(bias_step)
        raw[bk].add_(bias_step)
    toks = [((5 * i + 7) % 100) + 2 for i in range(20)]
    want_logits = _upstream_forward(cfg, raw, torch.tensor(toks, dtype=torch.long))
    loaded_c = N.LoadedInkling2(
        W={k: v.cuda() for k, v in loaded.W.items()},
        experts={k: N.PlainExperts(v.w13.cuda(), v.w2.cuda(), v.E, v.clamp, v.interleaved)
                 for k, v in loaded.experts.items()},
    )
    model = D.describe(cfg, loaded_c, device="cuda", max_len=128, dtype=torch.bfloat16)
    rt = Runtime(model, device="cuda", max_len=128)

    st_chunk = rt.new_state(128)
    got_chunk = rt.prompt(st_chunk, toks, head="last", chunk=6)[0].cpu()
    cos_chunk = F.cosine_similarity(got_chunk.float().unsqueeze(0), want_logits[-1:].float()).item()
    diff_chunk = (got_chunk.float() - want_logits[-1].float()).abs().max().item()
    assert cos_chunk > 0.999 and diff_chunk < 0.08, f"CUDA chunk parity fail: cos={cos_chunk}, diff={diff_chunk}"

    st_dec = rt.new_state(128)
    dec_logits = []
    for tok in toks:
        dec_logits.append(rt.decode(tok, st_dec)["logits"][0].cpu().clone())
        st_dec.length += 1
    dec_t = torch.stack(dec_logits, dim=0)
    cos_dec = F.cosine_similarity(dec_t.float(), want_logits.float(), dim=-1).min().item()
    diff_dec = (dec_t.float() - want_logits.float()).abs().max().item()
    assert cos_dec > 0.999 and diff_dec < 0.08, f"CUDA decode parity fail: cos={cos_dec}, diff={diff_dec}"

    res = self_check(rt, toks, steps=8, widths=[2, 4, 8], log=None)
    assert res["ok"], f"CUDA loop self_check failed: {res}"


if __name__ == "__main__":
    test_tree_window_src_matches_chain_window()
    test_loop_and_non_loop_parity_fp32()
    test_selfcheck_and_pass_isolation()
    test_chunk_equals_row_offgrid_long_context()
    test_quantized_moe_banks_nvfp4_and_mxfp8()
    test_long_swa_selfcheck_past_window()
    test_cuda_loop_parity_bf16()
    print("test_inkling2_loop_describe: all passed")
