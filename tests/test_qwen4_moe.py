"""CPU unit, fp32 reference-parity, format, cache-tier, DFlash2, MTP, and tokenizer tests for `qwen4_moe`.

Run: nice -n 10 python3 tests/test_qwen4_moe.py
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from engine import models as M  # noqa: E402
from engine.methods.passes.runtime import Runtime  # noqa: E402
from engine.methods.passes.selfcheck import self_check  # noqa: E402
from engine.models.qwen4_moe import describe as D  # noqa: E402
from engine.models.qwen4_moe import dflash2_head as DF2  # noqa: E402
from engine.models.qwen4_moe import mtp_head as MTP  # noqa: E402
from engine.models.qwen4_moe import names as N  # noqa: E402
from engine.models.qwen4_moe import ple as PLE  # noqa: E402
from engine.models.qwen4_moe.config import Qwen4MoeConfig, config_from_dict  # noqa: E402
from engine.models.qwen4_moe.spec import EFFORT, SERVE_SPEC  # noqa: E402
from engine.models.qwen4_moe.tokenizer import Qwen4TokenizerWrapper  # noqa: E402


# ------------------------------------------------------------------ Tiny synthetic Qwen4-MoE generator
def _tiny_raw_config(
    *,
    num_layers: int = 4,
    hidden: int = 64,
    hc_count: int = 4,
    hc_lowrank: int = 16,
    hq: int = 4,
    hk: int = 2,
    head_dim: int = 32,
    indexer_budget: int = 8,
    indexer_ratio: int = 4,
    indexer_n_heads: int = 2,
    indexer_head_dim: int = 16,
    lin_hk: int = 2,
    lin_hv: int = 4,
    lin_dk: int = 16,
    lin_dv: int = 16,
    num_experts: int = 8,
    top_k: int = 2,
    moe_inter: int = 32,
    shared_inter: int = 32,
    vocab: int = 128,
    eos: int = 3,
    ple_layer_ids: list[int] | None = None,
    ple_embed_dim: int = 64,
    ngram_size: int = 3,
    heads_per_ngram: int = 4,
    ngram_base: int = 29,
) -> dict:
    if ple_layer_ids is None:
        ple_layer_ids = [2] if num_layers >= 2 else []
    layer_types = ["full_attention" if ((i + 1) % 4 == 0) else "linear_attention" for i in range(num_layers)]
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "image_token_id": 120,
        "video_token_id": 121,
        "vision_start_token_id": 122,
        "vision_end_token_id": 123,
        "language_model_only": False,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": hidden,
            "num_hidden_layers": num_layers,
            "layer_types": layer_types,
            "hc_count": hc_count,
            "hc_lowrank": hc_lowrank,
            "num_attention_heads": hq,
            "num_key_value_heads": hk,
            "head_dim": head_dim,
            "indexer_n_heads": indexer_n_heads,
            "indexer_kv_heads": 1,
            "indexer_head_dim": indexer_head_dim,
            "indexer_compress_ratio": indexer_ratio,
            "indexer_budget": indexer_budget,
            "linear_num_key_heads": lin_hk,
            "linear_num_value_heads": lin_hv,
            "linear_key_head_dim": lin_dk,
            "linear_value_head_dim": lin_dv,
            "linear_conv_kernel_dim": 4,
            "output_gate_type": "sigmoid",
            "num_experts": num_experts,
            "num_experts_per_tok": top_k,
            "moe_intermediate_size": moe_inter,
            "shared_expert_intermediate_size": shared_inter,
            "norm_topk_prob": True,
            "ple_layer_ids": ple_layer_ids,
            "ple_embed_dim": ple_embed_dim,
            "ple_conv_kernel_size": 4,
            "ngram_size": ngram_size,
            "heads_per_ngram": heads_per_ngram,
            "ngram_vocab_size_base": ngram_base,
            "make_ngram_vocab_size_divisible_by": 16,
            "split_ngram_parts": 4,
            "seed": 1234,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "rope_type": "default",
                "mrope_interleaved": True,
                "mrope_section": [2, 1, 1],
            },
            "max_position_embeddings": 512,
            "vocab_size": vocab,
            "eos_token_id": eos,
            "bos_token_id": eos,
            "tie_word_embeddings": False,
            "mtp_num_hidden_layers": 1,
        },
    }


def _rand(shape, g: torch.Generator, scale: float = 0.08, dtype=torch.float32) -> torch.Tensor:
    return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(dtype)


def _quant_nvfp4_2d(w: torch.Tensor, outer_boost: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode 2D `[N, K]` tensor into ModelOpt NVFP4 `(weight U8, weight_scale F8_E4M3, weight_scale_2 F32)`."""
    N_out, K = w.shape
    wf = w.float().view(N_out, K // 16, 16)
    amax = wf.abs().amax().clamp(min=1e-12)
    s2 = (amax / (448.0 * 6.0)) * float(outer_boost)
    gmax = wf.abs().amax(dim=-1).clamp(min=1e-12)
    ms = (gmax / (6.0 * s2)).clamp(min=1e-6, max=448.0).to(torch.float8_e4m3fn)
    eff = ms.float() * s2
    scaled = (wf / eff.unsqueeze(-1)).clamp(-6.0, 6.0)
    q = N._encode_e2m1_packed(scaled)
    return q, ms, s2.reshape(())


def _quant_fp8_block(w: torch.Tensor, block: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    N_out, K = w.shape
    wf = w.float().view(N_out // block, block, K // block, block)
    sc = (wf.abs().amax(dim=(1, 3)).clamp(min=1e-12) / 448.0).contiguous()
    sc_exp = sc.repeat_interleave(block, dim=0).repeat_interleave(block, dim=1)
    q = (w.float() / sc_exp).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return q, sc


def _make_layer_tensors(
    cfg: Qwen4MoeConfig,
    g: torch.Generator,
    prefix: str,
    is_full: bool,
    dtype: torch.dtype,
    fmt: str = "bf16",
) -> dict[str, torch.Tensor]:
    t: dict[str, torch.Tensor] = {}
    H, hc, R = cfg.hidden_size, cfg.hc_count, cfg.hc_lowrank
    HC = hc * H

    for hc_name in ("attn_hyper_connection", "mlp_hyper_connection"):
        hp = f"{prefix}{hc_name}."
        t[hp + "hc_norm.weight"] = _rand((HC,), g, 0.05, dtype)
        t[hp + "input_mix_weight_down.weight"] = _rand((R, HC), g, 0.06, dtype)
        t[hp + "input_mix_weight_up.weight"] = _rand((HC, R), g, 0.06, dtype)
        t[hp + "block_inject_weight.weight"] = _rand((hc, HC), g, 0.06, dtype)

    if is_full:
        sa = f"{prefix}self_attn."
        qw = _rand((cfg.num_attention_heads * 2 * cfg.head_dim, H), g, 0.08, dtype)
        kw = _rand((cfg.num_key_value_heads * cfg.head_dim, H), g, 0.08, dtype)
        vw = _rand((cfg.num_key_value_heads * cfg.head_dim, H), g, 0.08, dtype)
        ow = _rand((H, cfg.num_attention_heads * cfg.head_dim), g, 0.08, dtype)
        if fmt == "mxfp8_nvfp4":
            for nm, mat in (("q_proj", qw), ("k_proj", kw), ("v_proj", vw), ("o_proj", ow)):
                mq, ms = N._quant_mxfp8_block32(mat)
                t[sa + nm + ".weight"] = mq
                t[sa + nm + ".weight_scale"] = ms
        else:
            t[sa + "q_proj.weight"] = qw
            t[sa + "k_proj.weight"] = kw
            t[sa + "v_proj.weight"] = vw
            t[sa + "o_proj.weight"] = ow
        t[sa + "q_norm.weight"] = _rand((cfg.head_dim,), g, 0.05, dtype)
        t[sa + "k_norm.weight"] = _rand((cfg.head_dim,), g, 0.05, dtype)
        t[sa + "indexer.index_qk_proj.weight"] = _rand(
            ((cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim, H), g, 0.08, dtype
        )
        t[sa + "indexer.q_layernorm.weight"] = _rand((cfg.indexer_head_dim,), g, 0.05, dtype)
        t[sa + "indexer.k_layernorm.weight"] = _rand((cfg.indexer_head_dim,), g, 0.05, dtype)
    else:
        la = f"{prefix}linear_attn."
        qkv = _rand((cfg.linear_conv_dim, H), g, 0.08, dtype)
        zw = _rand((cfg.linear_value_dim, H), g, 0.08, dtype)
        ow = _rand((H, cfg.linear_value_dim), g, 0.08, dtype)
        if fmt == "mxfp8_nvfp4":
            for nm, mat in (("in_proj_qkv", qkv), ("in_proj_z", zw), ("out_proj", ow)):
                mq, ms = N._quant_mxfp8_block32(mat)
                t[la + nm + ".weight"] = mq
                t[la + nm + ".weight_scale"] = ms
        else:
            t[la + "in_proj_qkv.weight"] = qkv
            t[la + "in_proj_z.weight"] = zw
            t[la + "out_proj.weight"] = ow
        t[la + "in_proj_a.weight"] = _rand((cfg.linear_num_value_heads, H), g, 0.08, dtype)
        t[la + "in_proj_b.weight"] = _rand((cfg.linear_num_value_heads, H), g, 0.08, dtype)
        t[la + "conv1d.weight"] = _rand((cfg.linear_conv_dim, 1, cfg.linear_conv_kernel_dim), g, 0.1, dtype)
        t[la + "A_log"] = torch.empty(cfg.linear_num_value_heads, dtype=torch.float32).uniform_(-2.0, 0.5, generator=g)
        t[la + "dt_bias"] = torch.empty(cfg.linear_num_value_heads, dtype=torch.float32).uniform_(-0.5, 0.5, generator=g)
        t[la + "norm.weight"] = (1.0 + _rand((cfg.linear_value_head_dim,), g, 0.05, dtype))

    mp = f"{prefix}mlp."
    t[mp + "gate.weight"] = _rand((cfg.num_experts, H), g, 0.1, dtype)
    t[mp + "shared_expert.gate_proj.weight"] = _rand((cfg.shared_expert_intermediate_size, H), g, 0.08, dtype)
    t[mp + "shared_expert.up_proj.weight"] = _rand((cfg.shared_expert_intermediate_size, H), g, 0.08, dtype)
    t[mp + "shared_expert.down_proj.weight"] = _rand((H, cfg.shared_expert_intermediate_size), g, 0.08, dtype)
    t[mp + "shared_expert_gate.weight"] = _rand((1, H), g, 0.1, dtype)

    E, I_ex = cfg.num_experts, cfg.moe_intermediate_size
    if fmt in ("nvfp4", "mxfp8_nvfp4"):
        for e in range(E):
            ep = f"{mp}experts.{e}."
            gw = _rand((I_ex, H), g, 0.08, torch.float32)
            uw = _rand((I_ex, H), g, 0.08, torch.float32)
            dw = _rand((H, I_ex), g, 0.08, torch.float32)
            # Deliberately use different outer scales on gate vs up to exercise harmonization!
            gq, gsf, gs2 = _quant_nvfp4_2d(gw, outer_boost=1.0)
            uq, usf, us2 = _quant_nvfp4_2d(uw, outer_boost=1.7)
            dq, dsf, ds2 = _quant_nvfp4_2d(dw, outer_boost=1.0)
            t[ep + "gate_proj.weight"], t[ep + "gate_proj.weight_scale"], t[ep + "gate_proj.weight_scale_2"] = gq, gsf, gs2
            t[ep + "up_proj.weight"], t[ep + "up_proj.weight_scale"], t[ep + "up_proj.weight_scale_2"] = uq, usf, us2
            t[ep + "down_proj.weight"], t[ep + "down_proj.weight_scale"], t[ep + "down_proj.weight_scale_2"] = dq, dsf, ds2
    elif fmt == "fp8_block":
        for e in range(E):
            ep = f"{mp}experts.{e}."
            for nm, shp in (("gate_proj", (I_ex, H)), ("up_proj", (I_ex, H)), ("down_proj", (H, I_ex))):
                q, si = _quant_fp8_block(_rand(shp, g, 0.08, torch.float32), block=16)
                t[ep + nm + ".weight"] = q
                t[ep + nm + ".weight_scale_inv"] = si
    else:
        t[mp + "experts.gate_up_proj"] = _rand((E, 2 * I_ex, H), g, 0.08, dtype)
        t[mp + "experts.down_proj"] = _rand((E, H, I_ex), g, 0.08, dtype)
    return t


def _make_tiny_state_dict(
    cfg: Qwen4MoeConfig,
    seed: int = 42,
    dtype: torch.dtype = torch.float32,
    fmt: str = "bf16",
    include_mtp: bool = False,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    H, hc, R = cfg.hidden_size, cfg.hc_count, cfg.hc_lowrank
    HC = hc * H
    t: dict[str, torch.Tensor] = {}
    t["model.language_model.embed_tokens.weight"] = _rand((cfg.vocab_size, H), g, 0.1, dtype)
    t["lm_head.weight"] = _rand((cfg.vocab_size, H), g, 0.08, dtype)
    t["model.language_model.hyper_connection_mixer.hc_norm.weight"] = _rand((HC,), g, 0.05, dtype)
    t["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"] = _rand((R, HC), g, 0.06, dtype)
    t["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"] = _rand((HC, R), g, 0.06, dtype)

    for li in range(cfg.num_hidden_layers):
        t.update(_make_layer_tensors(cfg, g, f"model.language_model.layers.{li}.", cfg.is_full(li), dtype, fmt=fmt))
        if cfg.has_ple(li):
            p = f"model.language_model.layers.{li}.ple."
            t[p + "key_proj.weight"] = _rand((HC, cfg.ple_embed_dim), g, 0.08, dtype)
            t[p + "value_proj.weight"] = _rand((H, cfg.ple_embed_dim), g, 0.08, dtype)
            t[p + "norm_key.weight"] = _rand((HC,), g, 0.05, dtype)
            t[p + "norm_query.weight"] = _rand((HC,), g, 0.05, dtype)
            t[p + "norm_conv.weight"] = _rand((HC,), g, 0.05, dtype)
            t[p + "conv1d.weight"] = _rand((HC, 1, cfg.ple_conv_kernel_size), g, 0.1, dtype)
            pidx = cfg.ple_index(li)
            mult = PLE.layer_multipliers(cfg.vocab_size, cfg.ngram_size, pidx, cfg.seed)
            sizes, offsets, total = PLE.head_sizes(cfg.ngram_vocab_size_base, cfg.ngram_heads, pidx)
            div = cfg.make_ngram_vocab_size_divisible_by
            padded = math.ceil(total / div) * div
            t[p + "ple_embedding.layer_multipliers"] = torch.tensor(mult, dtype=torch.long)
            t[p + "ple_embedding.ngram_heads_vocab_sizes"] = torch.tensor(sizes, dtype=torch.long)
            t[p + "ple_embedding.ngram_heads_offsets"] = torch.tensor(offsets, dtype=torch.long)
            emb_w = _rand((padded, cfg.ple_row_dim), g, 0.1, dtype)
            if fmt in ("nvfp4", "fp8_block", "mxfp8_nvfp4"):
                sc = (emb_w.float().abs().amax().clamp(min=1e-12) / 448.0).reshape(())
                q = (emb_w.float() / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                t[p + "ple_embedding.ngram_embedding.weight"] = q
                t[p + "ple_embedding.ngram_embedding.weight_scale"] = sc
            else:
                t[p + "ple_embedding.ngram_embedding.weight"] = emb_w

    if include_mtp:
        t["mtp.pre_fc_norm_embedding.weight"] = _rand((H,), g, 0.05, dtype)
        t["mtp.fc_embedding.weight"] = _rand((H, H), g, 0.08, dtype)
        t["mtp.pre_fc_norm_hidden.weight"] = _rand((HC,), g, 0.05, dtype)
        t["mtp.fc_hidden.weight"] = _rand((H, H), g, 0.08, dtype)
        t["mtp.hyper_connection_mixer.hc_norm.weight"] = _rand((HC,), g, 0.05, dtype)
        t["mtp.hyper_connection_mixer.input_mix_weight_down.weight"] = _rand((R, HC), g, 0.06, dtype)
        t["mtp.hyper_connection_mixer.input_mix_weight_up.weight"] = _rand((HC, R), g, 0.06, dtype)
        t.update(_make_layer_tensors(cfg, g, "mtp.layers.0.", True, dtype, fmt=fmt))
    return t


# ------------------------------------------------------------------ Independent upstream transformers reference
def _ref_rms(x: torch.Tensor, w: torch.Tensor, eps: float, group_size: int | None = None) -> torch.Tensor:
    orig = x.shape
    xf = x.float()
    if group_size is not None:
        xf = xf.reshape(*orig[:-1], -1, group_size)
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if group_size is not None:
        y = y.reshape(orig)
    return (y * (1.0 + w.float())).to(x.dtype)


def _ref_hc_open(h: torch.Tensor, sd: dict, prefix: str, hc: int, H: int, eps: float, use_combine: bool = True):
    hn = _ref_rms(h, sd[prefix + "hc_norm.weight"], eps, group_size=H)
    d = F.silu(F.linear(hn, sd[prefix + "input_mix_weight_down.weight"]) / hc)
    u = torch.sigmoid(F.linear(d, sd[prefix + "input_mix_weight_up.weight"])).unflatten(-1, (hc, H))
    mixed = (u * hn.unflatten(-1, (hc, H))).mean(dim=-2)
    if not use_combine:
        return mixed
    inj = 2.0 * torch.sigmoid(F.linear(hn, sd[prefix + "block_inject_weight.weight"]) / hc)
    return mixed, h, inj


def _ref_forward_full(cfg: Qwen4MoeConfig, sd: dict[str, torch.Tensor], input_ids: list[int]) -> torch.Tensor:
    """Textbook implementation of upstream `transformers` `Qwen4MoeTextModel` + `lm_head` over `input_ids`."""
    ids = torch.tensor([input_ids], dtype=torch.long)  # [1, T]
    T = ids.shape[1]
    H, hc, eps = cfg.hidden_size, cfg.hc_count, cfg.rms_norm_eps
    P = "model.language_model."
    h = F.embedding(ids, sd[P + "embed_tokens.weight"]).repeat(1, 1, hc)  # [1, T, hc*H]

    # RoPE
    rd = cfg.rotary_dim
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, rd, 2, dtype=torch.float32) / rd))
    freqs = torch.outer(torch.arange(T, dtype=torch.float32), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().unsqueeze(0)  # [1, T, rd]
    sin = emb.sin().unsqueeze(0)

    def rot(x, c, s):
        xr, xn = x[..., :rd], x[..., rd:]
        xh = torch.cat((-xr[..., rd // 2:], xr[..., :rd // 2]), dim=-1)
        return torch.cat((xr * c + xh * s, xn), dim=-1)

    for li in range(cfg.num_hidden_layers):
        lp = f"{P}layers.{li}."
        if cfg.has_ple(li):
            pp = lp + "ple."
            ng = PLE.NGramHash.from_config(cfg, ple_index=cfg.ple_index(li))
            ctx = torch.full((1, ng.context_len), ng.eos, dtype=torch.long)
            rids = ng.ids(ids, ctx)  # [1, T, n_heads]
            pe = F.embedding(rids, sd[pp + "ple_embedding.ngram_embedding.weight"]).flatten(-2)  # [1, T, ple_dim]
            kn = _ref_rms(F.linear(pe, sd[pp + "key_proj.weight"]), sd[pp + "norm_key.weight"], eps, H).unflatten(-1, (hc, H))
            val = F.linear(pe, sd[pp + "value_proj.weight"])
            qn = _ref_rms(h, sd[pp + "norm_query.weight"], eps, H).unflatten(-1, (hc, H))
            gate = (kn * qn).sum(dim=-1, keepdim=True) / math.sqrt(H)
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
            gv = (torch.sigmoid(gate) * val.unsqueeze(-2)).flatten(-2)
            gvn = _ref_rms(gv, sd[pp + "norm_conv.weight"], eps, H)
            w_c = sd[pp + "conv1d.weight"]  # [HC, 1, K]
            pad = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size
            c_out = F.conv1d(gvn.transpose(1, 2), w_c, None, padding=pad, groups=hc * H, dilation=cfg.ngram_size)[:, :, :T]
            h = h + gv + F.silu(c_out).transpose(1, 2)

        x, h_in, inj = _ref_hc_open(h, sd, lp + "attn_hyper_connection.", hc, H, eps, True)
        if cfg.is_linear(li):
            la = lp + "linear_attn."
            qkv = F.linear(x, sd[la + "in_proj_qkv.weight"]).transpose(1, 2)
            z = F.linear(x, sd[la + "in_proj_z.weight"]).reshape(1, T, cfg.linear_num_value_heads, cfg.linear_value_head_dim)
            a = F.linear(x, sd[la + "in_proj_a.weight"])
            b = F.linear(x, sd[la + "in_proj_b.weight"])
            conv_w = sd[la + "conv1d.weight"]
            qkv = F.silu(F.conv1d(qkv, conv_w, None, padding=cfg.linear_conv_kernel_dim - 1, groups=cfg.linear_conv_dim)[:, :, :T])
            qkv = qkv.transpose(1, 2)
            q_g, k_g, v_g = torch.split(qkv, [cfg.linear_key_dim, cfg.linear_key_dim, cfg.linear_value_dim], dim=-1)
            rep = cfg.linear_num_value_heads // cfg.linear_num_key_heads
            q_g = q_g.view(T, cfg.linear_num_key_heads, cfg.linear_key_head_dim).repeat_interleave(rep, 1)
            k_g = k_g.view(T, cfg.linear_num_key_heads, cfg.linear_key_head_dim).repeat_interleave(rep, 1)
            v_g = v_g.view(T, cfg.linear_num_value_heads, cfg.linear_value_head_dim)
            q_g = q_g * torch.rsqrt((q_g * q_g).sum(-1, keepdim=True) + 1e-6) * (cfg.linear_key_head_dim ** -0.5)
            k_g = k_g * torch.rsqrt((k_g * k_g).sum(-1, keepdim=True) + 1e-6)
            beta = torch.sigmoid(b[0])
            g_dec = -torch.exp(sd[la + "A_log"].float()) * F.softplus(a[0].float() + sd[la + "dt_bias"].float())
            S = torch.zeros(cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim)
            outs = []
            for ti in range(T):
                S = S * torch.exp(g_dec[ti]).view(-1, 1, 1)
                kv_m = torch.einsum("hkv,hk->hv", S, k_g[ti])
                S = S + k_g[ti].unsqueeze(-1) * ((v_g[ti] - kv_m) * beta[ti].view(-1, 1)).unsqueeze(1)
                outs.append(torch.einsum("hkv,hk->hv", S, q_g[ti]))
            co = torch.stack(outs, dim=0)  # [T, Hv, Dv]
            # RMSNormGated (plain w * norm(x) * sigmoid(z))
            co_n = co * torch.rsqrt(co.pow(2).mean(-1, keepdim=True) + eps) * sd[la + "norm.weight"]
            co_g = co_n * torch.sigmoid(z[0].float())
            sub = F.linear(co_g.reshape(1, T, -1), sd[la + "out_proj.weight"])
        else:
            sa = lp + "self_attn."
            Hq, Hk, D_ = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
            qg = F.linear(x, sd[sa + "q_proj.weight"]).view(1, T, Hq, 2 * D_)
            q_s, gate = torch.chunk(qg, 2, dim=-1)
            gate = gate.reshape(1, T, Hq * D_)
            k_s = F.linear(x, sd[sa + "k_proj.weight"]).view(1, T, Hk, D_)
            v_s = F.linear(x, sd[sa + "v_proj.weight"]).view(1, T, Hk, D_)
            q_s = rot(_ref_rms(q_s, sd[sa + "q_norm.weight"], eps), cos.unsqueeze(2), sin.unsqueeze(2))
            k_s = rot(_ref_rms(k_s, sd[sa + "k_norm.weight"], eps), cos.unsqueeze(2), sin.unsqueeze(2))
            # Indexer
            nhi, ihd, ratio = cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_compress_ratio
            iqk = F.linear(x, sd[sa + "indexer.index_qk_proj.weight"])
            iq_s, ik_s = torch.split(iqk, [nhi * ihd, ihd], dim=-1)
            iq_s = rot(_ref_rms(iq_s.view(1, T, nhi, ihd), sd[sa + "indexer.q_layernorm.weight"], eps), cos.unsqueeze(2), sin.unsqueeze(2))
            nblk_all = T // ratio
            if nblk_all > 0:
                g_k = ik_s[0, :nblk_all * ratio].view(nblk_all, ratio, ihd).mean(dim=1)
                g_k = _ref_rms(g_k, sd[sa + "indexer.k_layernorm.weight"], eps)
                starts = torch.arange(nblk_all) * ratio
                g_k = rot(g_k, cos[0, starts], sin[0, starts])
            rep = Hq // Hk
            outs = []
            top_b = cfg.indexer_budget // ratio
            for ti in range(T):
                vis = ti + 1
                nb = vis // ratio
                if nb <= top_b:
                    sel = torch.arange(vis)
                else:
                    sc = torch.relu(iq_s[0, ti] @ g_k[:nb].T).sum(dim=0) / math.sqrt(ihd)
                    top = torch.sort(sc, descending=True, stable=True).indices[:top_b]
                    blk = torch.sort(top).values
                    sel = torch.cat([(blk.unsqueeze(-1) * ratio + torch.arange(ratio)).flatten(), torch.arange(nb * ratio, vis)])
                km = k_s[0, sel].transpose(0, 1).repeat_interleave(rep, 0)
                vm = v_s[0, sel].transpose(0, 1).repeat_interleave(rep, 0)
                att = torch.softmax(torch.einsum("hd,hnd->hn", q_s[0, ti], km) * (D_ ** -0.5), dim=-1)
                outs.append(torch.einsum("hn,hnd->hd", att, vm))
            ao = torch.stack(outs, dim=0).reshape(1, T, Hq * D_) * torch.sigmoid(gate)
            sub = F.linear(ao, sd[sa + "o_proj.weight"])
        h = h_in + (sub.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

        x, h_in, inj = _ref_hc_open(h, sd, lp + "mlp_hyper_connection.", hc, H, eps, True)
        mp = lp + "mlp."
        rl = F.linear(x[0], sd[mp + "gate.weight"])
        rp = F.softmax(rl.float(), dim=-1)
        rw, ri = torch.topk(rp, cfg.num_experts_per_tok, dim=-1)
        if cfg.norm_topk_prob:
            rw = rw / rw.sum(dim=-1, keepdim=True)
        w13_all = sd[mp + "experts.gate_up_proj"]
        w2_all = sd[mp + "experts.down_proj"]
        mo = torch.zeros_like(x[0])
        for ti in range(T):
            for ki in range(cfg.num_experts_per_tok):
                e = int(ri[ti, ki])
                g_e, u_e = F.linear(x[0, ti:ti + 1], w13_all[e]).chunk(2, dim=-1)
                mo[ti:ti + 1] += F.linear(F.silu(g_e) * u_e, w2_all[e]) * rw[ti, ki]
        se_g = F.linear(x[0], sd[mp + "shared_expert.gate_proj.weight"])
        se_u = F.linear(x[0], sd[mp + "shared_expert.up_proj.weight"])
        se_o = F.linear(F.silu(se_g) * se_u, sd[mp + "shared_expert.down_proj.weight"])
        se_w = torch.sigmoid(F.linear(x[0], sd[mp + "shared_expert_gate.weight"]))
        sub_m = (mo + se_w * se_o).unsqueeze(0)
        h = h_in + (sub_m.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

    x_end = _ref_hc_open(h, sd, P + "hyper_connection_mixer.", hc, H, eps, False)
    return F.linear(x_end[0], sd["lm_head.weight"])  # [T, vocab]


# ------------------------------------------------------------------ Tests
def test_config_and_arch_registration():
    raw = _tiny_raw_config()
    arch = M.architecture(raw)
    assert arch.name == "qwen4_moe", arch
    assert arch.uses == (), f"qwen4_moe must import no other model family, got uses={arch.uses}"
    cfg = config_from_dict(raw, gen_raw={"eos_token_id": [125, 3]})
    assert cfg.ple_eos_token_id == 3 and cfg.eos_token_ids == [125, 3]
    assert cfg.rotary_dim == 8 and cfg.ple_row_dim == 8 and cfg.ple_zero_layers == (1,)
    assert cfg.gdn_layers == [0, 1, 2] and cfg.qsa_layers == [3]

    # Standalone CausalLM / flat qwen4_moe_text config
    flat = dict(raw["text_config"], architectures=["Qwen4MoeForCausalLM"])
    assert M.architecture(flat).name == "qwen4_moe"
    assert config_from_dict(flat).hidden_size == 64

    # Strict validation rejects unsupported configs
    for bad_key, bad_val in (("tie_word_embeddings", True), ("attention_bias", True), ("hidden_act", "gelu")):
        bad = json.loads(json.dumps(raw))
        bad["text_config"][bad_key] = bad_val
        try:
            config_from_dict(bad)
            raise AssertionError(f"expected ValueError for {bad_key}={bad_val}")
        except ValueError:
            pass
    return "multimodal + flat CausalLM + strict validation + registry ok"


def test_fp32_parity_against_transformers_reference():
    raw = _tiny_raw_config(indexer_budget=8, indexer_ratio=4)
    cfg = config_from_dict(raw)
    sd = _make_tiny_state_dict(cfg, seed=7, dtype=torch.float32, fmt="bf16")
    loaded = N.host_loaded(cfg, sd, dtype=torch.float32)
    model = D.describe(cfg, loaded, device="cpu", max_len=128, dtype=torch.float32)
    rt = Runtime(model, "cpu", 128)

    # 15-token prompt containing EOS (3) at position 5 to exercise BOTH PLE EOS segment reset AND sparse QSA (> 11)!
    prompt = [10, 21, 5, 42, 17, 3, 88, 19, 7, 33, 64, 12, 91, 4, 55]
    extra = [23, 3, 77, 15]
    ref_all = _ref_forward_full(cfg, sd, prompt + extra)

    st = rt.new_state(128)
    lg_pf = rt.prompt(st, prompt, head="all")
    pf_diff = (lg_pf - ref_all[:len(prompt)]).abs().max().item()
    assert pf_diff < 5e-6, f"prefill fp32 max diff {pf_diff:.3e} >= 5e-6"

    max_dec = 0.0
    for j, tok in enumerate(extra):
        lg = rt.decode(tok, st)["logits"][0]
        st.length += 1
        d = (lg - ref_all[len(prompt) + j]).abs().max().item()
        max_dec = max(max_dec, d)
    assert max_dec < 5e-6, f"decode fp32 max diff {max_dec:.3e} >= 5e-6"
    return f"prefill diff={pf_diff:.2e}, decode diff={max_dec:.2e} (< 5e-6 across PLE+EOS+GDN+sparse-QSA+MoE+HC)"


def test_load_time_self_check_all_formats():
    raw = _tiny_raw_config(indexer_budget=8, indexer_ratio=4)
    cfg = config_from_dict(raw)
    prompt = [11, 22, 33, 3, 44, 55, 66, 77, 88, 99, 10, 12, 14]  # 13 tokens -> sparse QSA active!
    results = []
    for label, fmt, ef, hc8 in (
        ("bf16", "bf16", "auto", False),
        ("nvfp4-modelopt", "nvfp4", "auto", False),
        ("fp8-block", "fp8_block", "auto", False),
        ("mxfp8+nvfp4", "mxfp8_nvfp4", "auto", False),
        ("otf-nvfp4+hc-int8", "bf16", "nvfp4", True),
        ("otf-mxfp8", "bf16", "mxfp8", False),
    ):
        sd = _make_tiny_state_dict(cfg, seed=19, dtype=torch.bfloat16, fmt=fmt)
        loaded = N.host_loaded(cfg, sd, dtype=torch.bfloat16, experts_fmt=ef, hc_int8=hc8)
        model = D.describe(cfg, loaded, device="cpu", max_len=128, dtype=torch.bfloat16)
        rt = Runtime(model, "cpu", 128)
        res = self_check(rt, prompt, steps=7, widths=(2, 3, 4, 7), log=None)
        assert res["ok"], f"self_check failed for {label}: {res}"
        results.append(label)
    return f"self_check PASS on {len(results)} formats: {', '.join(results)}"


def test_context_class_border_and_tree_commit():
    raw = _tiny_raw_config(indexer_budget=8, indexer_ratio=4)
    cfg = config_from_dict(raw)
    sd = _make_tiny_state_dict(cfg, seed=31, dtype=torch.bfloat16, fmt="nvfp4")
    loaded = N.host_loaded(cfg, sd, dtype=torch.bfloat16)
    model = D.describe(cfg, loaded, device="cpu", max_len=128, dtype=torch.bfloat16)
    rt = Runtime(model, "cpu", 128)

    # Verify context-class transition at budget + ratio = 12
    qsa_op = next(op for op in model.ops() if isinstance(op, D.Qwen4QSAAttnOp))
    assert qsa_op.ctx_class(11, 128) == 0 and qsa_op.ctx_class(12, 128) > 0

    st = rt.new_state(128)
    rt.prompt(st, [5, 6, 7, 8, 9, 10])  # L=6 (dense)
    snap6 = st.clone()
    # Short -> long past border (6 -> 15)
    lg_short_1 = rt.decode(11, st)["logits"][0].clone()
    st.length += 1
    for tok in [12, 13, 14, 15, 16, 17, 18]:
        rt.decode(tok, st)
        st.length += 1
    assert st.length == 14  # sparse!
    lg_long_1 = rt.decode(19, st)["logits"][0].clone()
    st.length += 1

    # Rewind to 6 -> repeat short & long: must match bitwise (3==1, 4==2)
    st.restore(snap6)
    st.length = 6
    lg_short_2 = rt.decode(11, st)["logits"][0].clone()
    st.length += 1
    assert torch.equal(lg_short_1, lg_short_2), "dense border rewind mismatch"
    for tok in [12, 13, 14, 15, 16, 17, 18]:
        rt.decode(tok, st)
        st.length += 1
    lg_long_2 = rt.decode(19, st)["logits"][0].clone()
    st.length += 1
    assert torch.equal(lg_long_1, lg_long_2), "sparse border rewind mismatch"

    # Non-prefix tree commit (path = [0, 2, 3]) with parked GDN + PLE commit
    L_pre = st.length
    st_ref = rt.new_state(128)
    for k, t in st.sections().items():
        st_ref.sections()[k].copy_(t)
    for (_, t, ax), (_, u, _) in zip(st.views(), st_ref.views()):
        u.narrow(ax, 0, L_pre).copy_(t.narrow(ax, 0, L_pre))
    st_ref.length = L_pre
    toks_branch = [20, 99, 21, 22]
    pars_branch = [-1, 0, 0, 2]
    rt.verify(toks_branch, pars_branch, st)
    rt.commit(st, [0, 2, 3])
    assert rt.parked(st)
    lg_after_tree = rt.decode(25, st)["logits"][0].clone()
    st.length += 1

    for tok in [20, 21, 22]:
        rt.decode(tok, st_ref)
        st_ref.length += 1
    lg_after_ref = rt.decode(25, st_ref)["logits"][0].clone()
    assert torch.equal(lg_after_tree, lg_after_ref), "non-prefix tree commit + parked GDN/PLE mismatch"
    return "dense/sparse border 3==1 & 4==2 + non-prefix tree commit bitwise exact"


def test_ple_tables_and_hashing():
    raw = _tiny_raw_config()
    cfg = config_from_dict(raw)
    ng = PLE.NGramHash.from_config(cfg, ple_index=0)

    # Compare tensor `ids`, Python `ids_one`, tree `ids_tree`, and GPU-style `_gpu_ngram_ids_from_windows`
    seq = [10, 20, 3, 40, 50, 60, 3, 3, 70]
    ctx0 = [ng.eos, ng.eos]
    t_ids = ng.ids(torch.tensor([seq]), torch.tensor([ctx0]))[0]
    py_ids = []
    cur = list(ctx0)
    for tok in seq:
        py_ids.append(ng.ids_one(tok, cur))
        cur = (cur + [tok])[-2:]
    assert t_ids.tolist() == py_ids, "ids != ids_one across EOS boundaries"
    tree_ids = ng.ids_tree(seq, list(range(-1, len(seq) - 1)), ctx0)
    assert tree_ids == py_ids, "ids_tree != ids_one"

    # Verify `_gpu_ngram_ids_from_windows` matches exact shift-ignore-eos for every row
    hist = ctx0 + seq
    wins = torch.tensor([hist[i:i + 3] for i in range(len(seq))], dtype=torch.long)
    gpu_ids = D._gpu_ngram_ids_from_windows(wins, ng, {})
    assert torch.equal(gpu_ids, t_ids), "_gpu_ngram_ids_from_windows != ids"

    # Write sharded FP8 safetensors table and verify warm + cold == InMemoryNGramTable
    from safetensors.torch import save_file
    tmp = tempfile.mkdtemp(prefix="qwen4-ple-")
    try:
        g = torch.Generator().manual_seed(99)
        total_rows = 256
        row_dim = 16
        raw_f = torch.randn((total_rows, row_dim), generator=g) * 0.5
        sc = float(raw_f.abs().amax().item() / 448.0)
        q_fp8 = (raw_f / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        in_mem = PLE.InMemoryNGramTable(q_fp8, weight_scale=sc)

        shards_spec = []
        for s in range(4):
            fpath = os.path.join(tmp, f"ple_s{s}.safetensors")
            k = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
            save_file({k: q_fp8[s * 64:(s + 1) * 64].contiguous()}, fpath)
            shards_spec.append((fpath, k))

        warm = PLE.ShardedSafetensorsNGramTable(shards_spec, weight_scale=sc, mode="warm")
        cold = PLE.ShardedSafetensorsNGramTable(shards_spec, weight_scale=sc, mode="cold", cache_gb=0.01)
        try:
            q_idx = torch.tensor([[0, 63, 64, 127, 200, 255], [5, 70, 130, 195, 250, 1]], dtype=torch.long)
            ref = in_mem.fetch(q_idx, "cpu", torch.bfloat16)
            got_w = warm.fetch(q_idx, "cpu", torch.bfloat16)
            got_c1 = cold.fetch(q_idx, "cpu", torch.bfloat16)
            got_c2 = cold.fetch(q_idx, "cpu", torch.bfloat16)  # cache hit
            assert torch.equal(ref, got_w), "warm mmap mismatch"
            assert torch.equal(ref, got_c1) and torch.equal(ref, got_c2), "cold pread/CLOCK mismatch"
            assert len(warm.resident_files()) == 4 and cold.resident_files() == []
            assert cold._cache.hits >= q_idx.numel()
        finally:
            warm.close()
            cold.close()

        # Verify EXL3-K4 row_dim=128 trellis decode against direct bit-level reference
        row_dim_exl, K_exl, H_exl = 128, 4, 16
        words = 1 + (row_dim_exl * K_exl) // 16  # 33 int16 words
        packed = torch.randint(-32768, 32767, (2, H_exl, words), generator=g, dtype=torch.int16)
        # Set scale word 0 to finite positive fp16
        scales_fp16 = torch.full((2, H_exl), 0.25, dtype=torch.float16).view(torch.int16)
        packed[..., 0] = scales_fp16
        bias = torch.randn((H_exl, row_dim_exl), generator=g) * 0.05
        cb = PLE.mul1_codebook("cpu")
        decoded = PLE.decode_exl3_ngram_rows(packed, K_exl, row_dim_exl, bias, cb, dtype=torch.float32)
        assert decoded.shape == (2, H_exl * row_dim_exl) and torch.isfinite(decoded).all()
        # Cross-check element (0, 0, 0) manually
        ring_u = (packed[0, 0, 1:].to(torch.int32) & 0xFFFF).tolist()
        bit_stream = [(ring_u[b // 16] >> (b % 16)) & 1 for b in range(row_dim_exl * K_exl)]
        st0 = 0
        for m in range(16):
            bit_pos = (((0 - m // K_exl) % row_dim_exl) * K_exl) + (m % K_exl)
            st0 |= bit_stream[bit_pos] << m
        want0 = float(cb[st0].item()) * 0.25 + float(bias[0, 0].item())
        assert abs(float(decoded[0, 0].item()) - want0) < 1e-5
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return "NGramHash (EOS/tree/GPU), sharded FP8 warm+cold, and EXL3-K4 row_dim=128 ok"


def test_cache_tier_snapshot_restore_exact():
    raw = _tiny_raw_config(indexer_budget=8, indexer_ratio=4)
    cfg = config_from_dict(raw)
    sd = _make_tiny_state_dict(cfg, seed=53, dtype=torch.bfloat16, fmt="nvfp4")
    loaded = N.host_loaded(cfg, sd, dtype=torch.bfloat16)
    model = D.describe(cfg, loaded, device="cpu", max_len=128, dtype=torch.bfloat16)
    rt = Runtime(model, "cpu", 128)

    prompt = [7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]  # 14 tokens (sparse QSA)
    st1 = rt.new_state(128)
    rt.prompt(st1, prompt)
    rt.verify([21, 22], [-1, 0], st1)
    rt.commit(st1, [0, 1])
    rt.flush(st1)  # land parked GDN before snapshot
    L = st1.length

    # Copy ONLY sections() and views()[:L] (exact GenericState cache-tier contract) into fresh st2
    st2 = rt.new_state(128)
    for k, t in st1.sections().items():
        st2.sections()[k].copy_(t)
    for (_, t, ax), (_, u, _) in zip(st1.views(), st2.views()):
        u.narrow(ax, 0, L).copy_(t.narrow(ax, 0, L))
    st2.length = L

    for tok in [23, 24, 25]:
        lg1 = rt.decode(tok, st1)["logits"][0].clone()
        st1.length += 1
        lg2 = rt.decode(tok, st2)["logits"][0].clone()
        st2.length += 1
        assert torch.equal(lg1, lg2), f"restored continuation diverged at tok={tok}"
    return "GenericState snapshot/restore (GDN + PLE + sparse QSA) bitwise exact"


def test_dflash2_causal_attention_taps_and_selector():
    # 1. Verify causal vs non-causal masking in dflash2_gqa_attn
    g = torch.Generator().manual_seed(11)
    B, nh, nkv, blk, D_d, W_ctx = 1, 4, 2, 8, 16, 32
    q = torch.randn((B, nh, blk, D_d), generator=g)
    ck = torch.randn((B, nkv, W_ctx, D_d), generator=g)
    cv = torch.randn((B, nkv, W_ctx, D_d), generator=g)
    bk = torch.randn((B, nkv, blk, D_d), generator=g)
    bv = torch.randn((B, nkv, blk, D_d), generator=g)
    ok = torch.zeros((B, blk, W_ctx), dtype=torch.bool)
    ok[:, :, :5] = True

    out_c1 = DF2.dflash2_gqa_attn(q, ck, cv, bk, bv, ok, is_causal=True)
    # Perturb future block slot 7: causal rows 0..6 must be 100% unchanged; non-causal rows MUST change!
    bk2 = bk.clone()
    bv2 = bv.clone()
    bk2[:, :, 7, :] += 5.0
    bv2[:, :, 7, :] += 5.0
    out_c2 = DF2.dflash2_gqa_attn(q, ck, cv, bk2, bv2, ok, is_causal=True)
    assert torch.allclose(out_c1[:7], out_c2[:7], atol=1e-6), "causal DFlash2 leaked future block token!"
    out_nc1 = DF2.dflash2_gqa_attn(q, ck, cv, bk, bv, ok, is_causal=False)
    out_nc2 = DF2.dflash2_gqa_attn(q, ck, cv, bk2, bv2, ok, is_causal=False)
    assert (out_nc1[:7] - out_nc2[:7]).abs().max().item() > 1e-3, "non-causal DFlash2 should see slot 7"

    # 2. End-to-end target tap + Qwen4DFlash2Model + Qwen4DFlash2Head
    raw = _tiny_raw_config(num_layers=4)
    cfg = config_from_dict(raw)
    sd = _make_tiny_state_dict(cfg, seed=71, dtype=torch.bfloat16, fmt="bf16")
    loaded = N.host_loaded(cfg, sd, dtype=torch.bfloat16)
    tap_layers = (1, 2)
    model = D.describe(cfg, loaded, device="cpu", max_len=128, dtype=torch.bfloat16, tap_layers=tap_layers)
    rt = Runtime(model, "cpu", 128)
    st = rt.new_state(128)

    d_raw = {
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": cfg.hidden_size,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": cfg.vocab_size,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "sliding_window": 32,
        "is_causal": True,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "dflash_config": {
            "block_size": 8,
            "target_layer_ids": list(tap_layers),
            "mask_token_id": 127,
            "conv_kernel_size": 2,
            "conv_group_size": 8,
            "selector_rank": 16,
            "selector_top_k": 4,
            "output_multiplier": 1.0,
            "final_logit_softcapping": None,
        },
    }
    dcfg = DF2.Qwen4DFlash2Config(d_raw)
    dt = torch.bfloat16
    H = dcfg.hidden_size
    Wd = {
        "fc.weight": _rand((H, len(tap_layers) * H), g, 0.08, dt),
        "hidden_norm.weight": torch.ones(H, dtype=dt),
        "norm.weight": torch.ones(H, dtype=dt),
        "candidate_selector.hidden_projection.weight": _rand((dcfg.selector_rank, H), g, 0.08, dt),
        "candidate_selector.predecessor_codebook": _rand((dcfg.vocab_size, dcfg.selector_rank), g, 0.08, dt),
        "candidate_selector.successor_codebook": _rand((dcfg.vocab_size, dcfg.selector_rank), g, 0.08, dt),
    }
    for i in range(dcfg.num_hidden_layers):
        p = f"layers.{i}"
        Wd[f"{p}.input_layernorm.weight"] = torch.ones(H, dtype=dt)
        Wd[f"{p}.post_attention_layernorm.weight"] = torch.ones(H, dtype=dt)
        Wd[f"{p}.self_attn.q_proj.weight"] = _rand((dcfg.num_attention_heads * dcfg.head_dim, H), g, 0.08, dt)
        Wd[f"{p}.self_attn.k_proj.weight"] = _rand((dcfg.num_key_value_heads * dcfg.head_dim, H), g, 0.08, dt)
        Wd[f"{p}.self_attn.v_proj.weight"] = _rand((dcfg.num_key_value_heads * dcfg.head_dim, H), g, 0.08, dt)
        Wd[f"{p}.self_attn.o_proj.weight"] = _rand((H, dcfg.num_attention_heads * dcfg.head_dim), g, 0.08, dt)
        Wd[f"{p}.self_attn.q_norm.weight"] = torch.ones(dcfg.head_dim, dtype=dt)
        Wd[f"{p}.self_attn.k_norm.weight"] = torch.ones(dcfg.head_dim, dtype=dt)
        Wd[f"{p}.mlp.gate_proj.weight"] = _rand((dcfg.intermediate_size, H), g, 0.08, dt)
        Wd[f"{p}.mlp.up_proj.weight"] = _rand((dcfg.intermediate_size, H), g, 0.08, dt)
        Wd[f"{p}.mlp.down_proj.weight"] = _rand((H, dcfg.intermediate_size), g, 0.08, dt)
        for cname in ("attention_conv", "mlp_conv"):
            bk_w = torch.zeros((2, dcfg.conv_kernel_size, H), dtype=dt)
            bk_w[:, 0, :] = 1.0
            Wd[f"{p}.{cname}.base_kernel"] = bk_w
            Wd[f"{p}.{cname}.kernel_projection.weight"] = _rand(
                (2 * dcfg.conv_kernel_size * dcfg.num_groups, H), g, 0.05, dt
            )

    srv_stub = type("SrvStub", (), {"st": st, "kv": st, "fn": rt})()
    DF2._attach_taps(srv_stub, tap_layers, H, torch.device("cpu"), dt)
    df_model = DF2.Qwen4DFlash2Model(
        dcfg, Wd, loaded.W["embed_tokens.weight"], lambda r: F.linear(r, loaded.W["lm_head.weight"])
    )
    head = DF2.Qwen4DFlash2Head(srv_stub, df_model, tap_layers, graph=False)

    rt.prompt(st, [10, 11, 12, 13, 14, 15])
    assert st.taps.hi[1] == 6 and st.taps.hi[2] == 6
    head.launch(None, [15])
    toks, probs = head.read()
    assert len(toks) == 7 and len(probs) == 7
    for pair_t, pair_p in zip(toks, probs):
        assert len(pair_t) == 2 and 0 <= pair_t[0] < cfg.vocab_size
        assert 0.0 <= pair_p[1] <= pair_p[0] <= 1.0 + 1e-5
    head.resume(4)
    assert head.fed == 4 and head.st.length == 4
    head.reset()
    assert head.st.length == 0 and head.fed == 0
    return "causal DFlash2 masking, HC-mean TapSink, rank-16 selector, and head protocol ok"


def test_mtp_head_fusion_and_protocol():
    raw = _tiny_raw_config(num_layers=4)
    cfg = config_from_dict(raw)
    sd = _make_tiny_state_dict(cfg, seed=83, dtype=torch.float32, fmt="bf16", include_mtp=True)
    loaded = N.host_loaded(cfg, sd, dtype=torch.float32)
    model = D.describe(cfg, loaded, device="cpu", max_len=128, dtype=torch.float32)
    rt = Runtime(model, "cpu", 128)
    st = rt.new_state(128)
    srv_stub = type("SrvStub", (), {"st": st, "kv": st, "fn": rt, "max_len": 128})()

    name, head = MTP.build_mtp_head(srv_stub, cfg, loaded, depth=2)
    assert name == "mtp" and head.depth == 2

    # Check exact MTP fusion equation vs `qwen4_exp_mtp.py`
    tok_t = torch.tensor([9, 14])
    hc_in = torch.randn((2, cfg.hc_hidden_size), dtype=torch.float32)
    got_f = head._fuse(tok_t, hc_in)
    e = F.embedding(tok_t, sd["model.language_model.embed_tokens.weight"])
    e = F.linear(_ref_rms(e, sd["mtp.pre_fc_norm_embedding.weight"], cfg.rms_norm_eps), sd["mtp.fc_embedding.weight"])
    hn = _ref_rms(hc_in, sd["mtp.pre_fc_norm_hidden.weight"], cfg.rms_norm_eps).view(2, cfg.hc_count, cfg.hidden_size)
    want_f = (e.unsqueeze(-2) + F.linear(hn, sd["mtp.fc_hidden.weight"])).reshape(2, cfg.hc_hidden_size)
    assert (got_f - want_f).abs().max().item() < 1e-6, "MTP fusion mismatch"

    # Run prefill -> hc_sink records pre-mixer 4-stream HC -> prime -> launch -> read -> resume -> reset
    rt.prompt(st, [4, 5, 6, 7, 8])
    assert st.hc_sink.hi == 5
    head.prime(None, [5, 6, 7])
    assert head.st.length == 3
    head.launch(None, [8])
    toks, probs = head.read()
    assert len(toks) == 2 and len(probs) == 2 and head.st.length == 4
    assert len(head.views()) == 3
    head.resume(2)
    assert head.st.length == 2
    head.reset()
    assert head.st.length == 0
    return "MTP fusion (< 1e-6), HCSink capture, depth=2 launch/read/views/resume ok"


def test_tokenizer_effort_and_xml_tools():
    from server.api import toolformats

    # 1. Verify Qwen4 EffortSpec maps medium->high and accepts only Qwen4 template words
    assert EFFORT.word("medium") == "high"
    assert EFFORT.word("max") == "xhigh"
    assert EFFORT.word("minimal") == "low"
    assert EFFORT.word("none") == "off"
    assert EFFORT.word("off") == "off"
    assert EFFORT.default is None
    assert SERVE_SPEC.tool_format == "xml"

    # 2. Verify Qwen4TokenizerWrapper tag preservation + message/kwargs normalization
    class _FakeTok:
        def __init__(self):
            self.vocab = {
                "<|endoftext|>": 1, "<|im_start|>": 2, "<|im_end|>": 3, "<|MASK|>": 4,
                "<think>": 5, "</think>": 6, "<tool_call>": 7, "</tool_call>": 8,
                "hi": 9,
            }
            self.inv = {v: k for k, v in self.vocab.items()}
            self.all_special_tokens = list(self.vocab.keys())[:-1]
            self.all_special_ids = [self.vocab[k] for k in self.all_special_tokens]
            self.eos_token_id = [3, 1]
            self.last_call = None

        def __len__(self):
            return len(self.vocab)

        def get_vocab(self):
            return dict(self.vocab)

        def decode(self, ids, skip_special_tokens=False, **kw):
            sp = set(self.all_special_ids) if skip_special_tokens else set()
            return "".join(self.inv[int(i)] for i in ids if int(i) not in sp)

        def apply_chat_template(self, messages, **kw):
            self.last_call = (messages, kw)
            return "rendered"

    raw_tok = _FakeTok()
    wrap = Qwen4TokenizerWrapper(raw_tok)
    # Plain tokenizer strips <think> and <tool_call>; wrapper preserves them while dropping <|im_start|>/<|im_end|>/<|MASK|>!
    ids = [2, 5, 9, 6, 7, 9, 8, 4, 3, 1]
    assert wrap.decode(ids, skip_special_tokens=True) == "<think>hi</think><tool_call>hi</tool_call>"
    assert wrap.decode(ids, skip_special_tokens=False) == "<|im_start|><think>hi</think><tool_call>hi</tool_call><|MASK|><|im_end|><|endoftext|>"

    # Normalize JSON string tool_calls arguments + conflicting thinking/effort kwargs
    msgs = [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "calc", "arguments": '{"x": 2}'}}]}]
    wrap.apply_chat_template(msgs, enable_thinking=False, reasoning_effort="medium")
    norm_msgs, norm_kw = raw_tok.last_call
    assert norm_msgs[0]["tool_calls"][0]["function"]["arguments"] == {"x": 2}
    assert norm_kw["reasoning_effort"] == "off"

    wrap.apply_chat_template([{"role": "user", "content": "hi"}], enable_thinking=True, reasoning_effort="medium")
    assert raw_tok.last_call[1]["reasoning_effort"] == "high"

    # Strict `Qwen4Tokenizer` raises on unknown kwargs like `tool_choice`; wrapper must strip them cleanly.
    class Qwen4Tokenizer(_FakeTok):
        def apply_chat_template(
            self, conversation, tools=None, add_generation_prompt=True, tokenize=False,
            enable_thinking=None, reasoning_effort=None, **kw,
        ):
            if kw:
                raise TypeError(f"unsupported apply_chat_template arguments: {', '.join(sorted(kw))}")
            self.last_call = (conversation, {"tools": tools, "enable_thinking": enable_thinking, "reasoning_effort": reasoning_effort})
            return "strict-rendered"

    strict_tok = Qwen4Tokenizer()
    strict_wrap = Qwen4TokenizerWrapper(strict_tok)
    out_strict = strict_wrap.apply_chat_template(
        [{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "ping"}}],
        tool_choice="auto",
        enable_thinking=False,
        reasoning_effort="medium",
    )
    assert out_strict == "strict-rendered" and strict_tok.last_call[1]["reasoning_effort"] == "off"
    assert strict_tok.last_call[1]["enable_thinking"] is False and strict_tok.last_call[1]["tools"] is not None

    # 3. Verify real `xml` toolformat parser on Qwen4 tool-call output
    from server.api import toolcall
    sample = "<tool_call>\n<function=get_weather>\n<parameter=city>\nBerlin\n</parameter>\n<parameter=units>\ncelsius\n</parameter>\n</function>\n</tool_call>"
    rest, calls = toolcall.parse_tool_calls(sample)
    assert len(calls) == 1 and calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Berlin", "units": "celsius"} and rest == ""
    return "EffortSpec, tag preservation, JSON-arg/effort normalization, and xml tool parser ok"


def test_qsa_pool_view_power2_buckets_and_dtype_norm():
    """Verify QSA pool is a View (automatic cache/image restore), power-of-2 bitonic buckets,
    graph-safe qsa_pidx sink invariant, and mixed fp32-norm/bf16-A_log normalization on load."""
    from engine.methods.passes import stage as ST
    from engine.models.qwen4_moe import describe as D
    from engine.models.qwen4_moe import names as N

    # 1. Mixed-dtype normalization: fp32 norms + bf16 A_log/dt_bias in a bf16 checkpoint
    cfg = config_from_dict(_tiny_raw_config())
    sd = _make_tiny_state_dict(cfg, dtype=torch.bfloat16, seed=71)
    sd["model.language_model.layers.0.linear_attn.norm.weight"] = sd["model.language_model.layers.0.linear_attn.norm.weight"].float()
    sd["model.language_model.layers.0.linear_attn.A_log"] = sd["model.language_model.layers.0.linear_attn.A_log"].bfloat16()
    sd["model.language_model.layers.0.linear_attn.dt_bias"] = sd["model.language_model.layers.0.linear_attn.dt_bias"].bfloat16()
    sd["model.language_model.layers.0.attn_hyper_connection.hc_norm.weight"] = sd["model.language_model.layers.0.attn_hyper_connection.hc_norm.weight"].float()
    sd["model.language_model.layers.3.self_attn.q_norm.weight"] = sd["model.language_model.layers.3.self_attn.q_norm.weight"].float()
    sd["model.language_model.hyper_connection_mixer.hc_norm.weight"] = sd["model.language_model.hyper_connection_mixer.hc_norm.weight"].float()
    loaded = N.host_loaded(cfg, sd, dtype=torch.bfloat16)
    assert loaded.W["layers.0.linear_attn.norm.weight"].dtype == torch.bfloat16
    assert loaded.W["layers.0.linear_attn.A_log"].dtype == torch.float32
    assert loaded.W["layers.0.linear_attn.dt_bias"].dtype == torch.float32
    assert loaded.W["layers.0.attn_hyper_connection.hc_norm.weight"].dtype == torch.bfloat16
    assert loaded.W["layers.3.self_attn.q_norm.weight"].dtype == torch.bfloat16
    assert loaded.W["hyper_connection_mixer.hc_norm.weight"].dtype == torch.bfloat16

    # 2. QSA pool is declared as a View (not held), commit_graph is True, and Qwen4ImageRows subclasses ImageRows
    from engine.methods.ops.image_rows import ImageRows
    model = D.describe(cfg, loaded, device="cpu", max_len=128, dtype=torch.bfloat16)
    assert any(isinstance(op, ImageRows) for op in model.ops()), "Qwen4ImageRows must subclass ImageRows"
    qsa_op = next(s.op for s in model.sites if isinstance(s.op, D.Qwen4QSAAttnOp))
    assert qsa_op.commit_graph is True, "Qwen4QSAAttnOp must have commit_graph=True"
    decl = qsa_op.state(128)
    view_names = [v.name for v in decl.views]
    assert qsa_op.pool_key in view_names and len(decl.held) == 0, (view_names, decl.held)

    # 3. Power-of-2 ctx_class buckets <= 8192 (fast bitonic sort) + 4096 steps > 8192 (radix select)
    full_cfg = config_from_dict(_tiny_raw_config(indexer_budget=2048, indexer_ratio=4))
    qsa_full = D.Qwen4QSAAttnOp(
        3, full_cfg, qsa_op.qkv, qsa_op.o_proj, qsa_op.index_qk,
        qsa_op.qw, qsa_op.kw, qsa_op.qln, qsa_op.kln, qsa_op.cos, qsa_op.sin, torch.bfloat16,
    )
    assert qsa_full.ctx_class(2051, 262144) == 0
    assert qsa_full.ctx_class(2052, 262144) == 1024
    assert qsa_full.ctx_class(4096, 262144) == 1024
    assert qsa_full.ctx_class(4100, 262144) == 2048
    assert qsa_full.ctx_class(8200, 262144) == 4096
    assert qsa_full.ctx_class(16400, 262144) == 8192
    assert qsa_full.ctx_class(32772, 262144) == 12288

    # 4. Graph-safe qsa_pidx invariant across all L: boundary -> L // 4, non-boundary -> L (never corrupts [0, L//4))
    cols = D._qsa_own_cols(4)
    for L in list(range(0, 20)) + [2047, 2048, 2049, 2050, 2051, 2052]:
        w = ST.walk([1], [-1], L, delta=0)
        pidx = int(cols["qsa_pidx"].fill(w)[0])
        if (L + 1) % 4 == 0:
            assert pidx == L // 4, (L, pidx)
        else:
            assert pidx == L and (L == 0 or pidx > L // 4), (L, pidx)
    return "QSA pool View, power-of-2 buckets, qsa_pidx invariant, and norm/GDN dtype norm ok"


def test_dflash2_head_reset_clears_staircut_carryover():
    from engine.methods.staircut import PriceModel, StairCut
    from engine.models.qwen4_moe.dflash2_head import Qwen4DFlash2Head

    prices = PriceModel.from_doc({
        "0": {"chain": {"1": 19.7, "4": 24.9}, "plain": {"1": 19.2}, "spec": {"1": 14.0}},
        "1024": {"chain": {"1": 19.8, "4": 25.1}, "plain": {"1": 19.3}, "spec": {"1": 14.3}},
        "4096": {"chain": {"1": 20.1, "4": 25.5}, "plain": {"1": 19.6}, "spec": {"1": 14.5}},
    })
    cut = StairCut(prices, siblings=False)
    head = object.__new__(Qwen4DFlash2Head)
    head.st = type("St", (), {"length": 42})()
    head.tag = torch.zeros(8, dtype=torch.long)
    head.fed = 42
    head.gen = 7
    head._cut_ref = cut

    # Simulate latched StairCut.skip() after a slow sampled prose turn at cls=0 and cls=1024,
    # plus an extreme drift (spec=26.0) and a long-context cls=4096 (left untouched).
    cut.plain[0] = 19.25
    cut.rounds[0] = [39.2, 2.0]   # spec = 19.6 > 19.25
    cut.spec[0] = 19.6
    cut.skipped[0] = 25
    cut.probe[0] = 128
    cut.plain_turns[0] = 2

    cut.plain[1024] = 19.3
    cut.rounds[1024] = [52.0, 2.0]  # extreme drift: 0.5*(26 + 14.3) = 20.15 > 19.3 -> clamped
    cut.spec[1024] = 26.0
    cut.skipped[1024] = 50
    cut.probe[1024] = 256

    cut.plain[4096] = 19.6
    cut.rounds[4096] = [41.0, 2.0]
    cut.spec[4096] = 20.5
    cut.skipped[4096] = 9
    cut.probe[4096] = 64

    head.reset()
    assert head.st.length == 0 and head.fed == 0 and head.gen is None and int(head.tag.max()) == -1
    assert cut.spec[0] <= cut.plain_ms(0), cut.spec[0]
    assert cut.spec[1024] <= cut.plain_ms(1024), cut.spec[1024]
    assert 0 not in cut.skipped and 0 not in cut.probe and 0 not in cut.plain_turns
    assert 1024 not in cut.skipped and 1024 not in cut.probe
    assert cut.skip(0) is False and cut.skip(1024) is False, "fresh request must probe immediately"
    assert cut.spec[4096] == 20.5 and cut.probe[4096] == 64, "long-context cls > 2048 untouched"

    # Frozen cut must stay untouched
    cut.frozen = True
    cut.rounds[0] = [40.0, 2.0]
    cut.spec[0] = 20.0
    cut.skipped[0] = 11
    cut.probe[0] = 64
    head.reset()
    assert cut.spec[0] == 20.0 and cut.skipped[0] == 11 and cut.probe[0] == 64
    return "DFlash2 reset clears short/medium StairCut carryover and respects frozen=True"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
