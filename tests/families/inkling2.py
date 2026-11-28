"""Synthetic tiny Inkling 2 (looped & non-looped) models for CPU unit, parity & self-check tests."""

from __future__ import annotations

import torch

from engine.models.inkling2.config import Inkling2Config, config_from_dict
from engine.models.inkling2.names import LoadedInkling2, host_loaded


def tiny_dict(loop: bool = True, vocab: int = 128, unpadded_vocab: int = 120) -> dict:
    """4 physical layers (1 prelude, 2 core loop x3 passes = 6 core visits, 1 coda -> 8 logical visits when looped).
    Layer 1 is global (`full_attention`), layers 0, 2, 3 are sliding (`sliding_window_size=8`)."""
    txt = {
        "hidden_size": 32,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "swa_num_attention_heads": 4,
        "swa_num_key_value_heads": 2,
        "swa_head_dim": 8,
        "sliding_window_size": 8,
        "rel_extent": 8,
        "d_rel": 4,
        "conv_kernel_size": 4,
        "sconv_kernel_size": 4,
        "n_layers_per_attn_res_block": 1,
        "attn_res_normalize_values": True,
        "qk_l2_clip_threshold": 22.627416997969522,
        "rel_l2_clip_threshold": 8.0,
        "log_scaling_alpha": 0.1,
        "log_scaling_n_floor": 4,
        "rms_norm_eps": 1e-6,
        "n_routed_experts": 4,
        "moe_intermediate_size": 16,
        "num_experts_per_tok": 2,
        "routed_scaling_factor": 8.0,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "final_logit_softcapping": 30.0,
        "vocab_size": vocab,
        "unpadded_vocab_size": unpadded_vocab,
        "max_position_embeddings": 512,
        "local_layer_ids": [0, 2, 3],
        "eos_token_id": 1,
    }
    if loop:
        txt["loop_config"] = {
            "core_start": 1,
            "core_end": 3,
            "num_passes": 3,
            "gate_rank": 8,
            "is_varloop": False,
        }
    return {
        "model_type": "inkling2_loop" if loop else "inkling2",
        "architectures": ["Inkling2LoopForConditionalGeneration" if loop else "Inkling2ForConditionalGeneration"],
        "text_config": txt,
    }


def make_weights(cfg: Inkling2Config, seed: int = 42, dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    H = cfg.hidden_size
    V = cfg.padded_vocab_size
    Vu = cfg.unpadded_vocab_size
    I = cfg.moe_intermediate_size
    E = cfg.n_routed_experts
    k = cfg.conv_kernel_size

    def rn(*shape, scale: float = 0.08, dt: torch.dtype = dtype):
        return (torch.randn(*shape, generator=g, dtype=torch.float32) * scale).to(dt)

    w: dict[str, torch.Tensor] = {
        "embed_tokens.weight": rn(V, H, scale=0.2),
        "embed_tokens.embed_norm.weight": torch.ones(H, dtype=dtype),
        "norm.weight": torch.ones(H, dtype=dtype),
        "final_input.query": rn(H, scale=0.1, dt=torch.float32),
        "lm_head.weight": rn(Vu, H, scale=0.15),
    }
    if cfg.loop_config:
        n_core = len(cfg.loop_core)
        w["message_input.query"] = rn(n_core, 4, H, scale=0.1, dt=torch.float32)

    for li in range(cfg.num_hidden_layers):
        p = f"layers.{li}."
        sa = p + "self_attn."
        glob = cfg.is_global(li)
        hq = cfg.num_attention_heads if glob else cfg.swa_num_attention_heads
        hk = cfg.num_key_value_heads if glob else cfg.swa_num_key_value_heads
        D = cfg.head_dim if glob else cfg.swa_head_dim
        rext = cfg.rel_extent if glob else cfg.sliding_window_size

        if li > 0:
            qshape = (3, H) if glob else (H,)
            w[p + "attention_input.query"] = rn(*qshape, scale=0.1, dt=torch.float32)
        w[p + "mlp_input.query"] = rn(H, scale=0.1, dt=torch.float32)
        if glob:
            w[p + "q_input_layernorm.weight"] = torch.ones(H, dtype=dtype)
            w[p + "k_input_layernorm.weight"] = torch.ones(H, dtype=dtype)
            w[p + "v_input_layernorm.weight"] = torch.ones(H, dtype=dtype)
        else:
            w[p + "input_layernorm.weight"] = torch.ones(H, dtype=dtype)
        w[p + "post_attention_layernorm.weight"] = torch.ones(H, dtype=dtype)
        w[p + "post_attention_convolution.conv1d.weight"] = rn(H, 1, k, scale=0.1, dt=torch.float32)
        w[p + "post_mlp_convolution.conv1d.weight"] = rn(H, 1, k, scale=0.1, dt=torch.float32)

        w[sa + "q_proj.linear.weight"] = rn(hq * D, H)
        w[sa + "q_proj.norm.scale"] = torch.ones(hq, D, dtype=dtype)
        w[sa + "k_proj.linear.weight"] = rn(hk * D, H)
        w[sa + "v_proj.linear.weight"] = rn(hk * D, H)
        if glob:
            w[sa + "k_proj.sconv.static_weight"] = rn(k, hk * D, scale=0.1)
            w[sa + "k_proj.sconv.weight_proj.weight"] = rn(hk * k, H, scale=0.1)
            w[sa + "v_proj.sconv.static_weight"] = rn(k, hk * D, scale=0.1)
            w[sa + "v_proj.sconv.weight_proj.weight"] = rn(hk * k, H, scale=0.1)
        else:
            w[sa + "k_proj.sconv.conv1d.weight"] = rn(hk * D, 1, k, scale=0.1, dt=torch.float32)
            w[sa + "v_proj.sconv.conv1d.weight"] = rn(hk * D, 1, k, scale=0.1, dt=torch.float32)

        w[sa + "o_proj.gate_proj.weight"] = rn(hq * D, H)
        w[sa + "o_proj.linear.weight"] = rn(H, hq * D)
        w[sa + "sink_proj.weight"] = rn(hq, H, scale=0.1)
        w[sa + "relative_position_bias.linear.weight"] = rn(hq * cfg.d_rel, H)
        w[sa + "relative_position_bias.norm.scale"] = torch.ones(hq, cfg.d_rel, dtype=dtype)
        w[sa + "relative_position_bias.proj"] = rn(cfg.d_rel, rext, scale=0.1)

        if li in cfg.loop_core:
            r = cfg.loop_gate_rank
            for kind in ("q", "k", "v", "mlp"):
                mp = f"{p}{kind}_message_gate."
                w[mp + "down_proj.weight"] = rn(r, 2 * H, scale=0.1, dt=dtype)
                w[mp + "forget_gate_proj.weight"] = rn(H, r, scale=0.1, dt=torch.float32)
                w[mp + "message_gate_proj.weight"] = rn(H, r, scale=0.1, dt=torch.float32)

        w[p + "mlp.gate.weight"] = rn(E, H, scale=0.1, dt=torch.float32)
        w[p + "mlp.gate.e_score_correction_bias"] = torch.zeros(E, dtype=torch.float32)
        w[p + "mlp.experts.gate_up_proj"] = rn(E, 2 * I, H)
        w[p + "mlp.experts.down_proj"] = rn(E, H, I)
    return w


def build_tiny(loop: bool = True, dtype: torch.dtype = torch.float32) -> tuple[Inkling2Config, LoadedInkling2, dict]:
    cfg = config_from_dict(tiny_dict(loop=loop))
    raw = make_weights(cfg, dtype=dtype)
    return cfg, host_loaded(cfg, raw), raw
