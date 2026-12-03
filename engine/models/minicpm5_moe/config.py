"""MiniCPM5-MoE (`minicpm5_moe`) checkpoint configuration parser."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from engine.config import resolve_snapshot

FAMILY_TYPES = ("minicpm5_moe",)
ARCHITECTURES = ("MiniCPM5MoEForCausalLM", "MiniCPM5MoeForCausalLM")


@dataclass
class MiniCPM5MoeConfig:
    path: str
    model_type: str
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    moe_intermediate_size: int
    n_routed_experts: int
    n_shared_experts: int
    num_experts_per_tok: int
    first_k_dense_replace: int
    routed_scaling_factor: float
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    vocab_size: int
    use_gated_attention: bool
    eos_token_id: int
    eos_token_ids: list[int] = field(default_factory=list)
    bos_token_id: int | None = 0
    pad_token_id: int | None = 1
    n_group: int = 1
    topk_group: int = 1
    norm_topk_prob: bool = True
    quantization_config: dict | None = None

    def is_dense(self, layer_idx: int) -> bool:
        return int(layer_idx) < self.first_k_dense_replace

    @property
    def moe_layers(self) -> list[int]:
        return [i for i in range(self.num_hidden_layers) if not self.is_dense(i)]

    @property
    def shared_intermediate_size(self) -> int:
        return self.moe_intermediate_size * self.n_shared_experts


def config_from_dict(raw: dict, path: str = "") -> MiniCPM5MoeConfig:
    """Parse and strictly validate a `minicpm5_moe` config.json mapping."""
    mt = str(raw.get("model_type") or "")
    if mt != "minicpm5_moe":
        raise ValueError(f"model_type {mt!r} is not 'minicpm5_moe'")
    hidden_act = str(raw.get("hidden_act", "silu"))
    if hidden_act != "silu":
        raise ValueError(f"unsupported hidden_act {hidden_act!r} (expected 'silu')")
    if not bool(raw.get("use_gated_attention", True)):
        raise ValueError("use_gated_attention=False is not implemented")
    if bool(raw.get("attention_bias", False)):
        raise ValueError("attention_bias=True is not implemented")
    if bool(raw.get("use_qk_norm", False)):
        raise ValueError("use_qk_norm=True is not implemented")
    if bool(raw.get("tie_word_embeddings", False)):
        raise ValueError("tie_word_embeddings=True is not implemented")
    if raw.get("rope_scaling") is not None:
        raise ValueError(f"rope_scaling {raw.get('rope_scaling')!r} is not implemented")
    if float(raw.get("partial_rotary_factor", 1.0)) != 1.0:
        raise ValueError(f"partial_rotary_factor {raw.get('partial_rotary_factor')!r} != 1.0")
    n_group = int(raw.get("n_group", 1))
    topk_group = int(raw.get("topk_group", 1))
    if n_group != 1 or topk_group != 1:
        raise ValueError(f"grouped routing (n_group={n_group}, topk_group={topk_group}) is not expected for minicpm5_moe")
    norm_topk_prob = bool(raw.get("norm_topk_prob", True))
    if not norm_topk_prob:
        raise ValueError("norm_topk_prob=False is not implemented")

    hidden_size = int(raw["hidden_size"])
    num_attention_heads = int(raw["num_attention_heads"])
    num_key_value_heads = int(raw["num_key_value_heads"])
    head_dim = int(raw.get("head_dim") or (hidden_size // num_attention_heads))
    num_hidden_layers = int(raw["num_hidden_layers"])
    first_k = int(raw.get("first_k_dense_replace", 1))
    if not 0 <= first_k <= num_hidden_layers:
        raise ValueError(f"first_k_dense_replace {first_k} out of range 0..{num_hidden_layers}")

    raw_eos = raw.get("eos_token_id", [1, 130073])
    if isinstance(raw_eos, int):
        eos_ids = [int(raw_eos)]
    elif isinstance(raw_eos, (list, tuple)) and raw_eos:
        eos_ids = [int(x) for x in raw_eos]
    else:
        eos_ids = [1, 130073]

    # Support either top-level `rope_theta` or `rope_parameters.rope_theta`
    rope_theta = raw.get("rope_theta")
    if rope_theta is None:
        rp = raw.get("rope_parameters") or {}
        rope_theta = rp.get("rope_theta", 5000000.0)

    return MiniCPM5MoeConfig(
        path=path,
        model_type=mt,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        intermediate_size=int(raw["intermediate_size"]),
        moe_intermediate_size=int(raw["moe_intermediate_size"]),
        n_routed_experts=int(raw["n_routed_experts"]),
        n_shared_experts=int(raw.get("n_shared_experts", 1)),
        num_experts_per_tok=int(raw["num_experts_per_tok"]),
        first_k_dense_replace=first_k,
        routed_scaling_factor=float(raw["routed_scaling_factor"]),
        rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
        rope_theta=float(rope_theta),
        max_position_embeddings=int(raw.get("max_position_embeddings", 524288)),
        vocab_size=int(raw["vocab_size"]),
        use_gated_attention=True,
        eos_token_id=eos_ids[-1],
        eos_token_ids=eos_ids,
        bos_token_id=None if raw.get("bos_token_id") is None else int(raw["bos_token_id"]),
        pad_token_id=None if raw.get("pad_token_id") is None else int(raw["pad_token_id"]),
        n_group=n_group,
        topk_group=topk_group,
        norm_topk_prob=norm_topk_prob,
        quantization_config=raw.get("quantization_config"),
    )


def load_minicpm5_config(path: str) -> MiniCPM5MoeConfig:
    snap = resolve_snapshot(path)
    with open(os.path.join(snap, "config.json"), encoding="utf-8") as f:
        raw = json.load(f)
    return config_from_dict(raw, path=snap)
