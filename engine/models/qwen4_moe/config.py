"""Qwen4-MoE (`qwen4_moe` / `qwen4_moe_text`) checkpoint configuration parser.

Supports both multimodal `Qwen4MoeForConditionalGeneration` configs (nested `text_config`
plus optional `vision_config`) and standalone `Qwen4MoeForCausalLM` / `qwen4_moe_text`
configs, with strict validation of architectural invariants.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from engine.config import resolve_snapshot

FAMILY_TYPES = ("qwen4_moe", "qwen4_moe_text")
ARCHITECTURES = ("Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM")

VALID_LAYER_TYPES = frozenset(("linear_attention", "full_attention"))


@dataclass
class Qwen4MoeConfig:
    path: str
    model_type: str
    hidden_size: int
    num_hidden_layers: int
    layer_types: tuple[str, ...]
    # Hyper-Connections (4-stream residual with low-rank mixer)
    hc_count: int
    hc_lowrank: int
    # QSA Full Attention
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    indexer_n_heads: int
    indexer_kv_heads: int
    indexer_head_dim: int
    indexer_compress_ratio: int
    indexer_budget: int
    # GDN Linear Attention
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    output_gate_type: str
    # Sparse MoE + Shared Expert
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    norm_topk_prob: bool
    # Per-Layer N-Gram Embedding (PLE)
    ple_layer_ids: tuple[int, ...]
    ple_embed_dim: int
    ple_conv_kernel_size: int
    ngram_size: int
    heads_per_ngram: int
    ngram_vocab_size_base: int
    make_ngram_vocab_size_divisible_by: int
    split_ngram_parts: int
    seed: int
    # Norms, RoPE, Vocab, MTP, Vision
    rms_norm_eps: float
    rope_theta: float
    partial_rotary_factor: float
    mrope_section: tuple[int, int, int]
    mrope_interleaved: bool
    max_position_embeddings: int
    vocab_size: int
    eos_token_id: int
    ple_eos_token_id: int
    eos_token_ids: list[int] = field(default_factory=list)
    bos_token_id: int | None = 248044
    pad_token_id: int | None = None
    mtp_num_hidden_layers: int = 0
    mtp_config: dict | None = None
    vision_config: dict | None = None
    language_model_only: bool = False
    image_token_id: int = -1
    video_token_id: int = -1
    vision_start_token_id: int = -1
    vision_end_token_id: int = -1
    quantization_config: dict | None = None

    @property
    def hc_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def rotary_dim(self) -> int:
        return int(round(self.head_dim * self.partial_rotary_factor))

    @property
    def linear_key_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def linear_value_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def linear_conv_dim(self) -> int:
        return 2 * self.linear_key_dim + self.linear_value_dim

    @property
    def ngram_heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def ple_row_dim(self) -> int:
        return self.ple_embed_dim // self.ngram_heads

    @property
    def ple_conv_state_len(self) -> int:
        return (self.ple_conv_kernel_size - 1) * self.ngram_size

    @property
    def ple_zero_layers(self) -> tuple[int, ...]:
        """0-based decoder layer indices that run PLE (config `ple_layer_ids` is 1-based)."""
        return tuple(int(i) - 1 for i in self.ple_layer_ids)

    def has_ple(self, layer_idx: int) -> bool:
        return (int(layer_idx) + 1) in self.ple_layer_ids

    def ple_index(self, layer_idx: int) -> int:
        return self.ple_layer_ids.index(int(layer_idx) + 1)

    def is_full(self, layer_idx: int) -> bool:
        return self.layer_types[int(layer_idx)] == "full_attention"

    def is_linear(self, layer_idx: int) -> bool:
        return self.layer_types[int(layer_idx)] == "linear_attention"

    @property
    def qsa_layers(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t == "full_attention"]

    @property
    def gdn_layers(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t == "linear_attention"]


def _as_int_list(val, default: list[int]) -> list[int]:
    if isinstance(val, int):
        return [int(val)]
    if isinstance(val, (list, tuple)) and val:
        return [int(x) for x in val]
    return list(default)


def config_from_dict(raw: dict, path: str = "", gen_raw: dict | None = None) -> Qwen4MoeConfig:
    """Parse and strictly validate a `qwen4_moe` / `qwen4_moe_text` config.json mapping."""
    top_mt = str(raw.get("model_type") or "")
    text = raw.get("text_config") if isinstance(raw.get("text_config"), dict) else raw
    mt = str(text.get("model_type") or top_mt)
    if top_mt not in FAMILY_TYPES and mt not in FAMILY_TYPES:
        raise ValueError(f"model_type {top_mt!r}/{mt!r} is not in {FAMILY_TYPES}")

    hidden_act = str(text.get("hidden_act", "silu"))
    if hidden_act != "silu":
        raise ValueError(f"unsupported hidden_act {hidden_act!r} (expected 'silu')")
    if bool(text.get("attention_bias", False)):
        raise ValueError("attention_bias=True is not implemented for qwen4_moe")
    if bool(text.get("tie_word_embeddings", raw.get("tie_word_embeddings", False))):
        raise ValueError("tie_word_embeddings=True is not implemented for qwen4_moe")

    output_gate_type = str(text.get("output_gate_type") or "sigmoid")
    if output_gate_type not in ("sigmoid", "silu"):
        raise ValueError(f"unsupported output_gate_type {output_gate_type!r}")

    rp = text.get("rope_parameters") or {}
    rope_type = str(rp.get("rope_type", "default"))
    if rope_type != "default":
        raise ValueError(f"unsupported rope_type {rope_type!r} (expected 'default')")
    rope_theta = float(rp.get("rope_theta", text.get("rope_theta", 10_000_000.0)))
    partial_rotary_factor = float(
        rp.get("partial_rotary_factor", text.get("partial_rotary_factor", 0.25))
    )
    mrope_section_raw = rp.get("mrope_section", [11, 11, 10])
    if len(mrope_section_raw) != 3:
        raise ValueError(f"mrope_section must have 3 elements, got {mrope_section_raw!r}")
    mrope_section = (int(mrope_section_raw[0]), int(mrope_section_raw[1]), int(mrope_section_raw[2]))
    mrope_interleaved = bool(rp.get("mrope_interleaved", True))

    num_hidden_layers = int(text["num_hidden_layers"])
    raw_layer_types = text.get("layer_types")
    if raw_layer_types is None:
        interval = int(text.get("full_attention_interval", 4))
        raw_layer_types = [
            "full_attention" if ((i + 1) % interval == 0) else "linear_attention"
            for i in range(num_hidden_layers)
        ]
    layer_types = tuple(str(t) for t in raw_layer_types)
    if len(layer_types) != num_hidden_layers:
        raise ValueError(f"len(layer_types)={len(layer_types)} != num_hidden_layers={num_hidden_layers}")
    bad_lt = [t for t in layer_types if t not in VALID_LAYER_TYPES]
    if bad_lt:
        raise ValueError(f"unsupported layer_types entries: {sorted(set(bad_lt))}")

    hidden_size = int(text["hidden_size"])
    num_attention_heads = int(text["num_attention_heads"])
    num_key_value_heads = int(text["num_key_value_heads"])
    head_dim = int(text.get("head_dim") or (hidden_size // num_attention_heads))
    rotary_dim = int(round(head_dim * partial_rotary_factor))
    if rotary_dim <= 0 or rotary_dim > head_dim or (rotary_dim % 2) != 0:
        raise ValueError(f"invalid rotary_dim {rotary_dim} for head_dim={head_dim}, partial_rotary_factor={partial_rotary_factor}")

    hc_count = int(text.get("hc_count", 4))
    hc_lowrank = int(text.get("hc_lowrank", 256))
    if hc_count < 1 or hc_lowrank < 1:
        raise ValueError(f"invalid hyper-connection dimensions hc_count={hc_count}, hc_lowrank={hc_lowrank}")

    ple_layer_ids = tuple(int(x) for x in (text.get("ple_layer_ids") or ()))
    for pid in ple_layer_ids:
        if not (1 <= pid <= num_hidden_layers):
            raise ValueError(f"ple_layer_ids entry {pid} out of 1..{num_hidden_layers}")

    ngram_size = int(text.get("ngram_size", 3))
    heads_per_ngram = int(text.get("heads_per_ngram", 8))
    ple_embed_dim = int(text.get("ple_embed_dim", 2048))
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    if ple_layer_ids:
        if ngram_heads <= 0 or (ple_embed_dim % ngram_heads) != 0:
            raise ValueError(
                f"ple_embed_dim={ple_embed_dim} must be divisible by ngram_heads={ngram_heads}"
            )

    linear_num_key_heads = int(text.get("linear_num_key_heads", 16))
    linear_num_value_heads = int(text.get("linear_num_value_heads", 32))
    if linear_num_value_heads % linear_num_key_heads != 0:
        raise ValueError(
            f"linear_num_value_heads={linear_num_value_heads} not divisible by linear_num_key_heads={linear_num_key_heads}"
        )

    indexer_compress_ratio = int(text.get("indexer_compress_ratio", 4))
    indexer_budget = int(text.get("indexer_budget", 2048))
    if indexer_compress_ratio <= 0 or indexer_budget <= 0 or (indexer_budget % indexer_compress_ratio) != 0:
        raise ValueError(
            f"invalid QSA indexer budget={indexer_budget}, compress_ratio={indexer_compress_ratio}"
        )

    cfg_eos_raw = text.get("eos_token_id", raw.get("eos_token_id", 248044))
    cfg_eos_list = _as_int_list(cfg_eos_raw, [248044])
    ple_eos_token_id = cfg_eos_list[0]
    gen_eos_list = _as_int_list((gen_raw or {}).get("eos_token_id"), cfg_eos_list)
    eos_ids: list[int] = []
    for eid in gen_eos_list + cfg_eos_list:
        if eid not in eos_ids:
            eos_ids.append(eid)

    mtp_cfg = text.get("mtp") if isinstance(text.get("mtp"), dict) else None
    mtp_layers = int(text.get("mtp_num_hidden_layers", (mtp_cfg or {}).get("num_hidden_layers", 0) or 0))

    quant_cfg = raw.get("quantization_config") or text.get("quantization_config")
    vision_cfg = raw.get("vision_config") if isinstance(raw.get("vision_config"), dict) else None

    return Qwen4MoeConfig(
        path=path,
        model_type=top_mt or mt,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        layer_types=layer_types,
        hc_count=hc_count,
        hc_lowrank=hc_lowrank,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        indexer_n_heads=int(text.get("indexer_n_heads", 4)),
        indexer_kv_heads=int(text.get("indexer_kv_heads", 1)),
        indexer_head_dim=int(text.get("indexer_head_dim", 128)),
        indexer_compress_ratio=indexer_compress_ratio,
        indexer_budget=indexer_budget,
        linear_num_key_heads=linear_num_key_heads,
        linear_num_value_heads=linear_num_value_heads,
        linear_key_head_dim=int(text.get("linear_key_head_dim", 128)),
        linear_value_head_dim=int(text.get("linear_value_head_dim", 128)),
        linear_conv_kernel_dim=int(text.get("linear_conv_kernel_dim", 4)),
        output_gate_type=output_gate_type,
        num_experts=int(text["num_experts"]),
        num_experts_per_tok=int(text["num_experts_per_tok"]),
        moe_intermediate_size=int(text["moe_intermediate_size"]),
        shared_expert_intermediate_size=int(text.get("shared_expert_intermediate_size", text["moe_intermediate_size"])),
        norm_topk_prob=bool(text.get("norm_topk_prob", True)),
        ple_layer_ids=ple_layer_ids,
        ple_embed_dim=ple_embed_dim,
        ple_conv_kernel_size=int(text.get("ple_conv_kernel_size", 4)),
        ngram_size=ngram_size,
        heads_per_ngram=heads_per_ngram,
        ngram_vocab_size_base=int(text.get("ngram_vocab_size_base", 10_000_000)),
        make_ngram_vocab_size_divisible_by=int(text.get("make_ngram_vocab_size_divisible_by", 512)),
        split_ngram_parts=int(text.get("split_ngram_parts", 128)),
        seed=int(text.get("seed", 1234)),
        rms_norm_eps=float(text.get("rms_norm_eps", 1e-6)),
        rope_theta=rope_theta,
        partial_rotary_factor=partial_rotary_factor,
        mrope_section=mrope_section,
        mrope_interleaved=mrope_interleaved,
        max_position_embeddings=int(text.get("max_position_embeddings", 1_048_576)),
        vocab_size=int(text["vocab_size"]),
        eos_token_id=eos_ids[0],
        ple_eos_token_id=ple_eos_token_id,
        eos_token_ids=eos_ids,
        bos_token_id=None if text.get("bos_token_id", raw.get("bos_token_id")) is None else int(text.get("bos_token_id", raw.get("bos_token_id"))),
        pad_token_id=None if text.get("pad_token_id", raw.get("pad_token_id")) is None else int(text.get("pad_token_id", raw.get("pad_token_id"))),
        mtp_num_hidden_layers=mtp_layers,
        mtp_config=mtp_cfg,
        vision_config=vision_cfg,
        language_model_only=bool(raw.get("language_model_only", False)),
        image_token_id=int(raw.get("image_token_id", -1)),
        video_token_id=int(raw.get("video_token_id", -1)),
        vision_start_token_id=int(raw.get("vision_start_token_id", -1)),
        vision_end_token_id=int(raw.get("vision_end_token_id", -1)),
        quantization_config=quant_cfg,
    )


def load_qwen4_moe_config(path: str) -> Qwen4MoeConfig:
    snap = resolve_snapshot(path)
    with open(os.path.join(snap, "config.json"), encoding="utf-8") as f:
        raw = json.load(f)
    gen_raw = None
    gp = os.path.join(snap, "generation_config.json")
    if os.path.isfile(gp):
        try:
            with open(gp, encoding="utf-8") as gf:
                gen_raw = json.load(gf)
        except Exception:  # noqa: BLE001
            gen_raw = None
    return config_from_dict(raw, path=snap, gen_raw=gen_raw)
