"""LingSante-3.1-air-VL's text configuration (ENG-597), read from the checkpoint or our EXL3 pack.

The text model is `bailing_hybrid` (`BailingMoeV3ForCausalLM`, our pack's config); the VL checkpoint
(`BailingMoeV3VLForConditionalGeneration`) carries it as `text_config`. Two kinds of layer: KDA, a delta rule with
a decay a key channel, full-rank forget and output gates and a gate bounded below by `kda_lower_bound`, and gated
MLA on every `layer_group_size`-th layer and on any tail past the last whole group (exllamav3 bailing_hybrid.py,
v1.6.7). The first `first_k_dense_replace` layers have a dense SwiGLU MLP, the others `num_experts` experts with
`num_experts_per_tok` active, routed by sigmoid scores with a per-expert bias for the choice in `n_group` groups of
which the best `topk_group` stay, scaled by `routed_scaling_factor`, beside one shared expert. Late layers clamp the
SwiGLU (`expert_swiglu_limit_list` for the routed experts, `share_expert_swiglu_limit_list` for the shared one; 0
is no clamp).

The method is LFM2.5's (engine/models/lfm2_moe/config.py): every field a module of this package reads is resolved
here; a field this module does not know stops the load with its name; a field whose value would change the
arithmetic, or whose effect the engine has not established, is held to the one value it implements (`FIXED`).
The VL wrapper's text config leaves out `num_shared_experts`, `hidden_act` and `tie_word_embeddings`: absent, a
FIXED field has its FIXED value (the release stores the one shared expert). Our pack's config is the text config
lifted to the top with exllamav3's `quantization_config`, which the pack loader takes.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from engine.config import resolve_snapshot

FAMILY_TYPES = ("bailing_hybrid", "bailing_moe_v3_vl")
ARCHITECTURES = ("BailingMoeV3ForCausalLM", "BailingMoeV3VLForConditionalGeneration")

# read by config_from_dict
KNOWN = {
    "hidden_size", "intermediate_size", "moe_intermediate_size", "moe_shared_expert_intermediate_size",
    "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim", "vocab_size", "rms_norm_eps",
    "rope_theta", "rotary_dim", "partial_rotary_factor", "max_position_embeddings", "layer_group_size",
    "first_k_dense_replace", "num_experts", "num_experts_per_tok", "n_group", "topk_group", "routed_scaling_factor",
    "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "short_conv_kernel_size",
    "kda_lower_bound", "expert_swiglu_limit_list", "share_expert_swiglu_limit_list", "eos_token_id",
    "pad_token_id", "bos_token_id", "model_type", "architectures",
}
# training, other runtimes, the vision tower's token ids (read with the tower), or the pack loader's block
IGNORED = {
    "dtype", "torch_dtype", "transformers_version", "initializer_range", "use_cache", "output_router_logits",
    "auto_map", "quantization_config", "image_patch_token", "video_patch_token", "image_start_token",
    "video_start_token",
}
# the one value the engine implements
FIXED = {
    "hidden_act": "silu", "tie_word_embeddings": False, "q_lora_rank": None, "num_shared_experts": 1,
    "num_nextn_predict_layers": 0, "router_dtype": "fp32", "moe_router_enable_expert_bias": True,
    "score_function": "sigmoid", "norm_topk_prob": True, "gated_attention_proj_granularity_type": "head_wise",
    "no_kda_lora": True, "use_kda_lora": False, "kda_safe_gate": True, "num_kv_heads_for_linear_attn": 0,
    "use_qk_norm": True, "linear_silu": True, "use_mla_nope": False, "use_nGPT": False, "scale_router_input": False,
    "value_norm": False, "up_proj_norm": False, "mtp_use_kda": False, "group_norm_size": 1,
}


def is_lingsante(raw: dict) -> bool:
    t = raw.get("text_config") or raw
    return str(t.get("model_type", raw.get("model_type", ""))) in FAMILY_TYPES or str(
        raw.get("model_type", "")) in FAMILY_TYPES or any(a in ARCHITECTURES for a in raw.get("architectures") or [])


@dataclass
class LingSanteConfig:
    path: str
    hidden_size: int
    intermediate_size: int                 # the dense layers' MLP
    moe_intermediate_size: int             # a routed expert's
    shared_intermediate_size: int          # the shared expert's
    num_hidden_layers: int
    num_attention_heads: int               # KDA's key and value heads, MLA's query heads
    head_dim: int                          # a KDA head's key and value width
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    partial_rotary_factor: float
    max_position_embeddings: int
    layer_group_size: int
    first_k_dense_replace: int
    num_experts: int
    num_experts_per_tok: int
    n_group: int
    topk_group: int
    routed_scaling_factor: float
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    conv_kernel: int                       # the taps of KDA's short convolutions
    kda_lower_bound: float
    expert_limits: list[float]             # a layer's routed SwiGLU limit (0: none)
    shared_limits: list[float]             # a layer's shared-expert SwiGLU limit (0: none)
    eos_token_id: int
    pad_token_id: int | None = None
    bos_token_id: int | None = None
    eos_token_ids: list[int] = field(default_factory=list)   # generation stop ids
    mrope_section: list[int] | None = None                   # the VL wrapper's three-axis rotary split

    # --- derived ---
    def is_mla(self, layer: int) -> bool:
        g = self.layer_group_size
        return (layer + 1) % g == 0 or layer >= self.num_hidden_layers // g * g

    def is_dense(self, layer: int) -> bool:
        return layer < self.first_k_dense_replace

    @property
    def layer_types(self) -> list[str]:
        return ["full_attention" if self.is_mla(i) else "linear_attention" for i in range(self.num_hidden_layers)]

    @property
    def mla_layers(self) -> list[int]:
        return [i for i in range(self.num_hidden_layers) if self.is_mla(i)]

    @property
    def kda_layers(self) -> list[int]:
        return [i for i in range(self.num_hidden_layers) if not self.is_mla(i)]

    @property
    def moe_layers(self) -> list[int]:
        return list(range(self.first_k_dense_replace, self.num_hidden_layers))

    @property
    def kda_dim(self) -> int:
        """q, k and v of a KDA layer: heads x head_dim each."""
        return self.num_attention_heads * self.head_dim

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def kv_a_dim(self) -> int:
        """An MLA row's latent and its rotary key: what the cache holds a token."""
        return self.kv_lora_rank + self.qk_rope_head_dim

    @property
    def softmax_scale(self) -> float:
        return self.qk_head_dim ** -0.5

    def kv_bytes_per_token(self, elem: int = 2) -> int:
        """The MLA layers' latents of one token (bf16: 8,064 bytes on LingSante-3.1-air-VL)."""
        return len(self.mla_layers) * self.kv_a_dim * elem


def config_from_dict(raw: dict, path: str = "", gen: dict | None = None) -> LingSanteConfig:
    t = raw.get("text_config") or raw
    n = t["num_hidden_layers"]
    eos = t.get("eos_token_id", raw.get("eos_token_id"))
    eos = eos[0] if isinstance(eos, list) else eos
    if eos is None:
        raise ValueError("LingSante needs eos_token_id in its config")
    gen_eos: list[int] = []
    if gen:
        e = gen.get("eos_token_id")
        gen_eos = e if isinstance(e, list) else ([e] if e is not None else [])
    shared = t.get("num_shared_experts", FIXED["num_shared_experts"])
    cfg = LingSanteConfig(
        path=path,
        hidden_size=t["hidden_size"],
        intermediate_size=t["intermediate_size"],
        moe_intermediate_size=t["moe_intermediate_size"],
        shared_intermediate_size=t.get("moe_shared_expert_intermediate_size", t["moe_intermediate_size"] * shared),
        num_hidden_layers=n,
        num_attention_heads=t["num_attention_heads"],
        head_dim=t["head_dim"],
        vocab_size=t["vocab_size"],
        rms_norm_eps=float(t["rms_norm_eps"]),
        rope_theta=float(t.get("rope_theta", 10000.0)),
        partial_rotary_factor=float(t.get("partial_rotary_factor", 1.0)),
        max_position_embeddings=t["max_position_embeddings"],
        layer_group_size=t["layer_group_size"],
        first_k_dense_replace=t.get("first_k_dense_replace", 0),
        num_experts=t["num_experts"],
        num_experts_per_tok=t["num_experts_per_tok"],
        n_group=t.get("n_group", 1),
        topk_group=t.get("topk_group", 1),
        routed_scaling_factor=float(t.get("routed_scaling_factor", 1.0)),
        kv_lora_rank=t["kv_lora_rank"],
        qk_nope_head_dim=t["qk_nope_head_dim"],
        qk_rope_head_dim=t["qk_rope_head_dim"],
        v_head_dim=t["v_head_dim"],
        conv_kernel=t["short_conv_kernel_size"],
        kda_lower_bound=None if t.get("kda_lower_bound") is None else float(t["kda_lower_bound"]),
        expert_limits=[float(x or 0) for x in t.get("expert_swiglu_limit_list", [0] * n)],
        shared_limits=[float(x or 0) for x in t.get("share_expert_swiglu_limit_list", [0] * n)],
        eos_token_id=int(eos),
        pad_token_id=t.get("pad_token_id"),
        bos_token_id=t.get("bos_token_id", (gen or {}).get("bos_token_id")),
        eos_token_ids=[int(x) for x in gen_eos] or [int(eos)],
        mrope_section=raw.get("mrope_section"),
    )
    validate(cfg, t)
    return cfg


def validate(cfg: LingSanteConfig, t: dict) -> None:
    unknown = sorted(set(t) - KNOWN - IGNORED - set(FIXED))
    if unknown:
        raise ValueError(f"LingSante config field(s) this engine does not know: {', '.join(unknown)}")
    for k, want in FIXED.items():
        if k in t and t[k] != want:
            raise ValueError(f"LingSante config {k}={t[k]!r}: this engine implements {want!r} only")
    c = cfg
    if t.get("num_key_value_heads", c.num_attention_heads) != c.num_attention_heads:
        raise ValueError("num_key_value_heads must equal num_attention_heads (one head geometry, as upstream reads it)")
    if t.get("rotary_dim", c.qk_rope_head_dim) != c.qk_rope_head_dim or \
            c.partial_rotary_factor * c.head_dim != c.qk_rope_head_dim:
        raise ValueError(f"the rotary covers qk_rope_head_dim {c.qk_rope_head_dim}: rotary_dim {t.get('rotary_dim')}, "
                         f"partial_rotary_factor {c.partial_rotary_factor} of head_dim {c.head_dim}")
    if c.qk_rope_head_dim % 2:
        raise ValueError("the rotary needs an even qk_rope_head_dim")
    if c.shared_intermediate_size != c.moe_intermediate_size * FIXED["num_shared_experts"]:
        raise ValueError(f"the shared expert is {c.shared_intermediate_size} wide; upstream builds it "
                         f"moe_intermediate_size x num_shared_experts = {c.moe_intermediate_size}")
    if len(c.expert_limits) != c.num_hidden_layers or len(c.shared_limits) != c.num_hidden_layers:
        raise ValueError(f"the SwiGLU limit lists must have one entry for each of {c.num_hidden_layers} layers")
    if c.kda_lower_bound is None or not c.kda_lower_bound < 0:
        raise ValueError(f"kda_lower_bound {c.kda_lower_bound!r}: the bounded gate needs a bound below 0")
    if c.layer_group_size < 1 or not 0 <= c.first_k_dense_replace <= c.num_hidden_layers:
        raise ValueError("layer_group_size must be at least 1 and first_k_dense_replace within the layers")
    E, k, g = c.num_experts, c.num_experts_per_tok, c.n_group
    if g < 1 or E % g or not 0 < c.topk_group <= g or not 0 < k <= c.topk_group * (E // g):
        raise ValueError(f"routing out of range: {E} experts in {g} groups, the best {c.topk_group} kept, top {k}")


def load_lingsante_config(path: str | None = None) -> LingSanteConfig:
    snap = resolve_snapshot(path)
    with open(os.path.join(snap, "config.json")) as f:
        raw = json.load(f)
    if not is_lingsante(raw):
        raise ValueError(f"{snap}: not a LingSante config")
    gen = None
    gp = os.path.join(snap, "generation_config.json")
    if os.path.isfile(gp):
        with open(gp) as f:
            gen = json.load(f)
    return config_from_dict(raw, snap, gen)
