"""Inkling 2 (`inkling2_loop` and `inkling2`) configuration parser & logical visit schedule."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from engine.config import resolve_snapshot

FAMILY_TYPES = ("inkling2_loop", "inkling2", "inkling2_text")
ARCHITECTURES = ("Inkling2LoopForConditionalGeneration", "Inkling2ForConditionalGeneration", "Inkling2LoopForCausalLM", "Inkling2ForCausalLM")


@dataclass(frozen=True)
class VisitSpec:
    """One logical pass-visit in forward execution order (48 visits for both Mini and Small)."""
    visit_idx: int
    phys_layer: int
    pass_idx: int
    is_global: bool
    is_block_boundary: bool
    is_loop_layer: bool
    save_prelude: bool
    pass_reset: bool
    msg_slot: int | None
    kv_slot: int
    conv_slot: int


@dataclass
class Inkling2Config:
    path: str
    model_type: str
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    swa_num_attention_heads: int
    swa_num_key_value_heads: int
    swa_head_dim: int
    sliding_window_size: int
    rel_extent: int
    d_rel: int
    conv_kernel_size: int
    sconv_kernel_size: int
    n_layers_per_attn_res_block: int
    attn_res_normalize_values: bool
    qk_l2_clip_threshold: float
    rel_l2_clip_threshold: float
    log_scaling_alpha: float
    log_scaling_n_floor: int
    rms_norm_eps: float
    n_routed_experts: int
    moe_intermediate_size: int
    num_experts_per_tok: int
    routed_scaling_factor: float
    mlp_gate_softcap: float
    mlp_up_softcap: float
    final_logit_softcapping: float
    vocab_size: int
    unpadded_vocab_size: int
    padded_vocab_size: int
    max_position_embeddings: int
    local_layer_ids: tuple[int, ...]
    eos_token_id: int
    pad_token_id: int | None = None
    loop_config: dict | None = None
    vision_config: dict | None = None
    mtp_config: dict | None = None
    image_token_id: int | None = None
    tool_call_author_name_mode: str = "tool_name"
    hf_quant_config: dict | None = None
    eos_token_ids: list[int] = field(default_factory=list)

    def is_global(self, phys_layer: int) -> bool:
        return int(phys_layer) not in self.local_layer_ids

    @property
    def loop_core(self) -> range:
        if not self.loop_config:
            return range(0)
        return range(int(self.loop_config["core_start"]), int(self.loop_config["core_end"]))

    @property
    def num_passes(self) -> int:
        if not self.loop_config:
            return 1
        return int(self.loop_config["num_passes"])

    @property
    def loop_gate_rank(self) -> int:
        return int(self.loop_config["gate_rank"]) if self.loop_config else 0

    @property
    def num_layer_visits(self) -> int:
        if not self.loop_config:
            return self.num_hidden_layers
        return self.num_hidden_layers + (self.num_passes - 1) * len(self.loop_core)

    def visit_schedule(self) -> list[VisitSpec]:
        """Exact Prelude -> Core×num_passes -> Coda logical visit schedule."""
        blk = self.n_layers_per_attn_res_block
        if not self.loop_config:
            out = []
            for li in range(self.num_hidden_layers):
                out.append(VisitSpec(
                    visit_idx=li, phys_layer=li, pass_idx=0, is_global=self.is_global(li),
                    is_block_boundary=(li % blk == 0), is_loop_layer=False,
                    save_prelude=False, pass_reset=False, msg_slot=None, kv_slot=li, conv_slot=li,
                ))
            return out

        cs, ce = int(self.loop_config["core_start"]), int(self.loop_config["core_end"])
        n_core = ce - cs
        visits: list[VisitSpec] = []
        idx = 0
        for li in range(cs):
            visits.append(VisitSpec(
                visit_idx=idx, phys_layer=li, pass_idx=0, is_global=self.is_global(li),
                is_block_boundary=(li % blk == 0), is_loop_layer=False,
                save_prelude=False, pass_reset=False, msg_slot=None, kv_slot=li, conv_slot=li,
            ))
            idx += 1
        for p in range(self.num_passes):
            for offset, li in enumerate(range(cs, ce)):
                kv_id = li if p == 0 else self.num_hidden_layers + (p - 1) * n_core + offset
                visits.append(VisitSpec(
                    visit_idx=idx, phys_layer=li, pass_idx=p, is_global=self.is_global(li),
                    is_block_boundary=(li % blk == 0), is_loop_layer=True,
                    save_prelude=(p == 0 and offset == 0),
                    pass_reset=(p > 0 and offset == 0),
                    msg_slot=(offset if p > 0 else None),
                    kv_slot=kv_id, conv_slot=idx,
                ))
                idx += 1
        for li in range(ce, self.num_hidden_layers):
            visits.append(VisitSpec(
                visit_idx=idx, phys_layer=li, pass_idx=0, is_global=self.is_global(li),
                is_block_boundary=(li % blk == 0), is_loop_layer=False,
                save_prelude=False, pass_reset=False, msg_slot=None, kv_slot=li, conv_slot=idx,
            ))
            idx += 1
        return visits


def _parse_loop(raw_t: dict) -> dict | None:
    lc = raw_t.get("loop_config")
    if lc is not None:
        return {
            "core_start": int(lc["core_start"]),
            "core_end": int(lc["core_end"]),
            "num_passes": int(lc["num_passes"]),
            "gate_rank": int(lc["gate_rank"]),
            "is_varloop": bool(lc.get("is_varloop", False)),
        }
    if "loop_layer_index_start" in raw_t and raw_t["loop_layer_index_start"] is not None:
        return {
            "core_start": int(raw_t["loop_layer_index_start"]),
            "core_end": int(raw_t["loop_layer_index_end"]),
            "num_passes": int(raw_t["loop_num_passes"]),
            "gate_rank": int(raw_t["loop_gate_rank"]),
            "is_varloop": bool(raw_t.get("loop_is_varloop", False)),
        }
    return None


def config_from_dict(raw: dict, path: str = "", gen: dict | None = None,
                     hf_quant_config: dict | None = None) -> Inkling2Config:
    t = raw.get("text_config") or raw
    model_type = str(raw.get("model_type") or t.get("model_type") or "inkling2")
    n_layers = int(t["num_hidden_layers"])

    # Determine local vs full layers from either `local_layer_ids` or `layer_types`.
    if "local_layer_ids" in t and t["local_layer_ids"] is not None:
        local_ids = tuple(sorted(int(i) for i in t["local_layer_ids"]))
    elif "layer_types" in t and t["layer_types"] is not None:
        local_ids = tuple(i for i, lt in enumerate(t["layer_types"]) if lt == "hybrid_sliding")
    else:
        local_ids = tuple(i for i in range(n_layers) if (i + 1) % int(t.get("n_layers_per_attn_res_block", 6)) != 0)

    head_dim = int(t.get("head_dim", 128))
    num_heads = int(t["num_attention_heads"])
    num_kv = int(t.get("num_key_value_heads", num_heads))
    padded_vocab = int(t["vocab_size"])
    unpadded = int(t.get("unpadded_vocab_size") or t.get("unembed_vocab_size") or padded_vocab)
    sw = int(t.get("sliding_window_size") or t.get("sliding_window") or 1024)
    n_exp = int(t.get("n_routed_experts") or t.get("num_local_experts") or 128)

    eos_raw = (gen or {}).get("eos_token_id", t.get("eos_token_id", raw.get("eos_token_id", 200006)))
    if isinstance(eos_raw, list):
        eos_ids = [int(x) for x in eos_raw]
        eos = eos_ids[0]
    else:
        eos = int(eos_raw)
        eos_ids = [eos]

    return Inkling2Config(
        path=path,
        model_type=model_type,
        hidden_size=int(t["hidden_size"]),
        num_hidden_layers=n_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv,
        head_dim=head_dim,
        swa_num_attention_heads=int(t.get("swa_num_attention_heads", num_heads)),
        swa_num_key_value_heads=int(t.get("swa_num_key_value_heads", num_kv)),
        swa_head_dim=int(t.get("swa_head_dim", head_dim)),
        sliding_window_size=sw,
        rel_extent=int(t.get("rel_extent", sw)),
        d_rel=int(t.get("d_rel", 16)),
        conv_kernel_size=int(t.get("conv_kernel_size", t.get("sconv_kernel_size", 4))),
        sconv_kernel_size=int(t.get("sconv_kernel_size", t.get("conv_kernel_size", 4))),
        n_layers_per_attn_res_block=int(t.get("n_layers_per_attn_res_block", 6)),
        attn_res_normalize_values=bool(t.get("attn_res_normalize_values", True)),
        qk_l2_clip_threshold=float(t.get("qk_l2_clip_threshold", 22.627416997969522)),
        rel_l2_clip_threshold=float(t.get("rel_l2_clip_threshold", 8.0)),
        log_scaling_alpha=float(t.get("log_scaling_alpha", 0.1)),
        log_scaling_n_floor=int(t.get("log_scaling_n_floor", 8192)),
        rms_norm_eps=float(t.get("rms_norm_eps", 1e-6)),
        n_routed_experts=n_exp,
        moe_intermediate_size=int(t.get("moe_intermediate_size", t.get("intermediate_size", 1152))),
        num_experts_per_tok=int(t["num_experts_per_tok"]),
        routed_scaling_factor=float(t.get("routed_scaling_factor", t.get("route_scale", 8.0))),
        mlp_gate_softcap=float(t.get("mlp_gate_softcap", 4.0)),
        mlp_up_softcap=float(t.get("mlp_up_softcap", 25.0)),
        final_logit_softcapping=float(t.get("final_logit_softcapping", 30.0)),
        vocab_size=unpadded,
        unpadded_vocab_size=unpadded,
        padded_vocab_size=padded_vocab,
        max_position_embeddings=int(t.get("max_position_embeddings", t.get("model_max_length", 1048576))),
        local_layer_ids=local_ids,
        eos_token_id=eos,
        pad_token_id=t.get("pad_token_id", raw.get("pad_token_id")),
        loop_config=_parse_loop(t),
        vision_config=raw.get("vision_config"),
        mtp_config=raw.get("mtp_config"),
        image_token_id=int(raw.get("image_token_id") or 200054),
        tool_call_author_name_mode=str(t.get("tool_call_author_name_mode", "tool_name")),
        hf_quant_config=hf_quant_config,
        eos_token_ids=eos_ids,
    )


def load_inkling2_config(path: str) -> Inkling2Config:
    snap = resolve_snapshot(path)
    with open(os.path.join(snap, "config.json")) as f:
        raw = json.load(f)
    gen, qcfg = None, None
    gp = os.path.join(snap, "generation_config.json")
    if os.path.isfile(gp):
        with open(gp) as f:
            gen = json.load(f)
    qp = os.path.join(snap, "hf_quant_config.json")
    if os.path.isfile(qp):
        with open(qp) as f:
            qcfg = json.load(f)
    return config_from_dict(raw, path=snap, gen=gen, hf_quant_config=qcfg)
