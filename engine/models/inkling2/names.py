"""Inkling 2 checkpoint loader & tensor canonicalizer (BF16 / NVFP4 / MXFP8 / mtp.safetensors)."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field

import torch

from engine.methods.formats.mxfp8 import MXFP8MoEBank, MXFP8Weight
from engine.methods.formats.nvfp4 import NVFP4MoEBank
from engine.models.inkling2.config import Inkling2Config, load_inkling2_config

_CTRL_MAP = {"attn": "q", "k": "k", "v": "v", "mlp": "mlp"}
_CTRL_PROJ = {"down_weight": "down_proj.weight", "forget_weight": "forget_gate_proj.weight",
              "gain_weight": "message_gate_proj.weight"}
_ATTN_REMAP = {
    "wq_du.weight": "q_proj.linear.weight",
    "wk_dv.weight": "k_proj.linear.weight",
    "wv_dv.weight": "v_proj.linear.weight",
    "wo_ud.weight": "o_proj.linear.weight",
    "gate_attn.weight": "o_proj.gate_proj.weight",
    "attn_sink_proj.weight": "sink_proj.weight",
    "wr_du.weight": "relative_position_bias.linear.weight",
    "rel_logits_proj.proj": "relative_position_bias.proj",
    "q_l2_clip.scale": "q_proj.norm.scale",
    "rel_l2_clip.scale": "relative_position_bias.norm.scale",
    "k_sconv.weight": "k_proj.sconv.conv1d.weight",
    "v_sconv.weight": "v_proj.sconv.conv1d.weight",
    "k_sconv.static_w": "k_proj.sconv.static_weight",
    "v_sconv.static_w": "v_proj.sconv.static_weight",
    "k_sconv.weight_proj": "k_proj.sconv.weight_proj.weight",
    "v_sconv.weight_proj": "v_proj.sconv.weight_proj.weight",
}
_LAYER_SIMPLE_REMAP = {
    "attn_norm.weight": "input_layernorm.weight",
    "q_input_norm.weight": "q_input_layernorm.weight",
    "k_input_norm.weight": "k_input_layernorm.weight",
    "v_input_norm.weight": "v_input_layernorm.weight",
    "mlp_norm.weight": "post_attention_layernorm.weight",
    "attn_sconv.weight": "post_attention_convolution.conv1d.weight",
    "mlp_sconv.weight": "post_mlp_convolution.conv1d.weight",
    "mlp.gate.bias": "mlp.gate.e_score_correction_bias",
}


def canonical(key: str) -> str | None:
    """Strip HF prefixes and map real `thinkingmachines/Inkling-2-*` tensor names into TandemEngine canonical names.

    Returns None for vision/audio/mtp tensors (loaded separately by `vision.py` and `load()`).
    """
    if key.startswith(("model.visual.", "vision_tower.", "visual.", "audio.", "model.audio.", "mtp.", "model.mtp.")):
        return None
    for pre in ("model.llm.", "model.language_model.", "model."):
        if key.startswith(pre):
            key = key[len(pre):]
            break

    if key == "embed.weight":
        return "embed_tokens.weight"
    if key in ("embed_norm.weight", "embed.embed_norm.weight"):
        return "embed_tokens.embed_norm.weight"
    if key == "unembed.weight":
        return "lm_head.weight"
    if key == "attn_res.output_query":
        return "final_input.query"
    m = re.match(r"^attn_res\.attn_queries\.(\d+)$", key)
    if m:
        return f"layers.{int(m.group(1)) + 1}.attention_input.query"
    m = re.match(r"^attn_res\.mlp_queries\.(\d+)$", key)
    if m:
        return f"layers.{int(m.group(1))}.mlp_input.query"

    m = re.match(r"^layers\.(\d+)\.(.+)$", key)
    if not m:
        return key
    li, rest = m.group(1), m.group(2)
    if rest in _LAYER_SIMPLE_REMAP:
        return f"layers.{li}.{_LAYER_SIMPLE_REMAP[rest]}"
    if rest.startswith("attn."):
        sub = rest[5:]
        if sub in _ATTN_REMAP:
            return f"layers.{li}.self_attn.{_ATTN_REMAP[sub]}"
    mc = re.match(r"^controllers\.(attn|k|v|mlp)\.(down_weight|forget_weight|gain_weight)$", rest)
    if mc:
        kind = _CTRL_MAP[mc.group(1)]
        proj = _CTRL_PROJ[mc.group(2)]
        return f"layers.{li}.{kind}_message_gate.{proj}"
    return key


@dataclass
class PlainExperts:
    w13: torch.Tensor
    w2: torch.Tensor
    E: int
    clamp: tuple[float, float] | None = None
    interleaved: bool = False


@dataclass
class LoadedInkling2:
    W: dict
    experts: dict
    mtp_W: dict = field(default_factory=dict)
    idx: object = None


def _pack_experts(cfg: Inkling2Config, raw_W: dict) -> tuple[dict, dict]:
    """Assemble per-layer MoE banks (NVFP4MoEBank, MXFP8MoEBank, or PlainExperts) while deduplicating raw dict."""
    W = dict(raw_W)
    # Combine real HF middle_cycle_cross_pass_queries + kv_queries -> message_input.query [L_core, 4, H]
    q_mc = W.pop("middle_cycle_cross_pass_queries", None)
    kv_mc = W.pop("middle_cycle_cross_pass_kv_queries", None)
    if q_mc is not None and kv_mc is not None and "message_input.query" not in W:
        W["message_input.query"] = torch.stack((q_mc[0::2], kv_mc[0::2], kv_mc[1::2], q_mc[1::2]), dim=1).contiguous()

    experts: dict = {}
    for li in range(cfg.num_hidden_layers):
        p = f"layers.{li}.mlp.experts."
        if p + "w13_weight" in W and isinstance(W[p + "w13_weight"], torch.Tensor):
            w13 = W.pop(p + "w13_weight")
            w2 = W.pop(p + "w2_weight")
            if w13.dtype == torch.uint8:
                s13 = W.pop(p + "w13_weight_scale")
                s2 = W.pop(p + "w2_weight_scale")
                amax13 = W.pop(p + "w13_weight_amax").float()
                denom13 = W.pop(p + "w13_weight_outer_scale_denominator").float()
                amax2 = W.pop(p + "w2_weight_amax").float()
                denom2 = W.pop(p + "w2_weight_outer_scale_denominator").float()
                experts[li] = NVFP4MoEBank(
                    w13=w13, w13_scale=s13, w13_scale_2=(amax13 / denom13),
                    w2=w2, w2_scale=s2, w2_scale_2=(amax2 / denom2),
                    E=cfg.n_routed_experts,
                    clamp=(cfg.mlp_gate_softcap, cfg.mlp_up_softcap),
                    interleaved=True,
                )
            elif w13.dtype == torch.float8_e4m3fn:
                s13 = W.pop(p + "w13_weight_scale")
                s2 = W.pop(p + "w2_weight_scale")
                experts[li] = MXFP8MoEBank(
                    w13=w13, w13_scale=s13, w2=w2, w2_scale=s2,
                    E=cfg.n_routed_experts,
                    clamp=(cfg.mlp_gate_softcap, cfg.mlp_up_softcap),
                    interleaved=True,
                )
            else:
                experts[li] = PlainExperts(
                    w13=w13, w2=w2, E=cfg.n_routed_experts,
                    clamp=(cfg.mlp_gate_softcap, cfg.mlp_up_softcap),
                    interleaved=True,
                )
        elif p + "gate_up_proj" in W and isinstance(W[p + "gate_up_proj"], torch.Tensor):
            w13 = W.pop(p + "gate_up_proj")
            w2 = W.pop(p + "down_proj")
            if p + "gate_up_proj.weight_scale_inv" in W:
                experts[li] = MXFP8MoEBank(
                    w13=w13, w13_scale=W.pop(p + "gate_up_proj.weight_scale_inv"),
                    w2=w2, w2_scale=W.pop(p + "down_proj.weight_scale_inv"),
                    E=cfg.n_routed_experts, clamp=(cfg.mlp_gate_softcap, cfg.mlp_up_softcap),
                )
            elif p + "gate_up_proj_scale" in W or p + "gate_up_proj.weight_scale" in W:
                s13 = W.pop(p + "gate_up_proj_scale", W.pop(p + "gate_up_proj.weight_scale", None))
                s2 = W.pop(p + "down_proj_scale", W.pop(p + "down_proj.weight_scale", None))
                s13_2 = W.pop(p + "gate_up_proj_scale_2", W.pop(p + "gate_up_proj.weight_scale_2",
                               torch.ones((), dtype=torch.float32, device=w13.device)))
                s2_2 = W.pop(p + "down_proj_scale_2", W.pop(p + "down_proj.weight_scale_2",
                              torch.ones((), dtype=torch.float32, device=w2.device)))
                experts[li] = NVFP4MoEBank(w13=w13, w13_scale=s13, w13_scale_2=s13_2,
                                           w2=w2, w2_scale=s2, w2_scale_2=s2_2,
                                           E=cfg.n_routed_experts,
                                           clamp=(cfg.mlp_gate_softcap, cfg.mlp_up_softcap))
            else:
                experts[li] = PlainExperts(w13=w13, w2=w2, E=cfg.n_routed_experts,
                                           clamp=(cfg.mlp_gate_softcap, cfg.mlp_up_softcap))
        elif p + "0.gate_proj.weight" in W:
            # Unfused per-expert format -> pack cleanly
            E = cfg.n_routed_experts
            w13 = torch.stack([torch.cat([W.pop(f"{p}{e}.gate_proj.weight"),
                                          W.pop(f"{p}{e}.up_proj.weight")], dim=0) for e in range(E)], dim=0)
            w2 = torch.stack([W.pop(f"{p}{e}.down_proj.weight") for e in range(E)], dim=0)
            experts[li] = PlainExperts(w13=w13, w2=w2, E=E, clamp=(cfg.mlp_gate_softcap, cfg.mlp_up_softcap))

    # Wrap MXFP8 linears if any standalone linear carries weight_scale_inv
    for k in list(W.keys()):
        if k.endswith(".weight_scale_inv"):
            base = k[:-len(".weight_scale_inv")]
            wkey = base + ".weight"
            if wkey in W:
                W[wkey] = MXFP8Weight(weight=W[wkey], scale_inv=W.pop(k), bias=W.get(base + ".bias"))
    return W, experts


def host_loaded(cfg: Inkling2Config, tensors: dict, dtype: torch.dtype | None = None,
                mtp_tensors: dict | None = None) -> LoadedInkling2:
    """Wrap raw state_dict tensors (HF keys or canonical keys) into `LoadedInkling2`."""
    canon = {}
    for k, v in tensors.items():
        ck = canonical(k)
        if ck is None:
            continue
        if dtype is not None and torch.is_floating_point(v) and v.dtype not in (torch.float8_e4m3fn, torch.float8_e8m0fnu):
            # Preserve fp32 parameters required by Inkling2Loop/Inkling2 unless explicitly cast.
            if any(sub in ck for sub in ("message_input", "attention_input", "mlp_input", "final_input",
                                         "middle_cycle_cross_pass", "attn_res", "gate.bias",
                                         "gate_proj.weight", "gate.weight", "e_score_correction_bias",
                                         "post_attention_convolution", "post_mlp_convolution")):
                canon[ck] = v
            else:
                canon[ck] = v.to(dtype)
        else:
            canon[ck] = v
    W, experts = _pack_experts(cfg, canon)
    return LoadedInkling2(W=W, experts=experts, mtp_W=dict(mtp_tensors or {}), idx=None)


def load(path: str, device: str = "cpu", log=print) -> tuple[Inkling2Config, LoadedInkling2, dict]:
    """Load Inkling 2 checkpoint shards + optional `mtp.safetensors` onto `device`."""
    from safetensors import safe_open
    t0 = time.perf_counter()
    cfg = load_inkling2_config(path)
    snap = cfg.path
    ip = os.path.join(snap, "model.safetensors.index.json")
    if os.path.isfile(ip):
        with open(ip) as f:
            wm = json.load(f)["weight_map"]
        shards = sorted(set(wm.values()))
    else:
        shards = ["model.safetensors"]
    raw: dict = {}
    for s in shards:
        with safe_open(os.path.join(snap, s), framework="pt", device=str(device)) as f:
            for k in f.keys():
                if canonical(k) is not None:
                    raw[k] = f.get_tensor(k)
    mtp_raw: dict = {}
    mtp_path = os.path.join(snap, "mtp.safetensors")
    if os.path.isfile(mtp_path):
        with safe_open(mtp_path, framework="pt", device=str(device)) as f:
            for k in f.keys():
                mtp_raw[k] = f.get_tensor(k)
    loaded = host_loaded(cfg, raw, mtp_tensors=mtp_raw)
    dt = time.perf_counter() - t0
    if log:
        log(f"[load] Inkling2 ({cfg.model_type}): {len(shards)} shards in {dt:.2f}s"
            + (f" (+mtp {len(mtp_raw)} tensors)" if mtp_raw else ""))
    return cfg, loaded, {"total_s": round(dt, 3), "notes": "native nvfp4+mxfp8+bf16"}
