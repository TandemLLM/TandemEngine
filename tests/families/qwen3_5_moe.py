"""Ornith (Qwen3.5 MoE)'s tiny model: its engine on a small pack in the served layout (EXL3 projections and expert
banks, written here at the smallest sizes the EXL3 blocks take), loaded by its own loader, with Flash-Next's host
stand-ins for the kernels the two families share (tests/fn_host.py `kernels`) and its own attention's reference
(`kernels.attn_rows_reference`) for `kernels.attn_rows`; its prompt attention is SDPA, which runs as it is. Driven
through its serving object as Flash-Next's (families/flashnext.py): the decode and verify graphs on the stand-in's
capture and replay. Its joint pass needs the CUDA build: each lane verifies alone here. The cache state is its serving
object's."""

from __future__ import annotations

import json
import os
import tempfile

from families.base import one_ulp
from families.flashnext import FlashNextDriver

NEEDS = "host"
CAP = 256
#: a weight the row pass reads at every call (the first layer's site norm, `_site_norm(0)`)
PERTURB = "layers.0.input_layernorm.weight"

#: the served layout at the smallest sizes the EXL3 blocks take (K and N multiples of 128); three delta-rule
#: layers and one attention layer, as the line's period of four; an MTP layer
TEXT = dict(
    model_type="qwen3_5_moe_text", vocab_size=256, hidden_size=128, num_hidden_layers=4,
    num_attention_heads=2, num_key_value_heads=1, head_dim=128, hidden_act="silu",
    max_position_embeddings=512, rms_norm_eps=1e-6,
    layer_types=["linear_attention"] * 3 + ["full_attention"], linear_conv_kernel_dim=4,
    linear_key_head_dim=128, linear_value_head_dim=128, linear_num_key_heads=1, linear_num_value_heads=2,
    num_experts=8, num_experts_per_tok=2, moe_intermediate_size=128, shared_expert_intermediate_size=128,
    eos_token_id=3, tie_word_embeddings=False, mtp_num_hidden_layers=1, attn_output_gate=True,
    rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                     "mrope_section": [8, 4, 4], "mrope_interleaved": True})

_PACK: list = []


def pack() -> str:
    """The small pack's folder, written once a process (every tensor from one seeded generator, in name order)."""
    if _PACK:
        return _PACK[0]
    import torch
    from safetensors.torch import save_file
    from engine.models.flashnext import pack as FP
    from engine.models.qwen3_5_moe.config import config_from_dict
    from engine.models.qwen3_5_moe.pack import expected_names
    cfg = config_from_dict(dict(TEXT))
    g = torch.Generator().manual_seed(35)
    H, D, E = cfg.hidden_size, cfg.head_dim, cfg.num_experts
    Hq, Hk, lv = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.linear_num_value_heads
    Dk, Dv, lk = cfg.linear_key_head_dim, cfg.linear_value_head_dim, cfg.linear_num_key_heads
    conv = 2 * lk * Dk + lv * Dv
    I, Is = cfg.moe_intermediate_size, cfg.shared_expert_intermediate_size
    #: (K in, N out, bits) of each projection by its last name
    proj = {"in_proj_qkv": (H, conv, 5), "in_proj_z": (H, lv * Dv, 5), "out_proj": (lv * Dv, H, 5),
            "q_proj": (H, Hq * 2 * D, 5), "k_proj": (H, Hk * D, 5), "v_proj": (H, Hk * D, 5),
            "o_proj": (Hq * D, H, 5), "lm_head": (H, cfg.vocab_size, 6), "fc": (2 * H, H, 3)}
    plain = {"embed_tokens.weight": (cfg.vocab_size, H), "A_log": (lv,), "dt_bias": (lv,),
             "conv1d.weight": (conv, 1, cfg.linear_conv_kernel_dim), "in_proj_a.weight": (lv, H),
             "in_proj_b.weight": (lv, H), "q_norm.weight": (D,), "k_norm.weight": (D,), "gate.weight": (E, H),
             "shared_expert_gate.weight": (1, H)}
    t: dict = {}
    for name in expected_names(cfg, mtp=True):
        key = name if name.startswith(("mtp.", "lm_head")) else FP.PREFIX + name
        last = name.split(".")[-2] if name.endswith(".trellis") else None
        if name.endswith(".trellis"):
            if ".experts." in name:
                Kin, N, k = (I, H, 3) if last == "down_proj" else (H, I, 3)
            elif ".shared_expert." in name:
                Kin, N, k = (Is, H, 5) if last == "down_proj" else (H, Is, 5)
            else:
                Kin, N, k = proj[last]
            base = key[: -len("trellis")]
            t[base + "trellis"] = torch.randint(-32768, 32767, (Kin // 16, N // 16, 16 * k), generator=g,
                                                dtype=torch.int32).to(torch.int16)
            t[base + "suh"] = torch.randn(Kin, generator=g).half()
            t[base + "svh"] = torch.randn(N, generator=g).half()
            t[base + "mul1"] = torch.tensor(FP.MUL1 - (1 << 32), dtype=torch.int32)
            continue
        tail = max((s for s in plain if name.endswith(s)), key=len, default=None)    # the router's gate is a suffix too
        shape = plain[tail] if tail is not None else ((Dv,) if name.endswith("linear_attn.norm.weight") else (H,))
        scale = 1.0 if tail == "embed_tokens.weight" else 0.1
        t[key] = (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16)
    d = tempfile.mkdtemp(prefix="ornith-host-")
    fn = "model-00001-of-00001.safetensors"
    save_file(t, os.path.join(d, fn))
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": {k: fn for k in t}}, f)
    raw = {"architectures": ["Qwen3_5MoeForConditionalGeneration"], "model_type": "qwen3_5_moe",
           "text_config": dict(TEXT), "quantization_config": {"quant_method": "exl3", "bits": 3.0, "head_bits": 6}}
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(raw, f)
    _PACK.append(d)
    return d


def _attn_rows(q, kc, vc, ctl, anc, ns, bufs=None, ks=None, vs=None):
    """`kernels.attn_rows` on the host: its reference, a row at a time, in bf16."""
    import torch
    from engine.models.qwen3_5_moe import kernels as AK
    return AK.attn_rows_reference(q, kc, vc, ctl, anc, ks, vs).to(torch.bfloat16)


_PATCHED: list = []


def _patch() -> None:
    """Once a process: Flash-Next's stand-ins (shared with families/flashnext.py's), this family's attention rows,
    and its own row step taped for the stand-in's graph replay (Flash-Next's `rows_step` is, this one overrides it;
    its commit and MTP chain are Flash-Next's, taped there)."""
    if _PATCHED:
        return
    import fn_host
    from engine.models.qwen3_5_moe import kernels as AK
    from engine.models.qwen3_5_moe.engine import Qwen35MoeEngine
    from families import flashnext as FN
    if not FN._PATCHED:
        FN._PATCHED.append(fn_host.kernels(FN._Patch()))
    cuda = FN._PATCHED[0]
    AK.attn_rows = _attn_rows
    fn = Qwen35MoeEngine.__dict__["rows_step"]

    def rows_step(self, *a, **k):
        out = fn(self, *a, **k)
        cuda.note(self, lambda: fn(self, *a, **k), True)
        return out
    rows_step.__wrapped__ = fn
    Qwen35MoeEngine.rows_step = rows_step
    _PATCHED.append(cuda)


class OrnithDriver(FlashNextDriver):
    family = "qwen3_5_moe"
    joint_kind = "lone"

    def lane(self):
        from engine.models.qwen3_5_moe.serving import Qwen35MoeServing
        return Qwen35MoeServing(self.eng, CAP)


def build(perturb: bool = False) -> OrnithDriver:
    from engine.models.qwen3_5_moe.engine import Qwen35MoeEngine
    from engine.models.qwen3_5_moe.load import load
    _patch()
    idx, W, banks, _ = load(pack(), "cpu", log=None, mtp=True)
    eng = Qwen35MoeEngine(idx.cfg, W, banks, device="cpu", max_len=CAP)
    if perturb:
        if PERTURB not in eng.W:
            raise KeyError(f"{PERTURB} is not among the loaded weights")
        one_ulp(eng.W[PERTURB])
    return OrnithDriver(eng)
