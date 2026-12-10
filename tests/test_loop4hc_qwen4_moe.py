"""Unit, numerical-parity, host E2E, config/loader, and CUDA row-invariance tests for `loop4hc_qwen4_moe`.

Run on CPU host:
    nice -n 10 pytest -v tests/test_loop4hc_qwen4_moe.py
"""

from __future__ import annotations

import glob
import importlib.util
import contextlib
import json
import math
import os
import re
import sys
import tempfile
import types

try:
    import pytest
except ImportError:
    from scriptmode import Skip as _ScriptSkip

    class _Approx:
        def __init__(self, expected: float, rel: float = 1e-6, abs_: float = 1e-12):
            self.expected, self.rel, self.abs_ = expected, rel, abs_

        def __eq__(self, other) -> bool:
            return math.isclose(float(other), float(self.expected), rel_tol=self.rel, abs_tol=self.abs_)

    @contextlib.contextmanager
    def _raises(exc_type, match: str | None = None):
        try:
            yield
        except exc_type as exc:
            if match is not None and not re.search(match, str(exc)):
                raise AssertionError(f"{exc!r} did not match {match!r}") from exc
            return
        raise AssertionError(f"expected {exc_type.__name__} to be raised")

    class _Mark:
        @staticmethod
        def skipif(cond: bool, reason: str = ""):
            def _dec(fn):
                return fn
            return _dec

    def _skip(reason: str = ""):
        raise _ScriptSkip(reason)

    pytest = types.SimpleNamespace(raises=_raises, approx=_Approx, skip=_skip, mark=_Mark())
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engine import models as M  # noqa: E402
from engine.methods.passes.runtime import Runtime  # noqa: E402
from engine.methods.passes.selfcheck import self_check  # noqa: E402
from engine.methods.passes.trace import Recorder  # noqa: E402
from engine.methods.serving import build as BLD  # noqa: E402
from engine.models.loop4hc_qwen4_moe import bridge as BR  # noqa: E402
from engine.models.loop4hc_qwen4_moe import describe as L4D  # noqa: E402
from engine.models.loop4hc_qwen4_moe.config import (  # noqa: E402
    Loop4HCQwen4MoeConfig,
    config_from_dict as l4_config_from_dict,
)
from engine.models.qwen4_moe import describe as Q4D  # noqa: E402
from engine.models.qwen4_moe import names as Q4N  # noqa: E402
from engine.models.qwen4_moe import ple as PLE  # noqa: E402
from engine.models.qwen4_moe.config import config_from_dict as q4_config_from_dict  # noqa: E402


# ------------------------------------------------------------------ Independent reference bridge math
def _ref_unweighted_rmsnorm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + eps)


def _ref_rms_match(src: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    sf = src.float()
    rf = ref.float()
    src_rms = torch.sqrt(torch.mean(sf * sf, dim=-1, keepdim=True) + eps)
    ref_rms = torch.sqrt(torch.mean(rf * rf, dim=-1, keepdim=True) + eps)
    return sf * (ref_rms / src_rms)


def _ref_clamp(idx: int, n_slots: int) -> int:
    return 0 if n_slots <= 0 else max(0, min(int(idx), n_slots - 1))


def _ref_bailout_gate(
    base: torch.Tensor,
    tilde: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    bailout_max: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    prefix = base.shape[:-2]
    d_norm = _ref_unweighted_rmsnorm(tilde.float() - base.float(), eps=eps).reshape(*prefix, -1)
    z = (d_norm @ w.float().unsqueeze(-1)) + b.float().reshape(1)
    return (float(bailout_max) * torch.sigmoid(z)).unsqueeze(-1)


def _ref_workspace_entry(
    tensors: dict[str, torch.Tensor],
    anchor: torch.Tensor,
    prev_states: list[torch.Tensor],
    *,
    p_idx: int,
    rem_idx: int,
    hc_count: int,
    hidden_size: int,
    query_dim: int,
    eps: float = 1e-6,
    use_rms_match_delta: bool = True,
    bailout_max: float = 0.15,
) -> torch.Tensor:
    """Verbatim standalone FP32 reference for Depth-AttnRes WorkspaceEntry."""
    pfx = "workspace_entry."
    orig_dtype = anchor.dtype
    prefix = anchor.shape[:-1]
    dev = anchor.device
    max_ep = int(tensors[f"{pfx}q_pass_emb"].shape[0])
    pi = _ref_clamp(p_idx, max_ep)
    ri = _ref_clamp(rem_idx, max_ep)

    q_proj = tensors[f"{pfx}q_proj"].float().to(dev)
    k_proj = tensors[f"{pfx}k_proj"].float().to(dev)
    q_hor = (tensors[f"{pfx}q_pass_emb"][pi].float() + tensors[f"{pfx}q_rem_emb"][ri].float()).to(dev)
    bias_list = [tensors[f"{pfx}anchor_logit_bias"].float()]
    sb_src = tensors[f"{pfx}slot_bias"].float()
    for j in range(len(prev_states)):
        bias_list.append(sb_src[_ref_clamp(j, max_ep)])
    slot_biases = torch.stack(bias_list, dim=0).to(dev)
    norm_s_w1 = (1.0 + tensors[f"{pfx}norm_s.weight"].float()).to(dev)
    norm_a_w1 = (1.0 + tensors[f"{pfx}norm_a.weight"].float()).to(dev)
    entry_a_t = tensors[f"{pfx}entry_a"].float().t().contiguous().to(dev)
    entry_b_t = tensors[f"{pfx}entry_b"].float().t().contiguous().to(dev)
    g_open = torch.tanh(
        tensors[f"{pfx}g_open_base"].float()
        + tensors[f"{pfx}g_open_pass"][pi].float()
        + tensors[f"{pfx}g_open_rem"][ri].float()
    ).to(dev)
    g_mix = torch.tanh(
        tensors[f"{pfx}g_mix_base"].float()
        + tensors[f"{pfx}g_mix_pass"][pi].float()
        + tensors[f"{pfx}g_mix_rem"][ri].float()
    ).to(dev)

    af = anchor.reshape(*prefix, hc_count, hidden_size).float()
    cands = [af] + [_ref_rms_match(s.reshape(*prefix, hc_count, hidden_size).float(), af, eps) for s in prev_states]
    cand_stack = torch.stack(cands, dim=-3)

    a_unit = _ref_unweighted_rmsnorm(af, eps)
    q = torch.einsum("...hd,hdq->...hq", a_unit, q_proj) + q_hor
    c_unit = _ref_unweighted_rmsnorm(cand_stack, eps)
    k = torch.einsum("...khd,hdq->...khq", c_unit, k_proj)

    logits = torch.einsum("...hq,...khq->...kh", q, k) * (1.0 / math.sqrt(query_dim)) + slot_biases
    alpha = F.softmax(logits, dim=-2)
    s_tilde = torch.einsum("...kh,...khd->...hd", alpha, cand_stack)

    ns = (_ref_unweighted_rmsnorm(s_tilde, eps) * norm_s_w1).flatten(-2)
    na = (_ref_unweighted_rmsnorm(af, eps) * norm_a_w1).flatten(-2)
    delta4 = ((torch.cat([ns, na], dim=-1) @ entry_a_t) @ entry_b_t).reshape_as(af)
    delta_eff = _ref_rms_match(delta4, af, eps) if use_rms_match_delta else delta4
    if f"{pfx}bailout_w" in tensors:
        bmax = (
            float(tensors[f"{pfx}bailout_max"].float().reshape(-1)[0].item())
            if f"{pfx}bailout_max" in tensors
            else float(tensors["bailout_max"].float().reshape(-1)[0].item())
            if "bailout_max" in tensors
            else float(bailout_max)
        )
        bt = _ref_bailout_gate(
            af, s_tilde,
            tensors[f"{pfx}bailout_w"].float().to(dev),
            tensors[f"{pfx}bailout_b"].float().to(dev),
            bmax, eps=eps,
        )
        out4 = af + bt * (g_open * (s_tilde - af) + g_mix * delta_eff)
    else:
        out4 = af + g_open * (s_tilde - af) + g_mix * delta_eff
    return out4.flatten(-2).to(orig_dtype)


def _ref_cross_pass_mixer(
    tensors: dict[str, torch.Tensor],
    x: torch.Tensor,
    prev_taps: list[torch.Tensor],
    *,
    layer_id: int,
    p_idx: int,
    rem_idx: int,
    hc_count: int,
    hidden_size: int,
    query_dim: int,
    eps: float = 1e-6,
    use_rms_match_delta: bool = True,
    bailout_max: float = 0.15,
) -> torch.Tensor:
    """Verbatim standalone FP32 reference for Depth-AttnRes CrossPassMixer."""
    pfx = f"cross_pass_mixers.{layer_id}."
    orig_dtype = x.dtype
    prefix = x.shape[:-1]
    dev = x.device
    max_ep = int(tensors[f"{pfx}q_pass_emb"].shape[0])
    pi = _ref_clamp(p_idx, max_ep)
    ri = _ref_clamp(rem_idx, max_ep)

    q_proj = tensors[f"{pfx}q_proj"].float().to(dev)
    k_proj = tensors[f"{pfx}k_proj"].float().to(dev)
    q_hor = (tensors[f"{pfx}q_pass_emb"][pi].float() + tensors[f"{pfx}q_rem_emb"][ri].float()).to(dev)
    bias_list = [tensors[f"{pfx}self_logit_bias"].float()]
    sb_src = tensors[f"{pfx}slot_bias"].float()
    for j in range(len(prev_taps)):
        bias_list.append(sb_src[_ref_clamp(j, max_ep)])
    slot_biases = torch.stack(bias_list, dim=0).to(dev)
    norm_w1 = (1.0 + tensors[f"{pfx}norm.weight"].float()).to(dev)
    mix_a_t = tensors[f"{pfx}mix_a"].float().t().contiguous().to(dev)
    mix_b_t = tensors[f"{pfx}mix_b"].float().t().contiguous().to(dev)
    g_state = torch.tanh(
        tensors[f"{pfx}g_state_base"].float()
        + tensors[f"{pfx}g_state_pass"][pi].float()
        + tensors[f"{pfx}g_state_rem"][ri].float()
    ).to(dev)
    gamma = torch.tanh(
        tensors[f"{pfx}gamma_base"].float()
        + tensors[f"{pfx}gamma_pass"][pi].float()
        + tensors[f"{pfx}gamma_rem"][ri].float()
    ).to(dev)

    xf = x.reshape(*prefix, hc_count, hidden_size).float()
    cands = [xf] + [_ref_rms_match(m.reshape(*prefix, hc_count, hidden_size).float(), xf, eps) for m in prev_taps]
    cand_stack = torch.stack(cands, dim=-3)

    x_unit = _ref_unweighted_rmsnorm(xf, eps)
    q = torch.einsum("...hd,hdq->...hq", x_unit, q_proj) + q_hor
    c_unit = _ref_unweighted_rmsnorm(cand_stack, eps)
    k = torch.einsum("...khd,hdq->...khq", c_unit, k_proj)

    logits = torch.einsum("...hq,...khq->...kh", q, k) * (1.0 / math.sqrt(query_dim)) + slot_biases
    alpha = F.softmax(logits, dim=-2)
    m_tilde = torch.einsum("...kh,...khd->...hd", alpha, cand_stack)

    u_flat = (_ref_unweighted_rmsnorm(m_tilde, eps) * norm_w1).flatten(-2)
    delta4 = ((u_flat @ mix_a_t) @ mix_b_t).reshape_as(xf)
    delta_eff = _ref_rms_match(delta4, xf, eps) if use_rms_match_delta else delta4
    if f"{pfx}bailout_w" in tensors:
        bmax = (
            float(tensors[f"{pfx}bailout_max"].float().reshape(-1)[0].item())
            if f"{pfx}bailout_max" in tensors
            else float(tensors["bailout_max"].float().reshape(-1)[0].item())
            if "bailout_max" in tensors
            else float(bailout_max)
        )
        bt = _ref_bailout_gate(
            xf, m_tilde,
            tensors[f"{pfx}bailout_w"].float().to(dev),
            tensors[f"{pfx}bailout_b"].float().to(dev),
            bmax, eps=eps,
        )
        out4 = xf + bt * (g_state * (m_tilde - xf) + gamma * delta_eff)
    else:
        out4 = xf + g_state * (m_tilde - xf) + gamma * delta_eff
    return out4.flatten(-2).to(orig_dtype)


def _ref_apply_loop_cd_hidden(
    final_stream: torch.Tensor,
    ref_stream: torch.Tensor,
    omega_buf: torch.Tensor,
    *,
    hc_count: int = 4,
    eps: float = 1e-6,
) -> torch.Tensor:
    orig_dtype = final_stream.dtype
    hidden = final_stream.shape[-1] // hc_count
    mf = final_stream.reshape(*final_stream.shape[:-1], hc_count, hidden).float()
    rf = ref_stream.reshape(*ref_stream.shape[:-1], hc_count, hidden).float()
    om = omega_buf.to(device=mf.device, dtype=torch.float32)
    extrap = mf + om * (mf - rf)
    matched = _ref_rms_match(extrap, mf, eps=eps)
    out = torch.where(om != 0.0, matched, mf)
    return out.flatten(-2).to(orig_dtype)


def _find_cached_fp32_sidecar() -> str | None:
    env_p = (os.environ.get("LOOP4HC_TEST_SIDECAR") or "").strip()
    if env_p and os.path.isfile(env_p):
        return env_p
    hf_home = os.path.expanduser(os.environ.get("HF_HOME", "~/.cache/huggingface"))
    hub = os.path.join(hf_home, "hub")
    if os.path.isdir(hub):
        for pat in (
            os.path.join(hub, "**", "export", "loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors"),
            os.path.join(hub, "**", "loop4hc", "loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors"),
        ):
            hits = sorted(glob.glob(pat, recursive=True))
            if hits:
                return hits[-1]
    return None


def _load_external_ref_layers_module():
    ref_path = (os.environ.get("LOOP4HC_REF_LAYERS") or "").strip()
    if not ref_path or not os.path.isfile(ref_path):
        return None
    spec = importlib.util.spec_from_file_location("_loop4hc_ext_ref_layers", ref_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ Synthetic 6-layer Qwen4-MoE + Loop4-HC helpers
def _rand(shape, g: torch.Generator, scale: float = 0.08, dtype=torch.float32) -> torch.Tensor:
    return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(dtype)


def _make_synthetic_sidecar(
    *,
    hc_count: int = 4,
    hidden_size: int = 64,
    entry_rank: int = 16,
    mixer_rank: int = 16,
    query_dim: int = 8,
    mixer_layers: tuple[int, ...] = (3,),
    max_ep: int = 3,
    seed: int = 123,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    sd_dim = hc_count * hidden_size
    out: dict[str, torch.Tensor] = {}

    pfx = "workspace_entry."
    out[f"{pfx}q_proj"] = _rand((hc_count, hidden_size, query_dim), g, 0.15)
    out[f"{pfx}k_proj"] = _rand((hc_count, hidden_size, query_dim), g, 0.15)
    out[f"{pfx}q_pass_emb"] = _rand((max_ep, hc_count, query_dim), g, 0.2)
    out[f"{pfx}q_rem_emb"] = _rand((max_ep, hc_count, query_dim), g, 0.2)
    out[f"{pfx}anchor_logit_bias"] = _rand((hc_count,), g, 0.3)
    out[f"{pfx}slot_bias"] = _rand((max_ep, hc_count), g, 0.3)
    out[f"{pfx}norm_s.weight"] = _rand((hc_count, hidden_size), g, 0.08)
    out[f"{pfx}norm_a.weight"] = _rand((hc_count, hidden_size), g, 0.08)
    out[f"{pfx}entry_a"] = _rand((entry_rank, 2 * sd_dim), g, 0.1)
    out[f"{pfx}entry_b"] = _rand((sd_dim, entry_rank), g, 0.1)
    out[f"{pfx}g_open_base"] = _rand((hc_count, hidden_size), g, 0.25)
    out[f"{pfx}g_open_pass"] = _rand((max_ep, hc_count, hidden_size), g, 0.15)
    out[f"{pfx}g_open_rem"] = _rand((max_ep, hc_count, hidden_size), g, 0.15)
    out[f"{pfx}g_mix_base"] = _rand((hc_count, hidden_size), g, 0.25)
    out[f"{pfx}g_mix_pass"] = _rand((max_ep, hc_count, hidden_size), g, 0.15)
    out[f"{pfx}g_mix_rem"] = _rand((max_ep, hc_count, hidden_size), g, 0.15)

    for lid in mixer_layers:
        mp = f"cross_pass_mixers.{lid}."
        out[f"{mp}q_proj"] = _rand((hc_count, hidden_size, query_dim), g, 0.15)
        out[f"{mp}k_proj"] = _rand((hc_count, hidden_size, query_dim), g, 0.15)
        out[f"{mp}q_pass_emb"] = _rand((max_ep, hc_count, query_dim), g, 0.2)
        out[f"{mp}q_rem_emb"] = _rand((max_ep, hc_count, query_dim), g, 0.2)
        out[f"{mp}self_logit_bias"] = _rand((hc_count,), g, 0.3)
        out[f"{mp}slot_bias"] = _rand((max_ep, hc_count), g, 0.3)
        out[f"{mp}norm.weight"] = _rand((hc_count, hidden_size), g, 0.08)
        out[f"{mp}mix_a"] = _rand((mixer_rank, sd_dim), g, 0.1)
        out[f"{mp}mix_b"] = _rand((sd_dim, mixer_rank), g, 0.1)
        out[f"{mp}g_state_base"] = _rand((hc_count, hidden_size), g, 0.25)
        out[f"{mp}g_state_pass"] = _rand((max_ep, hc_count, hidden_size), g, 0.15)
        out[f"{mp}g_state_rem"] = _rand((max_ep, hc_count, hidden_size), g, 0.15)
        out[f"{mp}gamma_base"] = _rand((hc_count, hidden_size), g, 0.25)
        out[f"{mp}gamma_pass"] = _rand((max_ep, hc_count, hidden_size), g, 0.15)
        out[f"{mp}gamma_rem"] = _rand((max_ep, hc_count, hidden_size), g, 0.15)
    return out


def _tiny_6layer_raw_config(
    *,
    num_passes: int = 3,
    loop_cd_omega: float = 0.0,
    as_loop4hc_arch: bool = True,
) -> dict:
    num_layers = 6
    layer_types = ["full_attention" if ((i + 1) % 4 == 0) else "linear_attention" for i in range(num_layers)]
    return {
        "architectures": (
            ["Loop4HCQwen4MoeForConditionalGeneration"]
            if as_loop4hc_arch
            else ["Qwen4MoeForConditionalGeneration"]
        ),
        "model_type": "loop4hc_qwen4_moe" if as_loop4hc_arch else "qwen4_moe",
        "image_token_id": 120,
        "video_token_id": 121,
        "vision_start_token_id": 122,
        "vision_end_token_id": 123,
        "language_model_only": False,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 64,
            "num_hidden_layers": num_layers,
            "layer_types": layer_types,
            "hc_count": 4,
            "hc_lowrank": 16,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 16,
            "indexer_compress_ratio": 4,
            "indexer_budget": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "output_gate_type": "sigmoid",
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "norm_topk_prob": True,
            "ple_layer_ids": [2],
            "ple_embed_dim": 64,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 4,
            "ngram_vocab_size_base": 29,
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
            "vocab_size": 128,
            "eos_token_id": 3,
            "bos_token_id": 3,
            "tie_word_embeddings": False,
        },
        "loop4hc": {
            "core_start": 2,
            "core_end": 4,
            "mixer_layers": [3],
            "num_passes": num_passes,
            "entry_rank": 16,
            "mixer_rank": 16,
            "query_dim": 8,
            "loop_cd_omega": loop_cd_omega,
        },
    }


def _make_tiny_state_dict(cfg: Loop4HCQwen4MoeConfig, seed: int = 42, dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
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
        prefix = f"model.language_model.layers.{li}."
        for hc_name in ("attn_hyper_connection", "mlp_hyper_connection"):
            hp = f"{prefix}{hc_name}."
            t[hp + "hc_norm.weight"] = _rand((HC,), g, 0.05, dtype)
            t[hp + "input_mix_weight_down.weight"] = _rand((R, HC), g, 0.06, dtype)
            t[hp + "input_mix_weight_up.weight"] = _rand((HC, R), g, 0.06, dtype)
            t[hp + "block_inject_weight.weight"] = _rand((hc, HC), g, 0.06, dtype)

        if cfg.is_full(li):
            sa = f"{prefix}self_attn."
            t[sa + "q_proj.weight"] = _rand((cfg.num_attention_heads * 2 * cfg.head_dim, H), g, 0.08, dtype)
            t[sa + "k_proj.weight"] = _rand((cfg.num_key_value_heads * cfg.head_dim, H), g, 0.08, dtype)
            t[sa + "v_proj.weight"] = _rand((cfg.num_key_value_heads * cfg.head_dim, H), g, 0.08, dtype)
            t[sa + "o_proj.weight"] = _rand((H, cfg.num_attention_heads * cfg.head_dim), g, 0.08, dtype)
            t[sa + "q_norm.weight"] = _rand((cfg.head_dim,), g, 0.05, dtype)
            t[sa + "k_norm.weight"] = _rand((cfg.head_dim,), g, 0.05, dtype)
            t[sa + "indexer.index_qk_proj.weight"] = _rand(
                ((cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim, H), g, 0.08, dtype
            )
            t[sa + "indexer.q_layernorm.weight"] = _rand((cfg.indexer_head_dim,), g, 0.05, dtype)
            t[sa + "indexer.k_layernorm.weight"] = _rand((cfg.indexer_head_dim,), g, 0.05, dtype)
        else:
            la = f"{prefix}linear_attn."
            t[la + "in_proj_qkv.weight"] = _rand((cfg.linear_conv_dim, H), g, 0.08, dtype)
            t[la + "in_proj_z.weight"] = _rand((cfg.linear_value_dim, H), g, 0.08, dtype)
            t[la + "out_proj.weight"] = _rand((H, cfg.linear_value_dim), g, 0.08, dtype)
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
        t[mp + "experts.gate_up_proj"] = _rand((cfg.num_experts, 2 * cfg.moe_intermediate_size, H), g, 0.08, dtype)
        t[mp + "experts.down_proj"] = _rand((cfg.num_experts, H, cfg.moe_intermediate_size), g, 0.08, dtype)

        if cfg.has_ple(li):
            p = f"{prefix}ple."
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
            t[p + "ple_embedding.ngram_embedding.weight"] = _rand((padded, cfg.ple_row_dim), g, 0.1, dtype)
    return t


def _ref_rms_plus_one(x: torch.Tensor, w: torch.Tensor, eps: float, group_size: int | None = None) -> torch.Tensor:
    orig = x.shape
    xf = x.float()
    if group_size is not None:
        xf = xf.reshape(*orig[:-1], -1, group_size)
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if group_size is not None:
        y = y.reshape(orig)
    return (y * (1.0 + w.float())).to(x.dtype)


def _ref_hc_open(h: torch.Tensor, sd: dict, prefix: str, hc: int, H: int, eps: float, use_combine: bool = True):
    hn = _ref_rms_plus_one(h, sd[prefix + "hc_norm.weight"], eps, group_size=H)
    d = F.silu(F.linear(hn, sd[prefix + "input_mix_weight_down.weight"]) / hc)
    u = torch.sigmoid(F.linear(d, sd[prefix + "input_mix_weight_up.weight"])).unflatten(-1, (hc, H))
    mixed = (u * hn.unflatten(-1, (hc, H))).mean(dim=-2)
    if not use_combine:
        return mixed
    inj = 2.0 * torch.sigmoid(F.linear(hn, sd[prefix + "block_inject_weight.weight"]) / hc)
    return mixed, h, inj


def _ref_layer_forward(
    cfg: Loop4HCQwen4MoeConfig,
    sd: dict[str, torch.Tensor],
    li: int,
    h: torch.Tensor,
    ids: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Independent full-sequence FP32 execution of one Qwen4-MoE decoder layer (fresh per-virtual-layer state)."""
    T = int(h.shape[1])
    H, hc, eps = cfg.hidden_size, cfg.hc_count, cfg.rms_norm_eps
    rd = cfg.rotary_dim
    lp = f"model.language_model.layers.{li}."

    def rot(x, c, s):
        xr, xn = x[..., :rd], x[..., rd:]
        xh = torch.cat((-xr[..., rd // 2:], xr[..., :rd // 2]), dim=-1)
        return torch.cat((xr * c + xh * s, xn), dim=-1)

    if ids is not None and cfg.has_ple(li):
        pp = lp + "ple."
        ng = PLE.NGramHash.from_config(cfg, ple_index=cfg.ple_index(li))
        ctx = torch.full((1, ng.context_len), ng.eos, dtype=torch.long)
        rids = ng.ids(ids, ctx)
        pe = F.embedding(rids, sd[pp + "ple_embedding.ngram_embedding.weight"]).flatten(-2)
        kn = _ref_rms_plus_one(F.linear(pe, sd[pp + "key_proj.weight"]), sd[pp + "norm_key.weight"], eps, H).unflatten(-1, (hc, H))
        val = F.linear(pe, sd[pp + "value_proj.weight"])
        qn = _ref_rms_plus_one(h, sd[pp + "norm_query.weight"], eps, H).unflatten(-1, (hc, H))
        gate = (kn * qn).sum(dim=-1, keepdim=True) / math.sqrt(H)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = (torch.sigmoid(gate) * val.unsqueeze(-2)).flatten(-2)
        gvn = _ref_rms_plus_one(gv, sd[pp + "norm_conv.weight"], eps, H)
        w_c = sd[pp + "conv1d.weight"]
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
        qkv = F.silu(F.conv1d(qkv, conv_w, None, padding=cfg.linear_conv_kernel_dim - 1, groups=cfg.linear_conv_dim)[:, :, :T]).transpose(1, 2)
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
        co = torch.stack(outs, dim=0)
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
        q_s = rot(_ref_rms_plus_one(q_s, sd[sa + "q_norm.weight"], eps), cos.unsqueeze(2), sin.unsqueeze(2))
        k_s = rot(_ref_rms_plus_one(k_s, sd[sa + "k_norm.weight"], eps), cos.unsqueeze(2), sin.unsqueeze(2))
        nhi, ihd, ratio = cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_compress_ratio
        iqk = F.linear(x, sd[sa + "indexer.index_qk_proj.weight"])
        iq_s, ik_s = torch.split(iqk, [nhi * ihd, ihd], dim=-1)
        iq_s = rot(_ref_rms_plus_one(iq_s.view(1, T, nhi, ihd), sd[sa + "indexer.q_layernorm.weight"], eps), cos.unsqueeze(2), sin.unsqueeze(2))
        nblk_all = T // ratio
        if nblk_all > 0:
            g_k = ik_s[0, :nblk_all * ratio].view(nblk_all, ratio, ihd).mean(dim=1)
            g_k = _ref_rms_plus_one(g_k, sd[sa + "indexer.k_layernorm.weight"], eps)
            g_k = rot(g_k, cos[0, torch.arange(nblk_all) * ratio], sin[0, torch.arange(nblk_all) * ratio])
        rep = Hq // Hk
        top_b = cfg.indexer_budget // ratio
        outs = []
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
    return h_in + (sub_m.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)


def _ref_loop4hc_forward_full(
    cfg: Loop4HCQwen4MoeConfig,
    sd: dict[str, torch.Tensor],
    sidecar: dict[str, torch.Tensor] | None,
    input_ids: list[int],
) -> torch.Tensor:
    """Independent step-by-step FP32 reference for the complete Loop4-HC forward pass."""
    ids = torch.tensor([input_ids], dtype=torch.long)
    seq_len = ids.shape[1]
    H, hc, eps = cfg.hidden_size, cfg.hc_count, cfg.rms_norm_eps
    P = "model.language_model."
    h = F.embedding(ids, sd[P + "embed_tokens.weight"]).repeat(1, 1, hc)

    rd = cfg.rotary_dim
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, rd, 2, dtype=torch.float32) / rd))
    freqs = torch.outer(torch.arange(seq_len, dtype=torch.float32), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().unsqueeze(0)
    sin = emb.sin().unsqueeze(0)

    cs, ce, T = cfg.core_start, cfg.core_end, cfg.num_passes
    mixer_set = set(cfg.mixer_layers)

    # Prelude
    for lid in range(0, cs):
        h = _ref_layer_forward(cfg, sd, lid, h, ids, cos, sin)
    anchor = h

    # Pass 0
    taps: dict[int, list[torch.Tensor]] = {lid: [] for lid in cfg.mixer_layers}
    for lid in range(cs, ce):
        h = _ref_layer_forward(cfg, sd, lid, h, None, cos, sin)
        if lid in mixer_set:
            taps[lid].append(h)
    m0 = h
    exits = [m0]

    # Recurrent passes p = 1 .. T - 1
    for p in range(1, T):
        p_idx, rem_idx = p - 1, T - 1 - p
        if sidecar is not None:
            h = _ref_workspace_entry(
                sidecar, anchor, exits,
                p_idx=p_idx, rem_idx=rem_idx,
                hc_count=hc, hidden_size=H, query_dim=cfg.query_dim, eps=eps,
                use_rms_match_delta=cfg.use_rms_match_delta,
                bailout_max=cfg.bailout_max,
            )
        else:
            h = anchor
        for lid in range(cs, ce):
            h = _ref_layer_forward(cfg, sd, lid, h, None, cos, sin)
            if lid in mixer_set:
                if sidecar is not None:
                    h = _ref_cross_pass_mixer(
                        sidecar, h, taps[lid],
                        layer_id=lid, p_idx=p_idx, rem_idx=rem_idx,
                        hc_count=hc, hidden_size=H, query_dim=cfg.query_dim, eps=eps,
                        use_rms_match_delta=cfg.use_rms_match_delta,
                        bailout_max=cfg.bailout_max,
                    )
                taps[lid].append(h)
        exits.append(h)

    if T > 1 and cfg.loop_cd_omega != 0.0:
        omega_buf = torch.tensor([cfg.loop_cd_omega], dtype=torch.float32)
        h = _ref_apply_loop_cd_hidden(h, m0, omega_buf, hc_count=hc, eps=eps)

    # Coda
    for lid in range(ce, cfg.num_hidden_layers):
        h = _ref_layer_forward(cfg, sd, lid, h, None, cos, sin)
    x_end = _ref_hc_open(h, sd, P + "hyper_connection_mixer.", hc, H, eps, False)
    return F.linear(x_end[0], sd["lm_head.weight"])


# ------------------------------------------------------------------ Test 1: Bridge numerical parity (real FP32 sidecar)
def test_bridge_numerical_parity_against_reference():
    from safetensors.torch import load_file

    ckpt_path = _find_cached_fp32_sidecar()
    if ckpt_path is not None:
        tensors = load_file(ckpt_path, device="cpu")
        hc, H, rank, qdim = 4, 2048, 128, 64
        mixer_layers = (15, 19, 23, 27)
    else:
        hc, H, rank, qdim = 4, 64, 16, 8
        mixer_layers = (15, 19, 23, 27)
        tensors = _make_synthetic_sidecar(
            hc_count=hc, hidden_size=H, entry_rank=rank, mixer_rank=rank,
            query_dim=qdim, mixer_layers=mixer_layers, seed=77,
        )

    ext_mod = _load_external_ref_layers_module()
    g = torch.Generator().manual_seed(2026)
    dev = torch.device("cpu")
    T = 3

    for dt in (torch.bfloat16, torch.float32):
        anchor_4 = _rand((4, hc * H), g, 0.4, dt)
        s0_4 = _rand((4, hc * H), g, 0.4, dt)
        s1_4 = _rand((4, hc * H), g, 0.4, dt)

        shared: dict[str, torch.Tensor] = {}
        for p in range(1, T):
            p_idx, rem_idx = p - 1, T - 1 - p
            prev_4 = [s0_4] if p == 1 else [s0_4, s1_4]

            we_plain = BR.Loop4HCPreFoldedWorkspaceEntry(hc, H, rank, qdim, num_candidates=p + 1)
            we_plain.load_from_ckpt(tensors, p_idx=p_idx, rem_idx=rem_idx, dev=dev)
            we_shared = BR.Loop4HCPreFoldedWorkspaceEntry(hc, H, rank, qdim, num_candidates=p + 1)
            we_shared.load_from_ckpt(tensors, p_idx=p_idx, rem_idx=rem_idx, dev=dev, shared=shared)

            # M=1 exact bitwise match against standalone reference (and external reference module when set)
            got1 = we_plain(anchor_4[:1], [x[:1] for x in prev_4])
            ref1 = _ref_workspace_entry(
                tensors, anchor_4[:1], [x[:1] for x in prev_4],
                p_idx=p_idx, rem_idx=rem_idx, hc_count=hc, hidden_size=H, query_dim=qdim,
            )
            assert torch.equal(got1, ref1), f"WE M=1 mismatch p={p} dt={dt}: {(got1.float() - ref1.float()).abs().max()}"
            if ext_mod is not None:
                ext_we = ext_mod.Loop4HCPreFoldedWorkspaceEntry(hc, H, rank, qdim, num_candidates=p + 1)
                ext_we.load_from_ckpt(tensors, p_idx=p_idx, rem_idx=rem_idx, dev=dev)
                assert torch.equal(got1, ext_we(anchor_4[:1], [x[:1] for x in prev_4]))

            # M=4 bitwise row-invariance vs M=1 + shared buffer bitwise identity
            got4 = we_plain(anchor_4, prev_4)
            got4_sh = we_shared(anchor_4, prev_4)
            assert torch.equal(got4, got4_sh)
            for r in range(4):
                single_r = we_plain(anchor_4[r:r + 1], [x[r:r + 1] for x in prev_4])[0]
                assert torch.equal(got4[r], single_r), f"WE row-invariance broken at r={r}, p={p}, dt={dt}"

            # CrossPassMixers across all 4 QSA exit layers
            for lid in mixer_layers:
                mx_plain = BR.Loop4HCPreFoldedCrossPassMixer(hc, H, rank, qdim, num_candidates=p + 1)
                mx_plain.load_from_ckpt(tensors, layer_id=lid, p_idx=p_idx, rem_idx=rem_idx, dev=dev)
                mx_shared = BR.Loop4HCPreFoldedCrossPassMixer(hc, H, rank, qdim, num_candidates=p + 1)
                mx_shared.load_from_ckpt(tensors, layer_id=lid, p_idx=p_idx, rem_idx=rem_idx, dev=dev, shared=shared)

                got_m1 = mx_plain(anchor_4[:1], [x[:1] for x in prev_4])
                ref_m1 = _ref_cross_pass_mixer(
                    tensors, anchor_4[:1], [x[:1] for x in prev_4],
                    layer_id=lid, p_idx=p_idx, rem_idx=rem_idx, hc_count=hc, hidden_size=H, query_dim=qdim,
                )
                assert torch.equal(got_m1, ref_m1), f"MX M=1 mismatch lid={lid} p={p} dt={dt}"
                if ext_mod is not None:
                    ext_mx = ext_mod.Loop4HCPreFoldedCrossPassMixer(hc, H, rank, qdim, num_candidates=p + 1)
                    ext_mx.load_from_ckpt(tensors, layer_id=lid, p_idx=p_idx, rem_idx=rem_idx, dev=dev)
                    assert torch.equal(got_m1, ext_mx(anchor_4[:1], [x[:1] for x in prev_4]))

                got_m4 = mx_plain(anchor_4, prev_4)
                assert torch.equal(got_m4, mx_shared(anchor_4, prev_4))
                for r in range(4):
                    sr = mx_plain(anchor_4[r:r + 1], [x[r:r + 1] for x in prev_4])[0]
                    assert torch.equal(got_m4[r], sr), f"MX row-invariance broken lid={lid} r={r} p={p} dt={dt}"

        # LoopCD-Hidden parity + zero-omega exact identity + row-invariance
        for omega_val in (0.0, 0.15):
            om_buf = torch.tensor([omega_val], dtype=torch.float32)
            cd1 = BR.apply_loop_cd_hidden(s1_4[:1], s0_4[:1], om_buf, hc_count=hc)
            ref_cd1 = _ref_apply_loop_cd_hidden(s1_4[:1], s0_4[:1], om_buf, hc_count=hc)
            assert torch.equal(cd1, ref_cd1)
            if omega_val == 0.0:
                assert torch.equal(cd1, s1_4[:1])
            cd4 = BR.apply_loop_cd_hidden(s1_4, s0_4, om_buf, hc_count=hc)
            for r in range(4):
                assert torch.equal(cd4[r], BR.apply_loop_cd_hidden(s1_4[r:r + 1], s0_4[r:r + 1], om_buf, hc_count=hc)[0])


# ------------------------------------------------------------------ Test 2: Host E2E (6-layer synthetic)
def _run_host_e2e_t1_and_zero_init_match_stock_bitwise(dtype: torch.dtype) -> None:
    raw_stock = _tiny_6layer_raw_config(num_passes=1, as_loop4hc_arch=False)
    cfg_stock = q4_config_from_dict(raw_stock)
    raw_t1 = _tiny_6layer_raw_config(num_passes=1, as_loop4hc_arch=True)
    cfg_t1 = l4_config_from_dict(raw_t1)
    raw_t3 = _tiny_6layer_raw_config(num_passes=3, as_loop4hc_arch=True)
    cfg_t3 = l4_config_from_dict(raw_t3)

    sd = _make_tiny_state_dict(cfg_t3, seed=17, dtype=dtype)
    loaded_stock = Q4N.host_loaded(cfg_stock, sd, dtype=dtype)
    loaded_t1 = Q4N.host_loaded(cfg_t1, sd, dtype=dtype)
    loaded_t3 = Q4N.host_loaded(cfg_t3, sd, dtype=dtype)

    m_stock = Q4D.describe(cfg_stock, loaded_stock, device="cpu", max_len=128, dtype=dtype)
    m_t1 = L4D.describe(cfg_t1, loaded_t1, device="cpu", max_len=128, dtype=dtype, sidecar_tensors=None)
    m_t3 = L4D.describe(cfg_t3, loaded_t3, device="cpu", max_len=128, dtype=dtype, sidecar_tensors=None)

    assert len(m_t1.sites) == 12
    assert len(m_t3.sites) == 20  # 6 + (3-1)*2 = 10 virtual layers * 2 sites

    # Verify zero base-weight duplication across virtual passes of core physical layers 2 and 3.
    moe_ops = [s.op for s in m_t3.sites if isinstance(s.op, Q4D.Qwen4MoEOp)]
    assert len(moe_ops) == 10
    assert moe_ops[2].bank is moe_ops[4].bank is moe_ops[6].bank
    assert moe_ops[3].bank is moe_ops[5].bank is moe_ops[7].bank

    rt_stock = Runtime(m_stock, "cpu", 128)
    rt_t1 = Runtime(m_t1, "cpu", 128)
    rt_t3 = Runtime(m_t3, "cpu", 128)

    prompt = [10, 21, 5, 42, 17, 3, 88, 19, 7, 33, 64, 12, 91]  # 13 tokens -> sparse QSA + EOS PLE reset
    extra = [23, 3, 77, 15]

    st_s, st_1, st_3 = rt_stock.new_state(128), rt_t1.new_state(128), rt_t3.new_state(128)
    lg_s = rt_stock.prompt(st_s, prompt, head="all")
    lg_1 = rt_t1.prompt(st_1, prompt, head="all")
    lg_3 = rt_t3.prompt(st_3, prompt, head="all")
    assert torch.equal(lg_1, lg_s), f"T=1 prefill != stock ({dtype})"
    assert torch.equal(lg_3, lg_s), f"T=3 zero-init prefill != stock ({dtype})"

    for tok in extra:
        o_s = rt_stock.decode(tok, st_s)["logits"][0]
        o_1 = rt_t1.decode(tok, st_1)["logits"][0]
        o_3 = rt_t3.decode(tok, st_3)["logits"][0]
        st_s.length += 1
        st_1.length += 1
        st_3.length += 1
        assert torch.equal(o_1, o_s), f"T=1 decode != stock ({dtype})"
        assert torch.equal(o_3, o_s), f"T=3 zero-init decode != stock ({dtype})"


def test_host_e2e_t1_and_zero_init_match_stock_bitwise():
    for dt in (torch.bfloat16, torch.float32):
        _run_host_e2e_t1_and_zero_init_match_stock_bitwise(dt)


def _run_host_e2e_t3_nonzero_sidecar_reference_parity_and_twin_selfcheck(omega: float) -> None:
    raw_t3 = _tiny_6layer_raw_config(num_passes=3, loop_cd_omega=omega, as_loop4hc_arch=True)
    cfg_t3 = l4_config_from_dict(raw_t3)
    raw_t1 = _tiny_6layer_raw_config(num_passes=1, as_loop4hc_arch=False)
    cfg_t1 = q4_config_from_dict(raw_t1)

    sidecar = _make_synthetic_sidecar(
        hc_count=cfg_t3.hc_count,
        hidden_size=cfg_t3.hidden_size,
        entry_rank=cfg_t3.entry_rank,
        mixer_rank=cfg_t3.mixer_rank,
        query_dim=cfg_t3.query_dim,
        mixer_layers=cfg_t3.mixer_layers,
        seed=55,
    )
    prompt = [10, 21, 5, 42, 17, 3, 88, 19, 7, 33, 64, 12, 91]
    extra = [23, 3, 77, 15]

    # 1) FP32 exact numerical parity against independent step-by-step reference
    sd_f32 = _make_tiny_state_dict(cfg_t3, seed=29, dtype=torch.float32)
    loaded_f32 = Q4N.host_loaded(cfg_t3, sd_f32, dtype=torch.float32)
    m_f32 = L4D.describe(cfg_t3, loaded_f32, device="cpu", max_len=128, dtype=torch.float32, sidecar_tensors=sidecar)
    rt_f32 = Runtime(m_f32, "cpu", 128)

    ref_all = _ref_loop4hc_forward_full(cfg_t3, sd_f32, sidecar, prompt + extra)
    st = rt_f32.new_state(128)
    lg_pf = rt_f32.prompt(st, prompt, head="all")
    pf_diff = (lg_pf - ref_all[:len(prompt)]).abs().max().item()
    assert pf_diff < 5e-6, f"FP32 prefill diff {pf_diff:.3e} >= 5e-6 (omega={omega})"

    max_dec = 0.0
    for j, tok in enumerate(extra):
        lg = rt_f32.decode(tok, st)["logits"][0]
        st.length += 1
        max_dec = max(max_dec, (lg - ref_all[len(prompt) + j]).abs().max().item())
    assert max_dec < 5e-6, f"FP32 decode diff {max_dec:.3e} >= 5e-6 (omega={omega})"

    # Ensure bridges genuinely altered outputs compared to stock T=1
    m_stock = Q4D.describe(cfg_t1, Q4N.host_loaded(cfg_t1, sd_f32, dtype=torch.float32), device="cpu", max_len=128, dtype=torch.float32)
    rt_stock = Runtime(m_stock, "cpu", 128)
    lg_stock = rt_stock.prompt(rt_stock.new_state(128), prompt, head="all")
    assert (lg_pf - lg_stock).abs().max().item() > 1e-3, "non-zero sidecar had no effect on logits"

    # 2) BF16 full load-time self_check (chains M=2,4,8 + tree + 2-lane verify_multi + image restore)
    sd_bf16 = _make_tiny_state_dict(cfg_t3, seed=29, dtype=torch.bfloat16)
    loaded_bf16 = Q4N.host_loaded(cfg_t3, sd_bf16, dtype=torch.bfloat16)
    m_bf16 = L4D.describe(cfg_t3, loaded_bf16, device="cpu", max_len=128, dtype=torch.bfloat16, sidecar_tensors=sidecar)
    rt_bf16 = Runtime(m_bf16, "cpu", 128)

    res = self_check(rt_bf16, prompt, steps=8, widths=(2, 4, 8), log=None)
    assert res["ok"], f"BF16 self_check failed (omega={omega}): {res}"

    # 3) passes/trace.py D49 guard: zero arithmetic outside bound Steps
    st_tr = rt_bf16.new_state(128)
    with Recorder() as rec:
        rt_bf16.prompt(st_tr, prompt[:6], head="last", trace=rec)
    assert rec.outside() == [], f"ops outside bound Steps during chunk prefill: {rec.outside()[:4]}"
    with Recorder() as rec2:
        rt_bf16.decode(extra[0], st_tr, trace=rec2)
    assert rec2.outside() == [], f"ops outside bound Steps during decode: {rec2.outside()[:4]}"


def test_host_e2e_t3_nonzero_sidecar_reference_parity_and_twin_selfcheck():
    for om in (0.0, 0.15):
        _run_host_e2e_t3_nonzero_sidecar_reference_parity_and_twin_selfcheck(om)


# ------------------------------------------------------------------ Test 3: Arch registry, knobs & bundled load()
def test_arch_registry_knobs_and_bundled_load(monkeypatch):
    from safetensors.torch import save_file

    # Registry routing: Loop4HC architectures/model_type route to loop4hc_qwen4_moe; stock routes to qwen4_moe
    raw_cond = _tiny_6layer_raw_config(num_passes=3, as_loop4hc_arch=True)
    assert M.architecture(raw_cond).name == "loop4hc_qwen4_moe"
    raw_causal = dict(raw_cond["text_config"], architectures=["Loop4HCQwen4MoeForCausalLM"], model_type="loop4hc_qwen4_moe", loop4hc=raw_cond["loop4hc"])
    assert M.architecture(raw_causal).name == "loop4hc_qwen4_moe"
    raw_stock = _tiny_6layer_raw_config(num_passes=1, as_loop4hc_arch=False)
    assert M.architecture(raw_stock).name == "qwen4_moe"

    # Knob overrides via QWEN38_LOOP4HC_*
    monkeypatch.setenv("QWEN38_LOOP4HC_NUM_PASSES", "2")
    monkeypatch.setenv("QWEN38_LOOP4HC_LOOP_CD_OMEGA", "0.25")
    monkeypatch.setenv("QWEN38_LOOP4HC_SIDECAR_PREC", "bf16")
    monkeypatch.setenv("QWEN38_LOOP4HC_CKPT_PATH", "none")
    cfg_ov = l4_config_from_dict(raw_cond)
    assert cfg_ov.num_passes == 2
    assert cfg_ov.num_virtual_layers == 6 + 1 * 2
    assert cfg_ov.loop_cd_omega == pytest.approx(0.25)
    assert cfg_ov.sidecar_prec == "bf16"
    assert cfg_ov.sidecar_path is None

    monkeypatch.setenv("QWEN38_LOOP4HC_SIDECAR_PREC", "fp8")
    with pytest.raises(ValueError, match="LOOP4HC_SIDECAR_PREC"):
        l4_config_from_dict(raw_cond)

    monkeypatch.delenv("QWEN38_LOOP4HC_NUM_PASSES", raising=False)
    monkeypatch.delenv("QWEN38_LOOP4HC_LOOP_CD_OMEGA", raising=False)
    monkeypatch.delenv("QWEN38_LOOP4HC_SIDECAR_PREC", raising=False)
    monkeypatch.delenv("QWEN38_LOOP4HC_CKPT_PATH", raising=False)

    # Bundled directory load() + build.build() end-to-end (including CostModel + protocol check + self_check)
    cfg_base = l4_config_from_dict(raw_cond)
    sd = _make_tiny_state_dict(cfg_base, seed=91, dtype=torch.bfloat16)
    sidecar = _make_synthetic_sidecar(
        hc_count=cfg_base.hc_count,
        hidden_size=cfg_base.hidden_size,
        entry_rank=cfg_base.entry_rank,
        mixer_rank=cfg_base.mixer_rank,
        query_dim=cfg_base.query_dim,
        mixer_layers=cfg_base.mixer_layers,
        seed=92,
    )
    with tempfile.TemporaryDirectory() as td:
        l4_dir = os.path.join(td, "loop4hc")
        os.makedirs(l4_dir, exist_ok=True)
        sc_fp32 = os.path.join(l4_dir, "loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors")
        sc_bf16 = os.path.join(l4_dir, "loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors")
        save_file(sidecar, sc_fp32)
        save_file({k: v.to(torch.bfloat16) for k, v in sidecar.items()}, sc_bf16)
        save_file(sd, os.path.join(td, "model.safetensors"))

        cfg_doc = json.loads(json.dumps(raw_cond))
        cfg_doc["loop4hc"]["sidecar_fp32"] = "loop4hc/loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors"
        cfg_doc["loop4hc"]["sidecar_bf16"] = "loop4hc/loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors"
        with open(os.path.join(td, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg_doc, f)

        cfg_loaded, loaded, timing = L4D.load(td, device="cpu", log=None)
        assert cfg_loaded.sidecar_path == os.path.abspath(sc_fp32)
        assert loaded.sidecar_tensors is not None
        assert "loop4hc-t3-fp32" in timing["notes"]

        monkeypatch.setenv("QWEN38_LOOP4HC_SIDECAR_PREC", "bf16")
        cfg_bf16 = M.REGISTRY["loop4hc_qwen4_moe"].load_config(td)
        assert cfg_bf16.sidecar_path == os.path.abspath(sc_bf16)
        monkeypatch.delenv("QWEN38_LOOP4HC_SIDECAR_PREC", raising=False)

        srv, info = BLD.build(L4D.FAMILY, td, max_len=128, tok=None, log=None, device="cpu", check=True, arch_side_slots=True)
        assert info["self_check"]["ok"], info["self_check"]
        cm = srv.cost()
        assert cm.section_bytes > 0 and cm.view_bytes_per_token > 0
        assert cm.prefill_tok_s == pytest.approx(L4D.PREFILL_TOK_S_EST)

        # Standalone flat Loop4HCQwen4MoeForCausalLM config (model_type='loop4hc_qwen4_moe', no text_config)
        flat_doc = dict(raw_causal)
        flat_doc["loop4hc"] = dict(cfg_doc["loop4hc"])
        with open(os.path.join(td, "config.json"), "w", encoding="utf-8") as f:
            json.dump(flat_doc, f)
        cfg_flat, loaded_flat, _ = L4D.load(td, device="cpu", log=None)
        assert cfg_flat.num_hidden_layers == 6 and cfg_flat.num_virtual_layers == 10
        assert loaded_flat.sidecar_tensors is not None


# ------------------------------------------------------------------ Test 4: CUDA row-invariance & CUDA Graph safety
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_cuda_row_invariance_and_cudagraph_safety():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA GPU")
    from safetensors.torch import load_file

    dev = torch.device("cuda")
    ckpt_path = _find_cached_fp32_sidecar()
    if ckpt_path is not None:
        tensors = load_file(ckpt_path, device="cpu")
        hc, H, rank, qdim = 4, 2048, 128, 64
        mixer_layer = 15
    else:
        hc, H, rank, qdim = 4, 2048, 128, 64
        mixer_layer = 15
        tensors = _make_synthetic_sidecar(
            hc_count=hc, hidden_size=H, entry_rank=rank, mixer_rank=rank,
            query_dim=qdim, mixer_layers=(mixer_layer,), seed=303,
        )

    g = torch.Generator(device="cpu").manual_seed(404)
    # 1) Direct `_row_invariant_fp32_mm` twin test across M=1 vs M=2,4,8,16,32
    x_full = _rand((32, 2 * hc * H), g, 0.3, torch.float32).to(dev)
    w_t = _rand((2 * hc * H, rank), g, 0.1, torch.float32).to(dev)
    ref_rows = torch.cat([BR._row_invariant_fp32_mm(x_full[i:i + 1], w_t) for i in range(32)], dim=0)
    for m in (2, 4, 8, 16, 32):
        got = BR._row_invariant_fp32_mm(x_full[:m], w_t)
        assert torch.equal(got, ref_rows[:m]), f"_row_invariant_fp32_mm row-invariance failed at M={m}"

    # 2) WorkspaceEntry & CrossPassMixer & LoopCD-Hidden bitwise twin test across M=1 vs M=2,4,8,16,32
    anchor = _rand((32, hc * H), g, 0.4, torch.bfloat16).to(dev)
    s0 = _rand((32, hc * H), g, 0.4, torch.bfloat16).to(dev)
    s1 = _rand((32, hc * H), g, 0.4, torch.bfloat16).to(dev)

    for p, prev_full in ((1, [s0]), (2, [s0, s1])):
        we = BR.Loop4HCPreFoldedWorkspaceEntry(hc, H, rank, qdim, num_candidates=p + 1)
        we.load_from_ckpt(tensors, p_idx=p - 1, rem_idx=2 - p, dev=dev)
        we_single = torch.cat([we(anchor[i:i + 1], [s[i:i + 1] for s in prev_full]) for i in range(32)], dim=0)
        for m in (2, 4, 8, 16, 32):
            got = we(anchor[:m], [s[:m] for s in prev_full])
            assert torch.equal(got, we_single[:m]), f"CUDA WorkspaceEntry p={p} failed bitwise row-invariance at M={m}"

        # Parity check vs FP32 reference
        ref_we = _ref_workspace_entry(
            tensors, anchor[:4], [s[:4] for s in prev_full],
            p_idx=p - 1, rem_idx=2 - p, hc_count=hc, hidden_size=H, query_dim=qdim,
        )
        assert (we(anchor[:4], [s[:4] for s in prev_full]).float() - ref_we.float()).abs().max().item() < 5e-2

        mx = BR.Loop4HCPreFoldedCrossPassMixer(hc, H, rank, qdim, num_candidates=p + 1)
        mx.load_from_ckpt(tensors, layer_id=mixer_layer, p_idx=p - 1, rem_idx=2 - p, dev=dev)
        mx_single = torch.cat([mx(anchor[i:i + 1], [s[i:i + 1] for s in prev_full]) for i in range(32)], dim=0)
        for m in (2, 4, 8, 16, 32):
            got = mx(anchor[:m], [s[:m] for s in prev_full])
            assert torch.equal(got, mx_single[:m]), f"CUDA CrossPassMixer p={p} failed bitwise row-invariance at M={m}"

    om_buf = torch.tensor([0.15], dtype=torch.float32, device=dev)
    cd_single = torch.cat([BR.apply_loop_cd_hidden(s1[i:i + 1], s0[i:i + 1], om_buf, hc_count=hc) for i in range(32)], dim=0)
    for m in (2, 4, 8, 16, 32):
        got = BR.apply_loop_cd_hidden(s1[:m], s0[:m], om_buf, hc_count=hc)
        assert torch.equal(got, cd_single[:m]), f"CUDA apply_loop_cd_hidden failed bitwise row-invariance at M={m}"

    # 3) CUDA Graph capture & replay safety (zero host syncs)
    we_g = BR.Loop4HCPreFoldedWorkspaceEntry(hc, H, rank, qdim, num_candidates=3)
    we_g.load_from_ckpt(tensors, p_idx=1, rem_idx=0, dev=dev)
    mx_g = BR.Loop4HCPreFoldedCrossPassMixer(hc, H, rank, qdim, num_candidates=3)
    mx_g.load_from_ckpt(tensors, layer_id=mixer_layer, p_idx=1, rem_idx=0, dev=dev)

    in_a = anchor[:4].clone()
    in_0 = s0[:4].clone()
    in_1 = s1[:4].clone()
    out_buf = torch.empty_like(in_a)
    for _ in range(2):
        y = we_g(in_a, [in_0, in_1])
        y = mx_g(y, [in_0, in_1])
        out_buf.copy_(BR.apply_loop_cd_hidden(y, in_0, om_buf, hc_count=hc))
    torch.cuda.synchronize()
    expected = out_buf.clone()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = we_g(in_a, [in_0, in_1])
        y = mx_g(y, [in_0, in_1])
        out_buf.copy_(BR.apply_loop_cd_hidden(y, in_0, om_buf, hc_count=hc))
    out_buf.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_buf, expected), "CUDA Graph replay did not match eager output bitwise"

    # 4) CUDA chunk prefill (`M > 32`) parity against M=1 row-invariant path (WorkspaceEntry + CrossPassMixer)
    a_big = _rand((64, hc * H), g, 0.4, torch.bfloat16).to(dev)
    s0_big = _rand((64, hc * H), g, 0.4, torch.bfloat16).to(dev)
    s1_big = _rand((64, hc * H), g, 0.4, torch.bfloat16).to(dev)
    we_chunk = we_g(a_big, [s0_big, s1_big])
    we_ref_row0 = we_g(a_big[:1], [s0_big[:1], s1_big[:1]])
    assert (we_chunk[:1].float() - we_ref_row0.float()).abs().max().item() < 5e-2
    mx_chunk = mx_g(a_big, [s0_big, s1_big])
    mx_ref_row0 = mx_g(a_big[:1], [s0_big[:1], s1_big[:1]])
    assert (mx_chunk[:1].float() - mx_ref_row0.float()).abs().max().item() < 5e-2

    # 5) Explicit FP32 CUDA chunk stays pure FP32 (never silently downgraded to BF16)
    a_f32 = _rand((64, hc * H), g, 0.4, torch.float32).to(dev)
    s0_f32 = _rand((64, hc * H), g, 0.4, torch.float32).to(dev)
    s1_f32 = _rand((64, hc * H), g, 0.4, torch.float32).to(dev)
    we_f32_chunk = we_g(a_f32, [s0_f32, s1_f32])
    we_f32_row0 = we_g(a_f32[:1], [s0_f32[:1], s1_f32[:1]])
    assert (we_f32_chunk[:1] - we_f32_row0).abs().max().item() < 1e-4


def test_config_validation_profile_and_bf16_cache_sharing(tmp_path):
    """Non-finite omega refuses, fallback sidecar precision updates, _profile_of matches .env, and BF16 cache shares."""
    from engine.models.loop4hc_qwen4_moe.config import config_from_dict
    from engine.models.loop4hc_qwen4_moe.describe import _profile_of
    import engine.models.loop4hc_qwen4_moe.bridge as BR

    assert _profile_of("/models/loop4hc-v30-qwen4-35b-a3b-nvfp4") == "loop4hc-v30-qwen4-35b-a3b-nvfp4"
    assert _profile_of("/models/loop4hc-v30-qwen4-35b-a3b-fp8") == "loop4hc-v30-qwen4-35b-a3b-fp8"

    raw = {
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 32,
            "num_hidden_layers": 6,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 16,
            "shared_expert_intermediate_size": 16,
            "vocab_size": 64,
            "max_position_embeddings": 128,
            "hc_count": 4,
            "hc_lowrank": 8,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention", "linear_attention", "full_attention"],
            "indexer_n_heads": 2,
            "indexer_head_dim": 16,
            "indexer_budget": 16,
            "indexer_compress_ratio": 4,
            "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.5},
        },
        "loop4hc": {"core_start": 1, "core_end": 5, "mixer_layers": [3], "num_passes": 3, "entry_rank": 4, "mixer_rank": 4, "query_dim": 4},
    }
    try:
        config_from_dict(raw, loop_cd_omega=float("nan"))
        raise AssertionError("expected ValueError for NaN loop_cd_omega")
    except ValueError as exc:
        assert "finite" in str(exc)

    l4_dir = tmp_path / "loop4hc"
    l4_dir.mkdir()
    bf16_stub = l4_dir / "loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors"
    bf16_stub.write_bytes(b"")
    cfg = config_from_dict(raw, path=str(tmp_path), sidecar_prec="fp32")
    assert cfg.sidecar_prec == "bf16" and cfg.sidecar_path == str(bf16_stub)

    shared = {}
    tensors = _make_synthetic_sidecar(
        hc_count=4, hidden_size=8, entry_rank=4, mixer_rank=4, query_dim=4, mixer_layers=(3,), max_ep=2,
    )
    we1 = BR.Loop4HCPreFoldedWorkspaceEntry(4, 8, 4, 4, num_candidates=2)
    we2 = BR.Loop4HCPreFoldedWorkspaceEntry(4, 8, 4, 4, num_candidates=3)
    we1.load_from_ckpt(tensors, p_idx=0, rem_idx=1, dev=torch.device("cpu"), shared=shared)
    we2.load_from_ckpt(tensors, p_idx=1, rem_idx=0, dev=torch.device("cpu"), shared=shared)
    assert we1._get_bf16_projs() is we2._get_bf16_projs()


# ------------------------------------------------------------------ Test 5: v3.0 compat + v3.1 bailout & delta mode
def _add_bailout_tensors(
    sidecar: dict[str, torch.Tensor],
    *,
    hc_count: int,
    hidden_size: int,
    mixer_layers: tuple[int, ...],
    bailout_max: float | None = None,
    seed: int = 909,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    out = {k: v.clone() for k, v in sidecar.items()}
    sd = hc_count * hidden_size
    out["workspace_entry.bailout_w"] = _rand((sd,), g, 0.2)
    out["workspace_entry.bailout_b"] = _rand((1,), g, 0.5)
    if bailout_max is not None:
        out["workspace_entry.bailout_max"] = torch.tensor([float(bailout_max)], dtype=torch.float32)
    for lid in mixer_layers:
        mp = f"cross_pass_mixers.{lid}."
        out[f"{mp}bailout_w"] = _rand((sd,), g, 0.2)
        out[f"{mp}bailout_b"] = _rand((1,), g, 0.5)
        if bailout_max is not None:
            out[f"{mp}bailout_max"] = torch.tensor([float(bailout_max)], dtype=torch.float32)
    return out


def test_v30_exact_compat_and_v31_bailout_step0_and_row_invariance(tmp_path):
    from safetensors.torch import save_file

    hc, H, rank, qdim = 4, 64, 16, 8
    dev = torch.device("cpu")
    g = torch.Generator().manual_seed(3131)

    # 1) v3.0 exact compatibility (76-tensor sidecar across 4 mixer layers: 16 + 4*15 = 76)
    v30_layers = (15, 19, 23, 27)
    v30 = _make_synthetic_sidecar(
        hc_count=hc, hidden_size=H, entry_rank=rank, mixer_rank=rank,
        query_dim=qdim, mixer_layers=v30_layers, max_ep=3, seed=77,
    )
    assert len(v30) == 76, len(v30)

    for dt in (torch.bfloat16, torch.float32):
        a4 = _rand((4, hc * H), g, 0.4, dt)
        s0 = _rand((4, hc * H), g, 0.4, dt)
        s1 = _rand((4, hc * H), g, 0.4, dt)

        we30 = BR.Loop4HCPreFoldedWorkspaceEntry(hc, H, rank, qdim, num_candidates=3)
        we30.load_from_ckpt(v30, p_idx=1, rem_idx=0, dev=dev)
        assert we30.use_rms_match_delta is True and not we30.has_bailout
        got_we30 = we30(a4[:1], [s0[:1], s1[:1]])
        ref_we30 = _ref_workspace_entry(
            v30, a4[:1], [s0[:1], s1[:1]],
            p_idx=1, rem_idx=0, hc_count=hc, hidden_size=H, query_dim=qdim,
            use_rms_match_delta=True,
        )
        assert torch.equal(got_we30, ref_we30), f"v3.0 WE parity mismatch ({dt})"

        mx30 = BR.Loop4HCPreFoldedCrossPassMixer(hc, H, rank, qdim, num_candidates=3)
        mx30.load_from_ckpt(v30, layer_id=15, p_idx=1, rem_idx=0, dev=dev)
        assert mx30.use_rms_match_delta is True and not mx30.has_bailout
        got_mx30 = mx30(a4[:1], [s0[:1], s1[:1]])
        ref_mx30 = _ref_cross_pass_mixer(
            v30, a4[:1], [s0[:1], s1[:1]],
            layer_id=15, p_idx=1, rem_idx=0, hc_count=hc, hidden_size=H, query_dim=qdim,
            use_rms_match_delta=True,
        )
        assert torch.equal(got_mx30, ref_mx30), f"v3.0 MX parity mismatch ({dt})"

        sc30 = BR.LoopAction(workspace_entry=we30, mixer=mx30, mixer_layer=15).scalars()
        assert "we_rms_match_delta" not in sc30 and "we_bailout_max" not in sc30
        assert "mixer_rms_match_delta" not in sc30 and "mixer_bailout_max" not in sc30

        # 2) v3.1 Step-0 identity: use_rms_match_delta=False + non-zero bailout gate + zero-init delta/open
        v31_step0 = _add_bailout_tensors(v30, hc_count=hc, hidden_size=H, mixer_layers=v30_layers, bailout_max=0.15)
        for k in ("workspace_entry.g_open_base", "workspace_entry.g_open_pass", "workspace_entry.g_open_rem",
                  "workspace_entry.entry_b"):
            v31_step0[k].zero_()
        for lid in v30_layers:
            mp = f"cross_pass_mixers.{lid}."
            for k in ("g_state_base", "g_state_pass", "g_state_rem", "mix_b"):
                v31_step0[mp + k].zero_()
        # Keep g_mix_* and gamma_* non-zero: with use_rms_match_delta=False and zero entry_b/mix_b,
        # delta stays identically 0.0 -> exact Step-0 identity (max_diff == 0.0).
        we_z = BR.Loop4HCPreFoldedWorkspaceEntry(hc, H, rank, qdim, num_candidates=2, use_rms_match_delta=False)
        we_z.load_from_ckpt(v31_step0, p_idx=0, rem_idx=0, dev=dev)
        assert we_z.has_bailout and not we_z.use_rms_match_delta
        out_we_z = we_z(a4, [s0])
        assert (out_we_z.float() - a4.float()).abs().max().item() == 0.0 and torch.equal(out_we_z, a4)

        mx_z = BR.Loop4HCPreFoldedCrossPassMixer(hc, H, rank, qdim, num_candidates=2, use_rms_match_delta=False)
        mx_z.load_from_ckpt(v31_step0, layer_id=15, p_idx=0, rem_idx=0, dev=dev)
        assert mx_z.has_bailout and not mx_z.use_rms_match_delta
        out_mx_z = mx_z(a4, [s0])
        assert (out_mx_z.float() - a4.float()).abs().max().item() == 0.0 and torch.equal(out_mx_z, a4)

        # 3) v3.1 non-zero bridge parity + CPU row-invariance (M=1 vs M=4 bitwise torch.equal) + shared buffers
        v31 = _add_bailout_tensors(v30, hc_count=hc, hidden_size=H, mixer_layers=v30_layers, bailout_max=0.22)
        shared: dict[str, torch.Tensor] = {}
        we1 = BR.Loop4HCPreFoldedWorkspaceEntry(hc, H, rank, qdim, num_candidates=2, use_rms_match_delta=False)
        we2 = BR.Loop4HCPreFoldedWorkspaceEntry(hc, H, rank, qdim, num_candidates=3, use_rms_match_delta=False)
        we1.load_from_ckpt(v31, p_idx=0, rem_idx=1, dev=dev, shared=shared)
        we2.load_from_ckpt(v31, p_idx=1, rem_idx=0, dev=dev, shared=shared)
        assert we1.bailout_w is we2.bailout_w and we1.bailout_b is we2.bailout_b
        assert we2.bailout_max == pytest.approx(0.22)

        got_we1 = we2(a4[:1], [s0[:1], s1[:1]])
        ref_we1 = _ref_workspace_entry(
            v31, a4[:1], [s0[:1], s1[:1]],
            p_idx=1, rem_idx=0, hc_count=hc, hidden_size=H, query_dim=qdim,
            use_rms_match_delta=False, bailout_max=0.22,
        )
        assert torch.equal(got_we1, ref_we1), f"v3.1 WE M=1 mismatch ({dt})"
        assert not torch.equal(got_we1, got_we30), "v3.1 bailout + un-matched delta must differ from v3.0"
        got_we4 = we2(a4, [s0, s1])
        for r in range(4):
            assert torch.equal(got_we4[r], we2(a4[r:r + 1], [s0[r:r + 1], s1[r:r + 1]])[0]), (
                f"v3.1 WE CPU row-invariance broken at r={r} ({dt})"
            )

        mx1 = BR.Loop4HCPreFoldedCrossPassMixer(hc, H, rank, qdim, num_candidates=2, use_rms_match_delta=False)
        mx2 = BR.Loop4HCPreFoldedCrossPassMixer(hc, H, rank, qdim, num_candidates=3, use_rms_match_delta=False)
        mx1.load_from_ckpt(v31, layer_id=15, p_idx=0, rem_idx=1, dev=dev, shared=shared)
        mx2.load_from_ckpt(v31, layer_id=15, p_idx=1, rem_idx=0, dev=dev, shared=shared)
        assert mx1.bailout_w is mx2.bailout_w and mx1.bailout_b is mx2.bailout_b
        got_mx1 = mx2(a4[:1], [s0[:1], s1[:1]])
        ref_mx1 = _ref_cross_pass_mixer(
            v31, a4[:1], [s0[:1], s1[:1]],
            layer_id=15, p_idx=1, rem_idx=0, hc_count=hc, hidden_size=H, query_dim=qdim,
            use_rms_match_delta=False, bailout_max=0.22,
        )
        assert torch.equal(got_mx1, ref_mx1), f"v3.1 MX M=1 mismatch ({dt})"
        assert not torch.equal(got_mx1, got_mx30), "v3.1 MX bailout + un-matched delta must differ from v3.0"
        got_mx4 = mx2(a4, [s0, s1])
        for r in range(4):
            assert torch.equal(got_mx4[r], mx2(a4[r:r + 1], [s0[r:r + 1], s1[r:r + 1]])[0]), (
                f"v3.1 MX CPU row-invariance broken at r={r} ({dt})"
            )

        sc31 = BR.LoopAction(workspace_entry=we2, mixer=mx2, mixer_layer=15).scalars()
        assert sc31["we_rms_match_delta"] is False and sc31["mixer_rms_match_delta"] is False
        assert "we_bailout_max" in sc31 and "mixer_bailout_max" in sc31

    # 3b) Per-stream RMSNorm axis check: deliberately distinct stream RMS scales [1.0, 10.0, 0.1, 5.0]
    scales = torch.tensor([1.0, 10.0, 0.1, 5.0], dtype=torch.float32).view(1, 4, 1)
    g_ax = torch.Generator().manual_seed(4242)
    base_ax = _rand((4, hc, H), g_ax, 0.5, torch.float32) * scales
    tilde_ax = base_ax + _rand((4, hc, H), g_ax, 0.5, torch.float32) * scales
    bw_ax = _rand((hc * H,), g_ax, 0.4, torch.float32)
    bb_ax = _rand((1,), g_ax, 0.2, torch.float32)
    got_bt = BR._bailout_gate_fp32(base_ax, tilde_ax, bw_ax, bb_ax, 0.15, eps=1e-6)
    # Exact training formula: F.linear(unweighted_rmsnorm_fp32(cand_diff, eps).flatten(-2), bw.unsqueeze(0), bb)
    train_norm = _ref_unweighted_rmsnorm(tilde_ax - base_ax, eps=1e-6).flatten(-2)
    train_bt = (0.15 * torch.sigmoid(F.linear(train_norm, bw_ax.unsqueeze(0), bb_ax))).unsqueeze(-1)
    assert (got_bt - train_bt).abs().max().item() < 1e-6, (got_bt - train_bt).abs().max().item()
    # Must differ meaningfully from an incorrect flat RMSNorm over HC * H
    wrong_flat = _ref_unweighted_rmsnorm((tilde_ax - base_ax).flatten(-2), eps=1e-6)
    wrong_bt = (0.15 * torch.sigmoid(F.linear(wrong_flat, bw_ax.unsqueeze(0), bb_ax))).unsqueeze(-1)
    assert (got_bt - wrong_bt).abs().max().item() > 1e-3, "per-stream RMSNorm should differ from flat RMSNorm"

    # Partial bailout gate (missing bailout_b) must raise ValueError
    bad_v31 = dict(v30)
    bad_v31["workspace_entry.bailout_w"] = torch.zeros(hc * H)
    we_bad = BR.Loop4HCPreFoldedWorkspaceEntry(hc, H, rank, qdim, num_candidates=2)
    with pytest.raises(ValueError, match="partial bailout gate"):
        we_bad.load_from_ckpt(bad_v31, p_idx=0, rem_idx=0, dev=dev)

    # 4) Full 6-layer host E2E T=2: v3.1 Step-0 matches stock bitwise, v3.1 non-zero matches FP32 ref + passes self_check
    raw_stock = _tiny_6layer_raw_config(num_passes=1, as_loop4hc_arch=False)
    cfg_stock = q4_config_from_dict(raw_stock)
    raw_v31 = _tiny_6layer_raw_config(num_passes=2, as_loop4hc_arch=True)
    raw_v31["loop4hc"]["use_rms_match_delta"] = False
    raw_v31["loop4hc"]["bailout_max"] = 0.15
    cfg_v31 = l4_config_from_dict(raw_v31)
    assert cfg_v31.use_rms_match_delta is False and cfg_v31.bailout_max == pytest.approx(0.15)
    assert cfg_v31.num_virtual_layers == 6 + 1 * 2

    sd_f32 = _make_tiny_state_dict(cfg_v31, seed=41, dtype=torch.float32)
    sc_base = _make_synthetic_sidecar(
        hc_count=cfg_v31.hc_count, hidden_size=cfg_v31.hidden_size,
        entry_rank=cfg_v31.entry_rank, mixer_rank=cfg_v31.mixer_rank,
        query_dim=cfg_v31.query_dim, mixer_layers=cfg_v31.mixer_layers, seed=88,
    )
    sc_step0 = _add_bailout_tensors(sc_base, hc_count=cfg_v31.hc_count, hidden_size=cfg_v31.hidden_size,
                                    mixer_layers=cfg_v31.mixer_layers)
    for k in ("workspace_entry.g_open_base", "workspace_entry.g_open_pass", "workspace_entry.g_open_rem",
              "workspace_entry.entry_b", "cross_pass_mixers.3.g_state_base", "cross_pass_mixers.3.g_state_pass",
              "cross_pass_mixers.3.g_state_rem", "cross_pass_mixers.3.mix_b"):
        sc_step0[k].zero_()

    prompt = [10, 21, 5, 42, 17, 3, 88, 19, 7, 33, 64, 12, 91]
    extra = [23, 3, 77]
    rt_stock = Runtime(Q4D.describe(cfg_stock, Q4N.host_loaded(cfg_stock, sd_f32, dtype=torch.float32),
                                    device="cpu", max_len=128, dtype=torch.float32), "cpu", 128)
    rt_step0 = Runtime(L4D.describe(cfg_v31, Q4N.host_loaded(cfg_v31, sd_f32, dtype=torch.float32),
                                    device="cpu", max_len=128, dtype=torch.float32, sidecar_tensors=sc_step0), "cpu", 128)
    st_s, st_0 = rt_stock.new_state(128), rt_step0.new_state(128)
    lg_s, lg_0 = rt_stock.prompt(st_s, prompt, head="all"), rt_step0.prompt(st_0, prompt, head="all")
    assert (lg_0 - lg_s).abs().max().item() == 0.0 and torch.equal(lg_0, lg_s)

    sc_nz = _add_bailout_tensors(sc_base, hc_count=cfg_v31.hc_count, hidden_size=cfg_v31.hidden_size,
                                 mixer_layers=cfg_v31.mixer_layers)
    rt_v31 = Runtime(L4D.describe(cfg_v31, Q4N.host_loaded(cfg_v31, sd_f32, dtype=torch.float32),
                                  device="cpu", max_len=128, dtype=torch.float32, sidecar_tensors=sc_nz), "cpu", 128)
    ref_v31 = _ref_loop4hc_forward_full(cfg_v31, sd_f32, sc_nz, prompt + extra)
    st_nz = rt_v31.new_state(128)
    lg_pf = rt_v31.prompt(st_nz, prompt, head="all")
    pf_diff = (lg_pf - ref_v31[:len(prompt)]).abs().max().item()
    assert pf_diff < 1e-5, f"v3.1 FP32 prefill diff {pf_diff:.3e} >= 1e-5"
    for j, tok in enumerate(extra):
        lg_d = rt_v31.decode(tok, st_nz)["logits"][0]
        st_nz.length += 1
        d_diff = (lg_d - ref_v31[len(prompt) + j]).abs().max().item()
        assert d_diff < 1e-5, f"v3.1 FP32 decode[{j}] diff {d_diff:.3e} >= 1e-5"

    sd_bf16 = _make_tiny_state_dict(cfg_v31, seed=41, dtype=torch.bfloat16)
    rt_v31_bf16 = Runtime(L4D.describe(cfg_v31, Q4N.host_loaded(cfg_v31, sd_bf16, dtype=torch.bfloat16),
                                       device="cpu", max_len=128, dtype=torch.bfloat16, sidecar_tensors=sc_nz), "cpu", 128)
    res = self_check(rt_v31_bf16, prompt, steps=6, widths=(2, 4, 8), log=None)
    assert res["ok"], res
    with Recorder() as rec:
        rt_v31_bf16.prompt(rt_v31_bf16.new_state(128), prompt[:6], head="last", trace=rec)
    assert rec.outside() == [], rec.outside()[:4]

    # 5) Auto-detection from safetensors __metadata__, sidecar .json, bailout_gate_max, v31 filenames & _profile_of
    assert L4D._profile_of("/models/loop4hc-v31-qwen4-35b-a3b-nvfp4") == "loop4hc-v31-qwen4-35b-a3b-nvfp4"
    assert L4D._profile_of("/models/Loop4-HC-v3.1-Qwen4-35B-A3B-NVFP4") == "loop4hc-v31-qwen4-35b-a3b-nvfp4"
    l4_dir = tmp_path / "loop4hc"
    l4_dir.mkdir()
    sc_file = l4_dir / "loop4hc_v31_qwen4_35b_fp32.safetensors"
    save_file(sc_nz, str(sc_file), metadata={"use_rms_match_delta": "false", "bailout_gate_max": "0.18"})
    raw_auto = _tiny_6layer_raw_config(num_passes=2, as_loop4hc_arch=True)
    cfg_meta = l4_config_from_dict(raw_auto, path=str(tmp_path))
    assert cfg_meta.sidecar_path == str(sc_file)
    assert cfg_meta.use_rms_match_delta is False and cfg_meta.bailout_max == pytest.approx(0.18)

    # Sidecar .json overrides safetensors __metadata__ (including `bailout_gate_max` alias)
    (l4_dir / "loop4hc_v31_qwen4_35b_fp32.json").write_text(
        json.dumps({"use_rms_match_delta": True, "bailout_gate_max": 0.25}), encoding="utf-8"
    )
    cfg_json = l4_config_from_dict(raw_auto, path=str(tmp_path))
    assert cfg_json.use_rms_match_delta is True and cfg_json.bailout_max == pytest.approx(0.25)

    # config.json['loop4hc']['bailout_gate_max'] overrides sidecar metadata
    raw_bgm = _tiny_6layer_raw_config(num_passes=2, as_loop4hc_arch=True)
    raw_bgm["loop4hc"]["bailout_gate_max"] = 0.30
    cfg_bgm = l4_config_from_dict(raw_bgm, path=str(tmp_path))
    assert cfg_bgm.bailout_max == pytest.approx(0.30)


if __name__ == "__main__":
    import scriptmode
    scriptmode.run(globals())
