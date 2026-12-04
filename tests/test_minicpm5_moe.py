"""CPU unit, reference-parity, self_check, and DSpark math tests for `engine/models/minicpm5_moe`."""

from __future__ import annotations

import json
import os
import sys
import tempfile

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from engine import models as M  # noqa: E402
from engine.methods.passes.runtime import Runtime  # noqa: E402
from engine.methods.passes.selfcheck import self_check  # noqa: E402
from engine.methods.serving.serving import JointServing  # noqa: E402
from engine.models.minicpm5_moe import describe as D  # noqa: E402
from engine.models.minicpm5_moe import names as N  # noqa: E402
from engine.models.minicpm5_moe.config import MiniCPM5MoeConfig, config_from_dict  # noqa: E402
from engine.models.minicpm5_moe.dspark_head import (  # noqa: E402
    MiniCPM5DSparkConfig,
    MiniCPM5DSparkModel,
    build_dspark_head,
)
from tools import k_rope_prep as KR  # noqa: E402


def _tiny_cfg_dict(n_layers: int = 2) -> dict:
    return {
        "architectures": ["MiniCPM5MoEForCausalLM"],
        "model_type": "minicpm5_moe",
        "bos_token_id": 0,
        "eos_token_id": [1, 130073],
        "pad_token_id": 1,
        "hidden_act": "silu",
        "hidden_size": 128,
        "intermediate_size": 256,
        "moe_intermediate_size": 64,
        "num_hidden_layers": n_layers,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "num_experts_per_tok": 4,
        "first_k_dense_replace": 1,
        "routed_scaling_factor": 3.66,
        "rms_norm_eps": 1e-6,
        "rope_theta": 5000000.0,
        "rope_scaling": None,
        "max_position_embeddings": 1024,
        "vocab_size": 256,
        "tie_word_embeddings": False,
        "use_gated_attention": True,
    }


def _make_raw_hf_weights(cfg: MiniCPM5MoeConfig, seed: int = 7, dtype=torch.bfloat16) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)

    def r(*shape, scale=0.04, dt=dtype):
        return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(dt)

    H, V = cfg.hidden_size, cfg.vocab_size
    Hq, Hk, Dh = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    I, Im = cfg.intermediate_size, cfg.moe_intermediate_size
    raw: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": r(V, H, scale=0.1),
        "model.norm.weight": (torch.ones(H) + r(H, scale=0.05, dt=torch.float32)).to(dtype),
        "lm_head.weight": r(V, H, scale=0.05),
    }
    for li in range(cfg.num_hidden_layers):
        p = f"model.layers.{li}."
        raw[p + "input_layernorm.weight"] = (torch.ones(H) + r(H, scale=0.05, dt=torch.float32)).to(dtype)
        raw[p + "post_attention_layernorm.weight"] = (torch.ones(H) + r(H, scale=0.05, dt=torch.float32)).to(dtype)
        # Interleaved [q_h | g_h] per head: shape [Hq * 2 * Dh, H]
        raw[p + "self_attn.q_proj.weight"] = r(Hq * 2 * Dh, H)
        raw[p + "self_attn.k_proj.weight"] = r(Hk * Dh, H)
        raw[p + "self_attn.v_proj.weight"] = r(Hk * Dh, H)
        raw[p + "self_attn.o_proj.weight"] = r(H, Hq * Dh)
        if cfg.is_dense(li):
            raw[p + "mlp.gate_proj.weight"] = r(I, H)
            raw[p + "mlp.up_proj.weight"] = r(I, H)
            raw[p + "mlp.down_proj.weight"] = r(H, I)
        else:
            raw[p + "mlp.gate.weight"] = r(cfg.n_routed_experts, H, scale=0.1, dt=torch.float32)
            raw[p + "mlp.gate.e_score_correction_bias"] = r(cfg.n_routed_experts, scale=0.02, dt=torch.float32)
            raw[p + "mlp.shared_experts.gate_proj.weight"] = r(cfg.shared_intermediate_size, H)
            raw[p + "mlp.shared_experts.up_proj.weight"] = r(cfg.shared_intermediate_size, H)
            raw[p + "mlp.shared_experts.down_proj.weight"] = r(H, cfg.shared_intermediate_size)
            for e in range(cfg.n_routed_experts):
                ep = f"{p}mlp.experts.{e}."
                raw[ep + "gate_proj.weight"] = r(Im, H)
                raw[ep + "up_proj.weight"] = r(Im, H)
                raw[ep + "down_proj.weight"] = r(H, Im)
    return raw


def _hf_reference_forward(cfg: MiniCPM5MoeConfig, raw: dict[str, torch.Tensor], input_ids: list[int]) -> torch.Tensor:
    """Independent textbook Transformers `MiniCPM5MoEForCausalLM` forward in fp32 (no Tandem ops)."""
    def rms(x, w):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps)) * w.float()

    def rot_half(x):
        d = x.shape[-1] // 2
        return torch.cat((-x[..., d:], x[..., :d]), dim=-1)

    T = len(input_ids)
    Hq, Hk, Dh = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    rep = Hq // Hk
    pos = torch.arange(T, dtype=torch.float32)
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, Dh, 2, dtype=torch.float32) / Dh))
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos()[None, None], emb.sin()[None, None]  # [1, 1, T, Dh]

    h = raw["model.embed_tokens.weight"].float()[torch.tensor(input_ids, dtype=torch.long)]  # [T, H]
    for li in range(cfg.num_hidden_layers):
        p = f"model.layers.{li}."
        n = rms(h, raw[p + "input_layernorm.weight"])
        # Interleaved q_proj -> split per head [q | g]
        qg = F.linear(n, raw[p + "self_attn.q_proj.weight"].float()).view(T, Hq, 2 * Dh)
        q, gate = qg.chunk(2, dim=-1)  # each [T, Hq, Dh]
        k = F.linear(n, raw[p + "self_attn.k_proj.weight"].float()).view(T, Hk, Dh)
        v = F.linear(n, raw[p + "self_attn.v_proj.weight"].float()).view(T, Hk, Dh)
        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        q = q * cos + rot_half(q) * sin
        k = k * cos + rot_half(k) * sin
        k_rep = k.repeat_interleave(rep, dim=1)
        v_rep = v.repeat_interleave(rep, dim=1)
        attn = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)  # [1, Hq, T, Dh]
        attn = attn[0].transpose(0, 1) * torch.sigmoid(gate)  # [T, Hq, Dh]
        h = h + F.linear(attn.reshape(T, Hq * Dh), raw[p + "self_attn.o_proj.weight"].float())

        n = rms(h, raw[p + "post_attention_layernorm.weight"])
        if cfg.is_dense(li):
            g = F.linear(n, raw[p + "mlp.gate_proj.weight"].float())
            u = F.linear(n, raw[p + "mlp.up_proj.weight"].float())
            mlp_out = F.linear(F.silu(g) * u, raw[p + "mlp.down_proj.weight"].float())
        else:
            logits = F.linear(n, raw[p + "mlp.gate.weight"].float())
            scores = torch.sigmoid(logits)
            biased = scores + raw[p + "mlp.gate.e_score_correction_bias"].float()
            topk_idx = torch.sort(biased, dim=-1, descending=True, stable=True).indices[:, :cfg.num_experts_per_tok]
            topk_w = torch.gather(scores, 1, topk_idx)
            topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)) * cfg.routed_scaling_factor
            routed = torch.zeros_like(n)
            for t in range(T):
                for s in range(cfg.num_experts_per_tok):
                    ex = int(topk_idx[t, s].item())
                    ep = f"{p}mlp.experts.{ex}."
                    ge = F.linear(n[t:t + 1], raw[ep + "gate_proj.weight"].float())
                    ue = F.linear(n[t:t + 1], raw[ep + "up_proj.weight"].float())
                    de = F.linear(F.silu(ge) * ue, raw[ep + "down_proj.weight"].float())
                    routed[t:t + 1] += de * topk_w[t, s]
            sg = F.linear(n, raw[p + "mlp.shared_experts.gate_proj.weight"].float())
            su = F.linear(n, raw[p + "mlp.shared_experts.up_proj.weight"].float())
            shared = F.linear(F.silu(sg) * su, raw[p + "mlp.shared_experts.down_proj.weight"].float())
            mlp_out = routed + shared
        h = h + mlp_out

    h = rms(h, raw["model.norm.weight"])
    return F.linear(h, raw["lm_head.weight"].float())


def test_config_and_registry_selection():
    raw = _tiny_cfg_dict()
    cfg = config_from_dict(raw)
    assert cfg.model_type == "minicpm5_moe"
    assert cfg.is_dense(0) and not cfg.is_dense(1)
    assert cfg.eos_token_ids == [1, 130073]
    arch = M.architecture(raw)
    assert arch.name == "minicpm5_moe"
    assert arch.spec.tool_format == "xml_attr"
    assert arch.spec.side_slots is True

    # Unsupported variants must be explicitly refused
    bad = dict(raw, use_gated_attention=False)
    try:
        config_from_dict(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("use_gated_attention=False should be refused")


def test_fp32_parity_against_hf_reference():
    cfg = config_from_dict(_tiny_cfg_dict(n_layers=2))
    raw = _make_raw_hf_weights(cfg, seed=11, dtype=torch.float32)
    ids = [3, 17, 42, 99, 12, 200, 5]
    want = _hf_reference_forward(cfg, raw, ids)

    loaded = N.host_loaded(cfg, raw, dtype=torch.float32)
    model = D.describe(cfg, loaded, device="cpu", max_len=64, dtype=torch.float32, tap_layers=())
    rt = Runtime(model, "cpu", 64)
    st = rt.new_state(64)
    got_last = rt.prompt(st, ids, head="last")
    diff = (got_last[0].float() - want[-1]).abs().max().item()
    assert diff < 1e-4, f"FP32 prompt parity max_abs_diff={diff}"

    # Verify decode step matches prompt continuation identically
    next_tok = int(want[-1].argmax().item())
    want_next = _hf_reference_forward(cfg, raw, ids + [next_tok])[-1]
    got_next = rt.decode(next_tok, st)["logits"][0]
    diff_dec = (got_next.float() - want_next).abs().max().item()
    assert diff_dec < 1e-4, f"FP32 decode parity max_abs_diff={diff_dec}"


def test_self_check_bf16_mxfp8_and_nvfp4():
    cfg = config_from_dict(_tiny_cfg_dict(n_layers=2))
    raw = _make_raw_hf_weights(cfg, seed=19, dtype=torch.bfloat16)
    prompt = [5, 11, 23, 37, 51, 67, 89, 101]

    for fmt in ("auto", "mxfp8", "nvfp4"):
        loaded = N.host_loaded(cfg, raw, experts_fmt=fmt)
        model = D.describe(cfg, loaded, device="cpu", max_len=128, dtype=torch.bfloat16, tap_layers=())
        rt = Runtime(model, "cpu", 128)
        res = self_check(rt, prompt, widths=(2, 3, 4, 7), graphs=None, log=lambda *a: None)
        assert res["ok"], f"self_check failed for experts_fmt={fmt}: {res}"


def test_compressed_tensors_nvfp4_loader_and_interleave():
    """Verify compressed-tensors (`weight_packed`/`weight_scale`/`weight_global_scale`) loading & exact scale inversion."""
    cfg = config_from_dict(_tiny_cfg_dict(n_layers=2))
    raw_bf16 = _make_raw_hf_weights(cfg, seed=29, dtype=torch.bfloat16)

    # Convert layer 0 dense MLP + layer 1 routed & shared experts into compressed-tensors NVFP4 format
    ct_raw = dict(raw_bf16)

    def _to_ct_nvfp4(prefix: str):
        w = ct_raw.pop(prefix + ".weight").float()
        N_out, K = w.shape
        amax = w.abs().amax().clamp(min=1e-12)
        # compressed-tensors stores global_scale = (448 * 6) / amax (encoding scale, reciprocal of outer multiplier)
        gs = (448.0 * 6.0) / amax
        s2 = 1.0 / gs
        wf = w.view(N_out, K // 16, 16)
        gmax = wf.abs().amax(dim=-1).clamp(min=1e-12)
        ms = (gmax / (6.0 * s2)).clamp(min=1e-6, max=448.0).to(torch.float8_e4m3fn)
        q = N._encode_e2m1_packed((wf / (ms.float() * s2).unsqueeze(-1)).clamp(-6.0, 6.0))
        ct_raw[prefix + ".weight_packed"] = q
        ct_raw[prefix + ".weight_scale"] = ms
        ct_raw[prefix + ".weight_global_scale"] = gs.reshape(1)
        ct_raw[prefix + ".input_global_scale"] = torch.tensor([1.0], dtype=torch.float32)

    for nm in ("gate_proj", "up_proj", "down_proj"):
        _to_ct_nvfp4(f"model.layers.0.mlp.{nm}")
        _to_ct_nvfp4(f"model.layers.1.mlp.shared_experts.{nm}")
        for e in range(cfg.n_routed_experts):
            _to_ct_nvfp4(f"model.layers.1.mlp.experts.{e}.{nm}")

    loaded = N.host_loaded(cfg, ct_raw)
    assert "nvfp4" in loaded.notes
    bank = loaded.experts[1]
    assert bank.interleaved is True
    assert isinstance(loaded.W["layers.0.mlp.gate_up.weight"], N.NVFP4LinearWeight)

    # Compare NVFP4 model logits against BF16 reference logits (high cosine similarity)
    prompt = [4, 9, 15, 22, 31, 44]
    m_nv = D.describe(cfg, loaded, device="cpu", max_len=128, dtype=torch.bfloat16, tap_layers=())
    rt_nv = Runtime(m_nv, "cpu", 128)
    st_nv = rt_nv.new_state(128)
    lg_nv = rt_nv.prompt(st_nv, prompt, head="last")[0].float()

    loaded_bf = N.host_loaded(cfg, raw_bf16)
    m_bf = D.describe(cfg, loaded_bf, device="cpu", max_len=128, dtype=torch.bfloat16, tap_layers=())
    rt_bf = Runtime(m_bf, "cpu", 128)
    st_bf = rt_bf.new_state(128)
    lg_bf = rt_bf.prompt(st_bf, prompt, head="last")[0].float()

    cos = F.cosine_similarity(lg_nv.unsqueeze(0), lg_bf.unsqueeze(0)).item()
    assert cos > 0.99, f"compressed-tensors NVFP4 cosine similarity too low: {cos}"

    res = self_check(rt_nv, prompt, widths=(2, 3, 5), graphs=None, log=lambda *a: None)
    assert res["ok"], res


def test_k_rope_prep_row_invariance():
    torch.manual_seed(0)
    R, Hq, Hk, D_head = 7, 8, 2, 32
    cos, sin = KR.rope_tables(64, D_head, 5000000.0, "cpu", dtype=torch.bfloat16)
    qkv = torch.randn(R, (Hq + 2 * Hk) * D_head, dtype=torch.bfloat16)
    pos = torch.arange(10, 10 + R, dtype=torch.long)
    slot = torch.arange(10, 10 + R, dtype=torch.long)

    kc_b = torch.zeros(Hk, 64, D_head, dtype=torch.bfloat16)
    vc_b = torch.zeros_like(kc_b)
    q_b = KR.qk_prep(qkv, pos, slot, None, None, cos, sin, kc_b, vc_b, Hq, Hk, 1e-6)

    kc_1 = torch.zeros_like(kc_b)
    vc_1 = torch.zeros_like(vc_b)
    q_1s = [
        KR.qk_prep(qkv[i:i + 1], pos[i:i + 1], slot[i:i + 1], None, None, cos, sin, kc_1, vc_1, Hq, Hk, 1e-6)
        for i in range(R)
    ]
    q_1 = torch.cat(q_1s, dim=0)
    assert torch.equal(q_b, q_1)
    assert torch.equal(kc_b, kc_1)
    assert torch.equal(vc_b, vc_1)


def test_dspark_markov_cs_exact_and_head_integration():
    """Verify Cauchy-Schwarz Markov pruning equals brute-force argmax 100% and integrates with `JointServing`."""
    from safetensors.torch import save_file

    cfg = config_from_dict(_tiny_cfg_dict(n_layers=3))
    raw = _make_raw_hf_weights(cfg, seed=41, dtype=torch.bfloat16)
    loaded = N.host_loaded(cfg, raw)

    # Build a synthetic 2-layer DSpark checkpoint tapping target layers [0, 1] (outputs entering layers [1, 2])
    H, V, I = cfg.hidden_size, cfg.vocab_size, cfg.intermediate_size
    Hq, Hk, Dh = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    rank = 32
    tap_ids = [0, 1]
    d_raw_cfg = {
        "architectures": ["Qwen3DSparkModel"],
        "model_type": "qwen3",
        "hidden_size": H,
        "intermediate_size": I,
        "num_hidden_layers": 2,
        "num_attention_heads": Hq,
        "num_key_value_heads": Hk,
        "head_dim": Dh,
        "rms_norm_eps": 1e-6,
        "vocab_size": V,
        "block_size": 7,
        "mask_token_id": 5,
        "target_layer_ids": tap_ids,
        "rope_parameters": {"rope_theta": 5000000.0, "rope_type": "default"},
        "markov_rank": rank,
        "markov_head_type": "vanilla",
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
    }
    g = torch.Generator().manual_seed(99)
    r = lambda *s, sc=0.05: (torch.randn(s, generator=g, dtype=torch.float32) * sc).to(torch.bfloat16)
    dw = {
        "fc.weight": r(H, len(tap_ids) * H),
        "hidden_norm.weight": torch.ones(H, dtype=torch.bfloat16),
        "norm.weight": torch.ones(H, dtype=torch.bfloat16),
        "markov_head.markov_w1.weight": r(V, rank, sc=0.3),
        "markov_head.markov_w2.weight": r(V, rank, sc=0.3),
        "confidence_head.proj.weight": r(1, H + rank, sc=0.1),
        "confidence_head.proj.bias": torch.zeros(1, dtype=torch.bfloat16),
    }
    for i in range(2):
        p = f"layers.{i}."
        dw[p + "input_layernorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
        dw[p + "post_attention_layernorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
        dw[p + "self_attn.q_proj.weight"] = r(Hq * Dh, H)
        dw[p + "self_attn.k_proj.weight"] = r(Hk * Dh, H)
        dw[p + "self_attn.v_proj.weight"] = r(Hk * Dh, H)
        dw[p + "self_attn.o_proj.weight"] = r(H, Hq * Dh)
        dw[p + "self_attn.q_norm.weight"] = torch.ones(Dh, dtype=torch.bfloat16)
        dw[p + "self_attn.k_norm.weight"] = torch.ones(Dh, dtype=torch.bfloat16)
        dw[p + "mlp.gate_proj.weight"] = r(I, H)
        dw[p + "mlp.up_proj.weight"] = r(I, H)
        dw[p + "mlp.down_proj.weight"] = r(H, I)

    # 1) Exhaustive 50-trial exact parity of Cauchy-Schwarz top-1 vs brute-force argmax
    dmodel = MiniCPM5DSparkModel(
        MiniCPM5DSparkConfig(d_raw_cfg), dw, loaded.W["embed_tokens.weight"], loaded.W["lm_head.weight"],
        proj_mode="bf16", head_mode="bf16",
    )
    for trial in range(50):
        base = torch.randn(V, generator=g, dtype=torch.float32) * 2.0
        prev = int(trial % V)
        lat = dw["markov_head.markov_w1.weight"][prev]
        brute = int((base + F.linear(lat.float(), dw["markov_head.markov_w2.weight"].float())).argmax().item())
        cs_id, _ = dmodel._cs_top1_exact(base, lat, k_seed=16)
        assert cs_id == brute, f"CS top1 mismatch at trial {trial}: cs={cs_id} brute={brute}"

    # 2) Full Serving + TapSink + MiniCPM5DSparkHead integration
    with tempfile.TemporaryDirectory(prefix="minicpm5-dspark-") as ddir:
        with open(os.path.join(ddir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(d_raw_cfg, f)
        save_file(dw, os.path.join(ddir, "model.safetensors"))

        model = D.describe(cfg, loaded, device="cpu", max_len=64, dtype=torch.bfloat16, tap_layers=tuple(tap_ids))
        rt = Runtime(model, "cpu", 64)
        srv = JointServing(rt, 64, D.FAMILY, cfg)
        srv.loaded = loaded
        name, head = build_dspark_head(srv, cfg, loaded, ddir, log=None)
        assert name == "dspark" and head.depth == 7
        assert all(isinstance(v, tuple) and len(v) == 2 and v[1] == 1 for v in head.views())
        srv.heads[name] = head

        prompt = [2, 8, 14, 21, 33]
        lg = srv.forward(torch.tensor(prompt, dtype=torch.long), 0, last_only=True, prompt=True)
        anchor = int(lg[0, 0].argmax().item())
        head.launch(srv.last_streams(), [anchor])
        toks, probs = head.read()
        assert len(toks) == 7 and len(probs) == 7
        assert head.last_conf is not None and len(head.last_conf) == 7
        assert all(0.0 < c < 1.0 for c in head.last_conf)
        srv.reset()
        assert head.st.length == 0


def test_minicpm5_tokenizer_preserves_xml_tool_tags():
    """`MiniCPM5Tokenizer` must keep `<function`/`<param`/`</param>`/`</function>` under `skip_special_tokens=True`."""
    from engine.models.minicpm5_moe.tokenizer import MiniCPM5Tokenizer

    vocab = {
        0: "<s>", 1: "</s>", 18: "<function", 19: "</function>",
        20: "<param", 21: "</param>", 100: ' name="write_file">',
        101: ' name="path">/tmp/a.py', 130073: "<|im_end|>",
    }

    class _FakeTok:
        all_special_tokens = ["<s>", "</s>", "<function", "</function>", "<param", "</param>", "<|im_end|>"]
        all_special_ids = [0, 1, 18, 19, 20, 21, 130073]

        def decode(self, ids, skip_special_tokens=False, **kw):
            sids = set(self.all_special_ids) if skip_special_tokens else set()
            return "".join(vocab[i] for i in ids if i not in sids)

        def apply_chat_template(self, messages, *args, **kwargs):
            return messages

    wtok = MiniCPM5Tokenizer(_FakeTok())
    seq = [0, 18, 100, 20, 101, 21, 19, 130073]
    out = wtok.decode(seq, skip_special_tokens=True)
    assert out == '<function name="write_file"><param name="path">/tmp/a.py</param></function>'
    det = wtok.make_detokenizer(skip_special_tokens=True)
    streamed = "".join(det.push(seq[:i]) for i in range(1, len(seq) + 1)) + det.flush(seq)
    assert streamed == out

    # String JSON arguments in assistant tool_calls are normalized to dicts for chat_template.jinja
    norm = wtok.apply_chat_template([{
        "role": "assistant",
        "tool_calls": [{"function": {"name": "write_file", "arguments": '{"path": "/tmp/a.py"}'}}],
    }])
    assert norm[0]["tool_calls"][0]["function"]["arguments"] == {"path": "/tmp/a.py"}


def test_minicpm5_mtp_drafter_pipe_and_fast_commit():
    """Verify full `MTPTreeDrafter` + `QSE_RUNNER_PIPE` (`pre_commit_tree` + `fast_commit`) + `StairCut` prices."""
    from engine.methods import walk as walk_mod
    from engine.methods.mtp_drafter import MTPTreeDrafter
    from engine.methods.staircut import PriceModel, StairCut
    from engine.models.minicpm5_moe import dspark_head as DH

    cfg = config_from_dict(_tiny_cfg_dict(n_layers=3))
    raw = _make_raw_hf_weights(cfg, seed=53, dtype=torch.bfloat16)
    loaded = N.host_loaded(cfg, raw)
    model = D.describe(cfg, loaded, device="cpu", max_len=128, dtype=torch.bfloat16, tap_layers=(0, 1))
    rt = Runtime(model, "cpu", 128)
    rt._fast_commit_fn = D._minicpm5_fast_commit
    srv = JointServing(rt, 128, D.FAMILY, cfg)
    srv.loaded = loaded

    H, I, nh, nkv, Dd = cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    dcfg = DH.MiniCPM5DSparkConfig({
        "hidden_size": H, "intermediate_size": I, "num_hidden_layers": 2,
        "num_attention_heads": nh, "num_key_value_heads": nkv, "head_dim": Dd, "rms_norm_eps": 1e-6,
        "vocab_size": cfg.vocab_size, "block_size": 7, "mask_token_id": 5, "target_layer_ids": [0, 1],
        "markov_rank": 16, "enable_confidence_head": True, "confidence_head_with_markov": True,
    })
    g = torch.Generator().manual_seed(29)
    r = lambda *s: (torch.randn(s, generator=g) * 0.05).to(torch.bfloat16)
    dW = {
        "fc.weight": r(H, 2 * H), "hidden_norm.weight": torch.ones(H, dtype=torch.bfloat16),
        "norm.weight": torch.ones(H, dtype=torch.bfloat16),
        "markov_head.markov_w1.weight": r(cfg.vocab_size, 16),
        "markov_head.markov_w2.weight": r(cfg.vocab_size, 16),
        "confidence_head.proj.weight": r(1, H + 16), "confidence_head.proj.bias": torch.zeros(1, dtype=torch.bfloat16),
    }
    for i in range(2):
        p = f"layers.{i}."
        dW[p + "input_layernorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
        dW[p + "post_attention_layernorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
        dW[p + "self_attn.q_norm.weight"] = torch.ones(Dd, dtype=torch.bfloat16)
        dW[p + "self_attn.k_norm.weight"] = torch.ones(Dd, dtype=torch.bfloat16)
        dW[p + "self_attn.q_proj.weight"] = r(nh * Dd, H)
        dW[p + "self_attn.k_proj.weight"] = r(nkv * Dd, H)
        dW[p + "self_attn.v_proj.weight"] = r(nkv * Dd, H)
        dW[p + "self_attn.o_proj.weight"] = r(H, nh * Dd)
        dW[p + "mlp.gate_proj.weight"] = r(I, H)
        dW[p + "mlp.up_proj.weight"] = r(I, H)
        dW[p + "mlp.down_proj.weight"] = r(H, I)

    dmodel = DH.MiniCPM5DSparkModel(
        dcfg, dW, loaded.W["embed_tokens.weight"], loaded.W["lm_head.weight"], proj_mode="bf16", head_mode="bf16",
    )
    DH._attach_taps(srv, dcfg.target_layer_ids, H, torch.device("cpu"), torch.bfloat16)
    head = DH.MiniCPM5DSparkHead(srv, dmodel, dcfg.target_layer_ids, markov_mode="cs", use_conf=True)
    srv.heads["dspark"] = head
    assert not hasattr(head, "fixed_width")

    pm = PriceModel.load(os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "ops", "prices", "minicpm5-15b-a2.5b", "minicpm5-15b-a2.5b-nvfp4.dgx-spark.json",
    ))
    assert pm.prior(1, "spec", 4) is not None and pm.prior(1, "prime", 4) is not None
    drafter = MTPTreeDrafter(srv, head, StairCut(pm, siblings=False), None)
    drafter.wants_rows = True
    drafter.hidden_free = True

    prompt = [3, 9, 15, 22, 31, 40, 5, 11, 17, 25]
    srv.reset()
    drafter.reset()
    lg = srv.forward(prompt, 0, prompt=True)
    drafter.sync(prompt, srv.hidden_post_norm[0], 0)
    ctx = list(prompt) + [int(lg[0, -1].argmax())]
    pos = len(prompt)
    for _ in range(4):
        tree = drafter.propose_tree(ctx, 7)
        assert tree is not None and len(tree.tokens) >= 2
        vlg = srv.forward_tree(torch.tensor(tree.tokens), tree.parents, pos)
        path, new = walk_mod.accept_tree(tree, vlg.argmax(-1).tolist())
        drafter.sync([int(tree.tokens[i]) for i in path], srv.hidden_post_norm[0, :len(path)], pos, rows=path)
        srv.commit_tree(path)
        drafter.observe(new)
        pos += len(path)
        ctx.extend(new)
    assert srv.st.length == pos
    assert head.st.length == pos - len(path) + 1 or head._primed_to <= pos


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
