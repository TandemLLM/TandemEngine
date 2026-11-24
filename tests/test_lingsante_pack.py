"""ENG-597: LingSante's config reader and names, and the shared pack loader (engine/methods/serving/loader.py), on a
CPU: the real model's config (tests/data, the release's public config.json) and synthetic tiny packs with our EXL3
pack's layout (random trellises of tools/exl3_linear.random_block, the mul1 codebook).

  1  both architectures select the reader, and the VL wrapper's text config reads as the pack's
                                                                     test_both_architectures_read_one_text_config
  2  a field the reader does not know, or a fixed one at another value, stops the load with its name
                                                                     test_unknown_and_fixed_fields_stop_the_load
  3  the real config's names: the release's 62,230 text tensors, each with one holder; the pack's 247,274
     tensors; 40 banks of 512 experts                                test_the_real_configs_names
  4  a tiny pack maps every tensor and loads as stored: b_proj, kv_b_proj, the MLA head gate and the router stay
     fp16 to the bit, every plain tensor in its stored dtype; packed projections are EXL3Blocks (the Exl3 format
     binds them, Plain the stored ones); the padded kv_a_proj_with_mqa is cut back; each bank holds an expert's
     gate, up and down in that order                                 test_a_tiny_pack_loads_as_stored
  5  the VL checkpoint's tower and projector are counted and skipped test_the_vision_tensors_are_skipped
  6  a truncated or missing shard, a tensor the index misplaces, a missing, misshapen or extra tensor and an
     expert short stop with the name                                 test_what_stops_the_open_and_the_audit
  7  the loader imports no family; LFM2.5's reader is handed in      test_the_loader_imports_no_family

CPU, no Triton. Run: python tests/test_lingsante_pack.py
"""

from __future__ import annotations

import ast
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.methods.formats.base import pick  # noqa: E402
from engine.methods.formats.bf16 import Plain  # noqa: E402
from engine.methods.formats.exl3 import Exl3  # noqa: E402
from engine.methods.serving import loader  # noqa: E402
from engine.models.lfm2_moe.config import is_lfm2_moe  # noqa: E402
from engine.models.lfm2_moe.load import ExpertsEXL3  # noqa: E402
from engine.models.lfm2_moe.pack import MUL1  # noqa: E402
from engine.models.lingsante import names as N  # noqa: E402
from engine.models.lingsante.config import config_from_dict, is_lingsante  # noqa: E402
from tests.test_lfm2_moe_pack import _write  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL = os.path.join(ROOT, "tests", "data", "lingsante-3.1-air-vl.config.json")
#: what our pack's config adds when it lifts the VL wrapper's text config to the top (the converter's view)
VIEW = {"architectures": ["BailingMoeV3ForCausalLM"], "model_type": "bailing_hybrid", "num_shared_experts": 1,
        "hidden_act": "silu", "tie_word_embeddings": False, "torch_dtype": "bfloat16"}
#: the projections exllamav3 keeps unquantised (qmap None, or an fp16 Linear): stored as released
STORED = ("attention.b_proj", "attention.kv_b_proj")

# EXL3 needs 128-wide in and out features; 6 layers, MLA on 2 and 5, layer 0 dense
TINY = {
    "num_hidden_layers": 6, "layer_group_size": 3, "first_k_dense_replace": 1, "hidden_size": 128,
    "intermediate_size": 256, "moe_intermediate_size": 128, "moe_shared_expert_intermediate_size": 128,
    "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 64, "kv_lora_rank": 64, "qk_nope_head_dim": 48,
    "qk_rope_head_dim": 16, "v_head_dim": 64, "rotary_dim": 16, "partial_rotary_factor": 0.25, "num_experts": 4,
    "num_experts_per_tok": 2, "n_group": 2, "topk_group": 1, "routed_scaling_factor": 2.5,
    "short_conv_kernel_size": 4, "kda_lower_bound": -5.0, "kda_safe_gate": True, "no_kda_lora": True,
    "expert_swiglu_limit_list": [0, 0, 0, 0, 0, 4], "share_expert_swiglu_limit_list": [0, 0, 0, 0, 5, 7],
    "vocab_size": 256, "rms_norm_eps": 1e-6, "rope_theta": 6e6, "max_position_embeddings": 4096,
    "eos_token_id": 255, "pad_token_id": 254, "score_function": "sigmoid", "router_dtype": "fp32",
    "moe_router_enable_expert_bias": True, "norm_topk_prob": True, "q_lora_rank": None,
    "gated_attention_proj_granularity_type": "head_wise", **VIEW,
}
GEN = {"bos_token_id": 253, "eos_token_id": [254, 255]}


def _stops(fn, *needles):
    try:
        fn()
    except (ValueError, FileNotFoundError) as e:
        for n in needles:
            assert n in str(e), (n, str(e))
        return str(e)
    raise AssertionError(f"nothing stopped (wanted {needles})")


def _stored(cfg, base: str) -> bool:
    return base.endswith(STORED) or (base.endswith("attention.g_proj") and cfg.is_mla(int(base.split(".")[1])))


def _key(name: str) -> str:
    return name if name.startswith("lm_head") else "model." + name


def _tensors(raw: dict = TINY) -> tuple:
    """The stored tensors of a tiny pack (stored keys) and the EXL3Blocks they were written from (by base)."""
    from tools.exl3_linear import random_block
    cfg = config_from_dict(raw)
    g = torch.Generator().manual_seed(0)
    out, blocks = {}, {}
    for i, (base, n, k) in enumerate(N.projections(cfg)):
        if _stored(cfg, base):
            out[_key(base + ".weight")] = torch.randn(n, k, generator=g).to(torch.float16)
            continue
        kb = 4 if ".experts." in base else (5 if base.startswith("layers.0.mlp.") else 6)
        b = random_block(loader.pad128(n), k, kb, device="cpu", seed=i)
        blocks[base] = b
        out[_key(base + ".trellis")] = b.t
        out[_key(base + ".suh")] = b.suh.view(-1)
        out[_key(base + ".svh")] = b.svh
        out[_key(base + ".mul1")] = torch.tensor([MUL1 - (1 << 32)], dtype=torch.int32)
    for name, shape in N.plain_names(cfg):
        dt = (torch.float32 if name.endswith(("A_log", "dt_bias", "expert_bias")) else
              torch.float16 if name.endswith("mlp.gate.weight") else torch.bfloat16)
        out[_key(name)] = torch.randn(*shape, generator=g).to(dt)
    return cfg, out, blocks


def _pack(d, tensors: dict, raw: dict = TINY) -> str:
    _write(d, tensors, raw, quant={"quant_method": "exl3", "bits": 4.0, "codebook": "mul1"})
    json.dump(GEN, open(os.path.join(d, "generation_config.json"), "w"))
    return d


def test_both_architectures_read_one_text_config():
    vl = json.load(open(REAL))
    pack = {**vl["text_config"], **VIEW}
    assert is_lingsante(vl) and is_lingsante(pack) and not is_lfm2_moe(vl) and not is_lfm2_moe(pack)
    lfm = json.load(open(os.path.join(ROOT, "tests", "data", "lfm2.5-24b-a2b.config.json")))
    assert not is_lingsante(lfm)
    a, b = config_from_dict(vl, "x"), config_from_dict(pack, "x", {"eos_token_id": [156892, 156895]})
    assert {**vars(a), "eos_token_ids": None, "mrope_section": None} == {**vars(b), "eos_token_ids": None,
                                                                         "mrope_section": None}
    assert a.eos_token_ids == [156895] and b.eos_token_ids == [156892, 156895] and a.mrope_section == [8, 12, 12]
    assert a.shared_intermediate_size == 768 and a.kda_lower_bound == -5.0 and a.max_position_embeddings == 131072
    return "BailingMoeV3ForCausalLM and BailingMoeV3VLForConditionalGeneration: one text config"


def test_unknown_and_fixed_fields_stop_the_load():
    t = dict(TINY)
    config_from_dict(t)
    _stops(lambda: config_from_dict({**t, "use_mtp_heads": 1}), "does not know: use_mtp_heads")
    for k, v in (("kda_safe_gate", False), ("num_shared_experts", 2), ("q_lora_rank", 768),
                 ("score_function", "softmax"), ("num_nextn_predict_layers", 1)):
        _stops(lambda: config_from_dict({**t, k: v}), f"{k}={v!r}")
    _stops(lambda: config_from_dict({**t, "rotary_dim": 32}), "the rotary covers qk_rope_head_dim 16")
    _stops(lambda: config_from_dict({**t, "num_key_value_heads": 1}), "num_key_value_heads")
    _stops(lambda: config_from_dict({**t, "expert_swiglu_limit_list": [0] * 5}), "one entry for each of 6 layers")
    _stops(lambda: config_from_dict({**t, "topk_group": 3}), "routing out of range")


def test_the_real_configs_names():
    c = config_from_dict(json.load(open(REAL)), "x")
    assert c.mla_layers == [5, 11, 17, 23, 29, 35, 41] and len(c.kda_layers) == 35 and c.moe_layers == list(range(2, 42))
    assert c.expert_limits == [0.0] * 35 + [4.0] * 7 and c.shared_limits == [0.0] * 34 + [5.0] * 6 + [7.0] * 2
    assert c.kv_bytes_per_token() == 8_064 and c.softmax_scale == 192 ** -0.5 and c.kda_dim == 4096
    rel = N.release(c)
    keys = [k for k, _, _ in rel]
    assert len(keys) == len(set(keys)) == 62_230, len(keys)
    bases = {b: n for b, n, _ in N.projections(c)}
    plain = dict(N.plain_names(c))
    for k, h, rows in rel:
        assert h in bases or h in plain, (k, h)
        if rows is not None:
            assert rows[1] <= (bases[h] if h in bases else plain[h][0]), (k, h, rows)
    assert {h for _, h, _ in rel} == set(bases) | set(plain)
    fused = {k.rsplit(".", 2)[1]: (h.rsplit(".", 1)[-1] if h.endswith("qkv_proj") else "conv1d", rows)
             for k, h, rows in rel if k.startswith("model.layers.0.attention.") and rows is not None}
    D = c.kda_dim                                            # exllamav3's key_qkv_alt order; gate 0: q, k, v convs
    assert fused == {"q_proj": ("qkv_proj", (0, D)), "k_proj": ("qkv_proj", (D, 2 * D)), "v_proj": ("qkv_proj", (2 * D, 3 * D)),
                     "q_conv1d": ("conv1d", (0, D)), "k_conv1d": ("conv1d", (D, 2 * D)), "v_conv1d": ("conv1d", (2 * D, 3 * D))}, fused
    groups = sum(1 for b in bases if not _stored(c, b))
    assert 4 * groups + (len(bases) - groups) + len(plain) == 247_274, (groups, len(bases), len(plain))
    ex = N.experts(c)
    assert len(ex) == 40 and {len(v) for v in ex.values()} == {512} and sum(3 * len(v) for v in ex.values()) == 61_440
    return f"62,230 release tensors in {len(bases) + len(plain)} holders; 247,274 pack tensors; 40 banks of 512"


def test_a_tiny_pack_loads_as_stored(tmp_path):
    cfg, T, blocks = _tensors()
    d = _pack(str(tmp_path / "pack"), T)
    idx, skipped = loader.open_index(d, N.LAYOUT)
    assert not skipped and len(idx.tensors) == len(T)
    loader.audit(idx, N.LAYOUT)
    stored = {b for b, f in idx.formats.items() if f != "exl3"}
    assert stored == {b for b, _, _ in N.projections(cfg) if _stored(cfg, b)} and set(idx.formats.values()) == {"exl3", "f16"}
    cfg2, L, timing = N.load(d, device="cpu", log=None)
    assert (cfg2.path, cfg2.eos_token_ids, cfg2.bos_token_id) == (d, [254, 255], 253)   # generation_config.json
    assert cfg2.num_hidden_layers == cfg.num_hidden_layers and timing["dense_splits"] == "kernel default"
    fmts = [Exl3(), Plain()]
    for base, n, _ in N.projections(cfg, experts=False):
        w = L.W[base + ".weight"]
        if base in stored:
            want = T[_key(base + ".weight")]
            assert w.dtype == torch.float16 and torch.equal(w, want), base
            assert isinstance(pick(fmts, w), Plain), base
        else:
            assert isinstance(pick(fmts, w), Exl3) and torch.equal(w.t, blocks[base].t), base
            assert torch.equal(w.svh, blocks[base].svh) and w.out_fp32 == (base in N.FP32_OUT), base
            assert L.cuts.get(id(w)) == (n if w.N != n else None), base
    for name, _ in N.plain_names(cfg):
        want = T[_key(name)]
        assert L.W[name].dtype == want.dtype and torch.equal(L.W[name], want), name
        assert isinstance(pick(fmts, L.W[name]), Plain), name
    kv = [L.W[f"layers.{li}.attention.kv_a_proj_with_mqa.weight"] for li in cfg.mla_layers]
    assert [(w.N, L.cuts[id(w)]) for w in kv] == [(128, 80)] * 2 and len(L.cuts) == 2
    assert sorted(L.experts) == cfg.moe_layers
    for li, e in L.experts.items():
        assert isinstance(e, ExpertsEXL3) and e.E == cfg.num_experts
        bases = N.experts(cfg)[li]
        assert bases == [tuple(f"layers.{li}.mlp.experts.{x}.{w}" for w in ("gate_proj", "up_proj", "down_proj"))
                         for x in range(cfg.num_experts)], "the bank kernels read gate, up, down"
        for x in range(e.E):
            assert all(torch.equal(e.blocks[x][j].t, blocks[bases[x][j]].t) for j in range(3)), (li, x)
        bank = e.bank("cpu")
        assert bank.n == cfg.num_experts and bank.tr.tolist() == [b.t.data_ptr() for x in e.blocks for b in x]
    dt = {str(t.dtype) for n, _ in N.plain_names(cfg) for t in [L.W[n]]}
    return f"{len(T)} tensors; stored projections f16 to the bit, plain {sorted(dt)}; kv_a cut 128 -> 80"


def test_the_vision_tensors_are_skipped(tmp_path):
    cfg, T, _ = _tensors()
    tower = {"model.visual.blocks.0.attn.qkv.weight": torch.zeros(48, 16, dtype=torch.bfloat16),
             "model.visual.merger.mlp.0.weight": torch.zeros(16, 16, dtype=torch.bfloat16),
             "linear_proj.0.weight": torch.zeros(128, 16, dtype=torch.bfloat16)}
    d = _pack(str(tmp_path / "vl"), {**T, **tower})
    idx, skipped = loader.open_index(d, N.LAYOUT)
    assert skipped == sorted(tower) and not any(n.startswith(("visual.", "linear_proj.")) for n in idx.tensors)
    _, L, timing = N.load(d, device="cpu", log=None)
    assert any(t.startswith("3 tensors outside the text model skipped") for t in timing["notes"]), timing["notes"]
    return f"{len(skipped)} tower tensors counted and skipped"


def test_what_stops_the_open_and_the_audit(tmp_path):
    cfg, T, _ = _tensors()
    d = _pack(str(tmp_path / "cut"), T)
    fn = os.path.join(d, "model-00001-of-00002.safetensors")
    with open(fn, "r+b") as f:
        f.truncate(os.path.getsize(fn) - 10)
    _stops(lambda: loader.open_index(d, N.LAYOUT), "model-00001-of-00002.safetensors", "truncated")
    os.remove(fn)
    _stops(lambda: loader.open_index(d, N.LAYOUT), "model-00001-of-00002.safetensors", "the pack does not have it")
    d = _pack(str(tmp_path / "moved"), T)
    ip = os.path.join(d, "model.safetensors.index.json")
    wm = json.load(open(ip))
    k = "model.layers.0.attention.b_proj.weight"
    wm["weight_map"][k] = "model-00002-of-00002.safetensors" if wm["weight_map"][k].startswith("model-00001") \
        else "model-00001-of-00002.safetensors"
    json.dump(wm, open(ip, "w"))
    _stops(lambda: loader.open_index(d, N.LAYOUT), f"the index puts {k} here")

    def audit_of(name, tensors):
        idx, _ = loader.open_index(_pack(str(tmp_path / name), tensors), N.LAYOUT)
        return lambda: loader.audit(idx, N.LAYOUT)
    _stops(audit_of("no_b", {k: v for k, v in T.items() if k != "model.layers.0.attention.b_proj.weight"}),
           "layers.0.attention.b_proj is missing")
    _stops(audit_of("no_norm", {k: v for k, v in T.items() if k != "model.layers.3.attention.o_norm.weight"}),
           "layers.3.attention.o_norm.weight is missing")
    _stops(audit_of("b_shape", {**T, "model.layers.0.attention.b_proj.weight": torch.zeros(3, 128, dtype=torch.float16)}),
           "layers.0.attention.b_proj.weight (3, 128): the config wants (2, 128)")
    _stops(audit_of("extra", {**T, "model.layers.0.attention.q_norm.weight": torch.zeros(64, dtype=torch.bfloat16)}),
           "1 tensor(s) the names do not read, first layers.0.attention.q_norm.weight")
    short = {k: v for k, v in T.items() if ".layers.1.mlp.experts.3." not in k}
    _stops(audit_of("short", short), "layers.1.mlp.experts.3.gate_proj is missing")
    more = {**T, **{k.replace(".experts.0.", ".experts.4."): v.clone() for k, v in T.items() if ".layers.1.mlp.experts.0." in k}}
    _stops(audit_of("more", more), "12 tensor(s) the names do not read, first layers.1.mlp.experts.4.")


def test_the_loader_imports_no_family():
    """The loader names no family (tests/test_hy4_describe.py reads its code); LFM2.5's reader is handed in."""
    tree = ast.parse(open(os.path.join(ROOT, "engine", "methods", "serving", "loader.py")).read())
    imports = {a.name if isinstance(n, ast.Import) else n.module for n in ast.walk(tree)
               if isinstance(n, (ast.Import, ast.ImportFrom)) for a in (n.names if isinstance(n, ast.Import) else [n])}
    assert not any(str(m).startswith("engine.models") for m in imports), imports
    assert N.LAYOUT.reader.__name__ == "engine.models.lfm2_moe.pack" and N.LAYOUT.holder is ExpertsEXL3


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from scriptmode import run
    run(globals())
