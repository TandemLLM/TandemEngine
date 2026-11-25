"""LingSante's tensors by upstream's names (exllamav3 bailing_hybrid.py v1.6.7), and its loader glue (ENG-597).

The glue is the shared pack loader (engine/methods/serving/loader.py) on LFM2.5's shared reader
(engine/models/lfm2_moe/pack.py: the header reader, the tensor record and the index whose `read`, `exl3` and
`check_mul1` the load uses) and its experts' holder (engine/models/lfm2_moe/load.py `ExpertsEXL3`: its `bank` is
the MoEBank Hy4's loader builds, over each expert's gate, up and down). Neither file is edited: what they do not
hold for this pack (an index open with this config, the audit against these names, the read as stored) is the
shared loader's.

A stored key is canonical without its `model.` prefix. The VL checkpoint's tower and projector (`model.visual.*`,
`linear_proj.*`) are outside the text model: the open counts and skips them. Our EXL3 pack stores, a layer:

  KDA    attention.qkv_proj (q | k | v, one EXL3 group), f_proj, g_proj, o_proj (EXL3); b_proj as released
         (exllamav3 builds it unquantised); conv1d (the q, k and v short convolutions, in that order, one tensor);
         A_log and dt_bias (fp32), o_norm
  MLA    q_proj, kv_a_proj_with_mqa, dense (EXL3; kv_a_proj_with_mqa is stored 640 wide, the converter pads its 576
         outputs to 128, cut back at load); kv_b_proj and g_proj (the head gate) as released; kv_a_layernorm
  MLP    the dense layers' gate_proj, up_proj, down_proj; a MoE layer's router gate.weight and gate.expert_bias,
         experts.E.{gate,up,down}_proj and shared_experts.{gate,up,down}_proj (EXL3)
  model  word_embeddings, each layer's input_layernorm and post_attention_layernorm, norm, lm_head (EXL3)

"As released" is as the pack stores it: the converter keeps an unquantised projection and the router in fp16.
The release (the BF16 VL checkpoint) stores KDA's q, k and v projections and its three convolutions apart:
`release(cfg)` lists its text tensors, each with the stored tensor that holds it and the rows it holds there.
"""

from __future__ import annotations

import os
import re

from engine.methods.serving import loader
from engine.models.lfm2_moe import pack as reader
from engine.models.lfm2_moe.load import ExpertsEXL3
from engine.models.lingsante.config import LingSanteConfig, config_from_dict

PREFIX = "model."
#: the VL checkpoint's vision tower and projector
SKIP_START = ("model.visual.", "linear_proj.")
EXPERT_RE = re.compile(r"^layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(\w+)$")
#: KDA's three streams, in the order the pack's fused tensors hold them
STREAMS = ("q", "k", "v")
MLP = ("gate_proj", "up_proj", "down_proj")


def canonical(key: str) -> str | None:
    if key.startswith(SKIP_START):
        return None
    return key[len(PREFIX):] if key.startswith(PREFIX) else key


def kind_of(name: str) -> str:
    if EXPERT_RE.match(name):
        return "expert"
    return "exl3" if name.rsplit(".", 1)[-1] in reader.EXL3_SUFFIX else "plain"


def _mlp(p: str, I: int, H: int) -> list[tuple[str, int, int]]:
    return [(p + "gate_proj", I, H), (p + "up_proj", I, H), (p + "down_proj", H, I)]


def projections(cfg: LingSanteConfig, experts: bool = True) -> list[tuple[str, int, int]]:
    """Every weight the model multiplies by, as (base name, N, Kin), its real sizes."""
    c, H = cfg, cfg.hidden_size
    D, heads = c.kda_dim, c.num_attention_heads
    out = [("lm_head", c.vocab_size, H)]
    for li in range(c.num_hidden_layers):
        a = f"layers.{li}.attention."
        if c.is_mla(li):
            out += [(a + "q_proj", heads * c.qk_head_dim, H), (a + "kv_a_proj_with_mqa", c.kv_a_dim, H),
                    (a + "kv_b_proj", heads * (c.qk_nope_head_dim + c.v_head_dim), c.kv_lora_rank),
                    (a + "dense", H, heads * c.v_head_dim), (a + "g_proj", heads, H)]
        else:
            out += [(a + "qkv_proj", 3 * D, H), (a + "f_proj", D, H), (a + "b_proj", heads, H), (a + "g_proj", D, H),
                    (a + "o_proj", H, D)]
        m = f"layers.{li}.mlp."
        if c.is_dense(li):
            out += _mlp(m, c.intermediate_size, H)
        else:
            out += _mlp(m + "shared_experts.", c.shared_intermediate_size, H)
            if experts:
                for e in range(c.num_experts):
                    out += _mlp(f"{m}experts.{e}.", c.moe_intermediate_size, H)
    return out


def plain_names(cfg: LingSanteConfig) -> list[tuple[str, tuple]]:
    """Every tensor read as stored that is not a projection, with its shape."""
    c, H = cfg, cfg.hidden_size
    out = [("word_embeddings.weight", (c.vocab_size, H)), ("norm.weight", (H,))]
    for li in range(c.num_hidden_layers):
        p = f"layers.{li}."
        a = p + "attention."
        out += [(p + "input_layernorm.weight", (H,)), (p + "post_attention_layernorm.weight", (H,))]
        if c.is_mla(li):
            out.append((a + "kv_a_layernorm.weight", (c.kv_lora_rank,)))
        else:
            out += [(a + "conv1d.weight", (3 * c.kda_dim, 1, c.conv_kernel)), (a + "A_log", (c.num_attention_heads,)),
                    (a + "dt_bias", (c.kda_dim,)), (a + "o_norm.weight", (c.head_dim,))]
        if not c.is_dense(li):
            out += [(p + "mlp.gate.weight", (c.num_experts, H)), (p + "mlp.gate.expert_bias", (c.num_experts,))]
    return out


def experts(cfg: LingSanteConfig) -> dict[int, list[tuple[str, str, str]]]:
    """A MoE layer's routed experts: (gate, up, down) bases, one an expert."""
    return {li: [tuple(f"layers.{li}.mlp.experts.{e}.{w}" for w in MLP) for e in range(cfg.num_experts)]
            for li in cfg.moe_layers}


def release(cfg: LingSanteConfig) -> list[tuple[str, str, tuple | None]]:
    """The release's text tensors: (stored key, holder, rows). The holder is a projection's base or a plain tensor's
    canonical name; rows (a, b) where a fused tensor holds it in its output rows a..b, else None."""
    c, D = cfg, cfg.kda_dim

    def own(p, names):
        return [(PREFIX + p + n, p + n, None) for n in names]

    def proj(p, names):
        return [(PREFIX + p + n + ".weight", p + n, None) for n in names]
    out = own("", ("word_embeddings.weight", "norm.weight")) + [("lm_head.weight", "lm_head", None)]
    for li in range(c.num_hidden_layers):
        p = f"layers.{li}."
        a, m = p + "attention.", p + "mlp."
        out += own(p, ("input_layernorm.weight", "post_attention_layernorm.weight"))
        if c.is_mla(li):
            out += proj(a, ("q_proj", "kv_a_proj_with_mqa", "kv_b_proj", "dense", "g_proj"))
            out += own(a, ("kv_a_layernorm.weight",))
        else:
            for i, s in enumerate(STREAMS):
                rows = (i * D, (i + 1) * D)
                out += [(PREFIX + a + f"{s}_proj.weight", a + "qkv_proj", rows),
                        (PREFIX + a + f"{s}_conv1d.weight", a + "conv1d.weight", rows)]
            out += proj(a, ("f_proj", "b_proj", "g_proj", "o_proj")) + own(a, ("A_log", "dt_bias", "o_norm.weight"))
        if c.is_dense(li):
            out += proj(m, MLP)
        else:
            out += own(m, ("gate.weight", "gate.expert_bias")) + proj(m + "shared_experts.", MLP)
            for e in range(c.num_experts):
                out += proj(f"{m}experts.{e}.", MLP)
    return out


class Fp32Out:
    """The projections whose EXL3 product is fp32 (`base in FP32_OUT`): the head's logits, and KDA's f gate rows,
    which the decay reads in fp32 (the description's `Linear(f32=True)` over f_proj | b_proj)."""

    def __contains__(self, base: str) -> bool:
        return base == "lm_head" or base.endswith(".attention.f_proj")

    def __repr__(self) -> str:
        return "lm_head, layers.*.attention.f_proj"


FP32_OUT = Fp32Out()

LAYOUT = loader.Layout(config=config_from_dict, canonical=canonical, kind_of=kind_of, projections=projections,
                       plain=plain_names, experts=experts, reader=reader, holder=ExpertsEXL3, fp32_out=FP32_OUT)


#: LingSante's own splits of tools/fn_kernels.dense for its EXL3 shapes (ENG-605 round 4 D2, B1 in window C: measured
#: on the 4.05 pack's decode token, a shape not in the file takes the kernel's rule): a split is a summation order, so
#: the file is in the fingerprint (describe.TABLES). A shape another family's table also names holds the same split
#: there (tests/test_lingsante_splits.py), so applying it moves no other family's bits.
DENSE_SPLITS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
                            "ops", "lingsante-dense-splits.json")


def apply_splits(path: str = DENSE_SPLITS) -> int:
    """The file's splits into tools/fn_kernels.DENSE_SPLIT (LFM2.5's `apply_splits`, as Flint's); the entries applied."""
    from engine.models.lfm2_moe.load import apply_splits as _apply
    return _apply(path)


def load(path: str, device="cuda", log=print):
    """(cfg, loaded, timing) of the pack at `path` (engine/methods/serving/loader.py `load`); on a CUDA device the
    family's dense splits first."""
    n = apply_splits() if str(device).startswith("cuda") else None
    cfg, loaded, timing = loader.load(path, LAYOUT, device=device, log=log)
    if n is not None:
        timing["dense_splits"] = n
    return cfg, loaded, timing
