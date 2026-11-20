"""LFM2.5 as a description (design D2, 3.4): its parts as library ops over the kernels it runs today (ENG-498) and
the whole forward as sites (ENG-504, R28c: `describe`). Not served: the engine (engine.py) serves LFM2.5 until its
landing (R31a), and no manifest reaches this file.

The forward, as engine.py's `_rows` runs it: the embedding, the first layer's operator norm (the residual's begin),
then two sites a layer, its mixer (a short conv or attention) closed with the layer's ffn norm and its MLP (dense or
MoE) closed with the next layer's operator norm (after the last layer the embedding norm), the head, the pick.

Every kernel is the one engine.py launches, handed to the ops as this family's group (D52): the projections on
tools/fn_kernels.dense to 32 rows (the rates it decodes) and the library EXL3 GEMM past them, or kernels.linear_rows
to 32 rows and the library GEMM past them; the router's scores on an fp16 copy through fn_kernels.gemv where fp16
holds the weight and the device builds fn_kernels, else kernels.linear_rows at any row count, and a prompt chunk's
on the library GEMM; kernels.router; the experts on the EXL3 bank's kernels, or kernels.moe_bf16 for rows and each
expert once over its rows for a chunk; the norms and the residual seam on kernels.add_rms; attention on
kernels.qk_prep and kernels.attn_rows, a chunk on engine.chunk_attention or SDPA; the short conv on kernels.conv_rows.
"""

from __future__ import annotations

import types

import torch

from engine.methods.formats.bf16 import Plain
from engine.methods.formats.exl3 import Exl3
from engine.methods.formats.int8_rows import Int8Rows
from engine.methods.ops.attn_gqa import AttnGQA
from engine.methods.ops.embed import Embed
from engine.methods.ops.head import Head
from engine.methods.ops.linear import Linear
from engine.methods.ops.mix_conv import MixConv
from engine.methods.ops.mlp_combine import Combine
from engine.methods.ops.mlp_dense import DenseMLP
from engine.methods.ops.mlp_moe import Experts, MoE
from engine.methods.ops.pick import Pick
from engine.methods.ops.residual_add import ResidualAdd
from engine.methods.ops.route_topk import RouteTopK
from engine.methods.passes.plan import Model, Site
from engine.models.lfm2_moe import engine as E
from engine.models.lfm2_moe import kernels as K

#: the router's row kernel takes any row count (engine.py `moe_rows` has no limit for it)
ANY_ROWS = 1 << 30


def formats() -> list:
    """The projections' rule (engine.py `lin`, `head`)."""
    return [Exl3(rows_max=E.ROWS_MAX, kernel="dense", rates=E.DENSE_K), Plain(rows=K.linear_rows, rows_max=E.ROWS_MAX)]


def attn_group():
    from tools import kv_fp8
    return types.SimpleNamespace(prep=K.qk_prep, rows=K.attn_rows, class_of=K.class_of, chunk=E.chunk_attention,
                                 quant=kv_fp8.kv_quant2, dequant_cat=kv_fp8.kv_dequant_cat, anc=K.ANC)


def conv_group():
    return types.SimpleNamespace(conv_rows=K.conv_rows, window_src=K.window_src)


class Parts:
    """The ops of one loaded model: `cfg`, `W` (canonical names, the loader's fused `qkv`, `w13`), `experts` (layer ->
    its experts as loaded), on `device`, for sequences of up to `max_len` rows."""

    def __init__(self, cfg, W: dict, experts: dict, device="cuda", max_len: int = 32768, kv_fp8: bool = False):
        from engine.models.lfm2_moe.ref import Lfm2MoeRef
        self.cfg, self.W, self.experts, self.device = cfg, W, experts, torch.device(device)
        self.fmts = formats()
        ref = Lfm2MoeRef(cfg, W, dtype=torch.bfloat16, device=device, experts=experts)
        cos, sin = ref.rope(torch.arange(max_len, device=self.device))
        self.cos, self.sin = cos.contiguous(), sin.contiguous()
        self.kv_fp8 = bool(kv_fp8)
        self.staging = None
        if self.kv_fp8:
            kst = torch.zeros(cfg.num_key_value_heads, E.ROWS_MAX + 1, cfg.head_dim, dtype=torch.bfloat16,
                              device=self.device)
            self.staging = types.SimpleNamespace(kst=kst, vst=torch.zeros_like(kst),
                                                 kix=torch.arange(E.ROWS_MAX + 1, device=self.device))
        self.attn_g, self.conv_g = attn_group(), conv_group()
        self.cuda = self.device.type == "cuda"

    @staticmethod
    def pre(li: int) -> str:
        return f"layers.{li}."

    def linear(self, p: str, name: str, parts: tuple = ()) -> Linear:
        """`p + name`, or its parts launched one after the other where the loader could not fuse them."""
        w = self.W.get(p + name)
        if w is not None or not parts:
            return Linear(self.W[p + name] if w is None else w, self.fmts, label=p + name)
        return Linear(None, self.fmts, parts=[self.W[p + q + ".weight"] for q in parts], label=p + name)

    def embed(self) -> Embed:
        return Embed(self.W["embed_tokens.weight"])

    def head(self) -> Head:
        return Head(self.W.get("lm_head.weight", self.W["embed_tokens.weight"]), self.fmts)

    def residual(self) -> ResidualAdd:
        return ResidualAdd(K.add_rms, self.cfg.rms_norm_eps)

    def attention(self, li: int) -> AttnGQA:
        c, a = self.cfg, self.pre(li) + "self_attn."
        return AttnGQA(li, self.linear(a, "qkv", ("q_proj", "k_proj", "v_proj")),
                       Linear(self.W[a + "out_proj.weight"], self.fmts, label=a + "out_proj"),
                       c.num_attention_heads, c.num_key_value_heads, c.head_dim, self.W[a + "q_layernorm.weight"],
                       self.W[a + "k_layernorm.weight"], self.cos, self.sin, c.rms_norm_eps, self.attn_g,
                       kv_fp8=self.kv_fp8, staging=self.staging)

    def conv(self, li: int) -> MixConv:
        c, p = self.cfg, self.pre(li) + "conv."
        return MixConv(li, Linear(self.W[p + "in_proj.weight"], self.fmts, label=p + "in_proj"),
                       Linear(self.W[p + "out_proj.weight"], self.fmts, label=p + "out_proj"),
                       self.W[p + "conv.weight"], c.hidden_size, c.conv_L_cache, self.conv_g)

    def router(self, li: int) -> RouteTopK:
        c, f = self.cfg, self.pre(li) + "feed_forward."
        gate = self.W[f + "gate.weight"].to(torch.bfloat16).contiguous()
        bias = self.W[f + "expert_bias"].float().contiguous() if c.use_expert_bias else None
        rows = Linear(gate, [Plain(rows=K.linear_rows, rows_max=ANY_ROWS)], label=f + "gate", f32=True)
        if self.cuda:
            from tools import gpu as _gpu
            g16 = gate.to(torch.float16)
            if torch.equal(g16.to(torch.bfloat16), gate) and _gpu.profile(self.device).inline("fn_kernels"):
                rows = Linear(g16.contiguous(), [Int8Rows()], label=f + "gate16", f32=True)
        chunk = Linear(gate, [Plain(chunk="linear")], label=f + "gate", f32=True)
        k, scale = c.num_experts_per_tok, c.routed_scaling_factor
        return RouteTopK(lambda logits: K.router(logits, bias, k, scale), logits=rows, chunk_logits=chunk, k=k,
                         rule="sigmoid", bias=bias, renorm=True, scale=scale, eps=1e-6, score_dtype=torch.bfloat16,
                         label=f + "router")

    def moe(self, li: int) -> MoE:
        e = self.experts[li]
        bank = e.bank(self.device) if self.cuda and hasattr(e, "bank") else e
        from tools import fn_kernels as FK
        rows = None if isinstance(bank, FK.MoEBank) else (lambda n, ids, b: K.moe_bf16(n, ids, b.w13, b.w2))
        return MoE(self.router(li), Experts(bank, rows=rows, group_rows=32), Combine(),
                   label=self.pre(li) + "feed_forward")

    def dense(self, li: int) -> DenseMLP:
        c, f = self.cfg, self.pre(li) + "feed_forward."
        return DenseMLP(Linear(self.W[f + "w2.weight"], self.fmts, label=f + "w2"), c.intermediate_size,
                        gate_up=self.linear(f, "w13", ("w1", "w3")), silu_down=True, label=f + "mlp")

    def mlp(self, li: int):
        return self.moe(li) if self.cfg.is_moe(li) else self.dense(li)

    def mixer(self, li: int):
        return self.attention(li) if self.cfg.is_attention(li) else self.conv(li)

    def norm(self, li: int):
        """The norm that opens layer li's mixer (`operator_norm`; past the last layer `embedding_norm`)."""
        if li < self.cfg.num_hidden_layers:
            return self.W[self.pre(li) + "operator_norm.weight"]
        return self.W["embedding_norm.weight"]


def describe(cfg, W: dict, experts: dict, device="cuda", max_len: int = 32768, kv_fp8: bool = False) -> Model:
    """The whole forward of a loaded model as sites (engine.py `_rows`)."""
    P = Parts(cfg, W, experts, device=device, max_len=max_len, kv_fp8=kv_fp8)
    sites = []
    for li in range(cfg.num_hidden_layers):
        sites.append(Site(P.mixer(li), close={"next_norm": W[P.pre(li) + "ffn_norm.weight"]}))
        sites.append(Site(P.mlp(li), close={"next_norm": P.norm(li + 1)}))
    return Model(embed=P.embed(), residual=P.residual(), sites=sites, head=P.head(), pick=Pick(),
                 vocab=cfg.vocab_size, hidden=cfg.hidden_size, dtype=torch.bfloat16, begin={"norm": P.norm(0)},
                 block_rows=E.ROWS_MAX, chunk_rows=E.PREFILL_CHUNK)
