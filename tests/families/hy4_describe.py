"""Hy4-flash as a description, on the CPU only and not served (ENG-508, R82; design D2, D7, D52): the proof that a
flat list of sites with the residual owning the seam fits a stream family. Its row pass as library ops; its kernels
handed in as groups (D52): engine/models/hy4_flash/kernels.py (`hc`, `inject`, `norm`, `rot`, `gemv`, `router`) and
the engine's own helpers (`lin1`, `lin_rows`, `head_rows`, `_gather`, `attend_r`, `group_keys_r`, `_select`,
`expert_pairs`, `engram_r`, `_engram_staged`), each looked up when called. Hy4's landing (wave D) makes a description
of this shape the served one.

    describe(eng) -> Model                    the engine's row pass as sites
    lane(eng, st, M, select, c, live) -> Part  a block's lane on the engine's own staging: its control values `c`
                                               (engine.py `run`), its state by the ops' names (`Named`)

The forward, as `_run_fused` runs it: the row's embedding as S streams; at each layer, where it reads a table
(Engram), the pending inject flushed and the table's rows added (a pre-site op); the attention site opened by its
hyper-connection (the pending inject first, then the mix and the norm) and closed with its output pending; the MLP
site the same way; after the last layer the head's hyper-connection, the head, the pick.
"""

from __future__ import annotations

import types

import torch

from engine.methods.formats.base import Format, Product
from engine.methods.ops.attn_mla import AttnMLA
from engine.methods.ops.base import Props
from engine.methods.ops.embed import Embed
from engine.methods.ops.head import Head
from engine.methods.ops.index_blocks import IndexBlocks
from engine.methods.ops.linear import Linear
from engine.methods.ops.lookup_rows import LookupRows
from engine.methods.ops.mlp_combine import Combine
from engine.methods.ops.mlp_dense import DenseMLP
from engine.methods.ops.mlp_moe import Experts, MoE
from engine.methods.ops.norm_rms import NormRMS
from engine.methods.ops.pick import Pick
from engine.methods.ops.residual_gated_hc import ResidualGatedHC
from engine.methods.ops.route_topk import RouteTopK
from engine.methods.passes.plan import Model, Site
from families.lanes import Named, Part


class EngineProduct(Format):
    """A projection on one of the engine's own products (`lin1`, `lin_rows`, `head_rows`), looked up when called."""
    name = "hy4"

    def __init__(self, eng, method: str):
        self.eng, self.method = eng, method

    def handles(self, w) -> bool:
        return True

    def bind(self, w, regime: str, device=None, rows: int | None = None) -> Product:
        eng, method = self.eng, self.method

        def run(x2, out=None, f32=False):
            y = getattr(eng, method)(x2, w) if method != "head_rows" else eng.head_rows(x2)
            if f32:
                y = y.float()
            return y if out is None else out.copy_(y)
        return Product(run, Props(True, "R", False), launches=(f"engine.{method}",), scalars={"method": method})


def _k():
    from engine.models.hy4_flash import kernels as K_
    return K_


def residual_group():
    """The seam's kernels: kernels.py's `hc` and `inject`, looked up when called."""
    return types.SimpleNamespace(hc=lambda *a, **k: _k().hc(*a, **k), inject=lambda *a, **k: _k().inject(*a, **k))


def attention_group(eng):
    return types.SimpleNamespace(
        norm=lambda *a, **k: _k().norm(*a, **k),
        rot=lambda *a, **k: _k().rot(*a, **k),
        gather=lambda *a: eng._gather(*a),
        attend=lambda *a: eng.attend_r(*a))


def index_group(eng):
    def picks(li, part, pq, valid):
        st = part.state.st
        if li in st.pick_layers:
            pi, rbm = st.pick_layers.index(li), st.rb[len(st.bparents)]
            rbm["pick_q"][pi, part.sl].copy_(pq)
            rbm["pick_ok"][pi, part.sl].copy_(valid)
    return types.SimpleNamespace(
        gemv=lambda *a, **k: _k().gemv(*a, **k),
        norm=lambda *a, **k: _k().norm(*a, **k),
        rot=lambda *a, **k: _k().rot(*a, **k),
        gather=lambda *a: eng._gather(*a),
        group_keys=lambda *a: eng.group_keys_r(*a),
        select=lambda li, st, iq, hw, cos, sin, c: eng._select(li, st.st, iq, hw, cos, sin, c),
        picks=picks,
        ar=lambda n: eng.ar(n))


def _norm(w, eps):
    return NormRMS(w, eps, kernel=lambda x, w_, e: _k().norm(x, w_, e))


def describe(eng) -> Model:
    from engine.models.hy4_flash import engine as E
    from engine.models.hy4_flash.config import SPARSE
    cfg, w = eng.cfg, eng.w
    eps = cfg.rms_norm_eps
    lin1 = [EngineProduct(eng, "lin1")]

    def lin(name):
        return Linear(w(name), lin1, label=name)

    def hcw(p):
        return (w(p + "hc_fn"), w(p + "hc_base"), w(p + "hc_scale"))
    res = ResidualGatedHC(residual_group(), eps, cfg.hc_eps, cfg.hc_magnitude, cfg.hc_mult)
    G_attn, G_index = attention_group(eng), index_group(eng)
    sites = []
    for li in range(cfg.num_hidden_layers):
        pre, a, kind = f"layers.{li}.", cfg.attn(li), cfg.layer_types[li]
        p_ = pre + "self_attn."
        index = None
        if kind == SPARSE:
            ip = p_ + "compressed_indexer."
            index = IndexBlocks(li, "groups", G_index, eps=eps, token_key=w(ip + "token_key_projection.weight"),
                                token_norm=w(ip + "token_key_norm.weight"),
                                head_weight=w(ip + "head_weight_projection.weight"),
                                query=Linear(w(ip + "query_projection.weight"), [EngineProduct(eng, "lin_rows")],
                                             label=ip + "query_projection.weight"),
                                key_dim=cfg.index_head_dim, rope=a.rope, topk=cfg.index_topk,
                                group_topk=cfg.group_topk, dtype=eng.dtype)
        attn = AttnMLA(li, "sparse" if kind == SPARSE else "window", lin(p_ + "linear_gate.weight"),
                       lin(p_ + "q_a_proj.weight"), w(p_ + "q_a_layernorm.weight"), lin(p_ + "q_b_proj.weight"),
                       lin(p_ + "kv_a_proj_with_mqa.weight"), w(p_ + "kv_a_layernorm.weight"), lin(p_ + "o_proj.weight"),
                       w(p_ + "post_proj_norm.weight"), a.heads, a.qk, a.nope, a.rope, a.v, cfg.kv_lora_rank, eps,
                       G_attn, index=index, window=cfg.sliding_window, rope_key=kind, dtype=eng.dtype)
        pres = ()
        if li in eng.hashes:
            k = eng._elayers.index(li)

            def read(ctx, p, k=k, li=li):
                return eng._engram_staged(p.state.st.rb[p.M], k, li, p.M)

            def apply(ctx, p, h, rows, li=li):
                return eng.engram_r(h, rows, li, p.d["live"])
            pres = (LookupRows(li, read, apply, contiguous=True, label=pre + "engram"),)
        sites.append(Site(attn, open={"weights": hcw(pre + "hc_attn_layer.hc_pre."), "norm": w(pre + "input_layernorm.weight")},
                          pre=pres))
        m = pre + "mlp."
        if cfg.is_dense_mlp(li):
            mlp = DenseMLP(lin(m + "down_proj.weight"), w(m + "gate_proj.weight").shape[0], gate=lin(m + "gate_proj.weight"),
                           up=lin(m + "up_proj.weight"), post=_norm(w(m + "post_fc2_norm.weight"), eps), label=m)
        else:
            gate, bias = w(m + "gate.weight"), w(m + "gate.e_score_correction_bias")
            k_, scale, renorm = cfg.num_experts_per_tok, cfg.routed_scaling_factor, cfg.norm_topk_prob

            def select(x, gate=gate, bias=bias, k_=k_, scale=scale, renorm=renorm):
                return _k().router(x, gate, bias, k_, scale, renorm)
            sp = m + "shared_experts."

            def pairs(z, ids, bank, li=li):
                return eng.expert_pairs(z, ids, li, grouped=eng.block_grouped)
            mlp = MoE(RouteTopK(select, k=k_, rule="sigmoid", bias=bias, renorm=renorm, scale=scale, label=m + "gate"),
                      Experts(None, rows=pairs), Combine(eng.dtype),
                      shared=DenseMLP(lin(sp + "down_proj.weight"), w(sp + "gate_proj.weight").shape[0],
                                      gate=lin(sp + "gate_proj.weight"), up=lin(sp + "up_proj.weight"), label=sp),
                      latent=(lin(m + "routed_expert_down_proj.weight"), lin(m + "routed_expert_up_proj.weight")),
                      post=_norm(w(m + "combine_output_norm.weight"), eps), label=m)
        sites.append(Site(mlp, open={"weights": hcw(pre + "hc_mlp_layer.hc_pre."),
                                     "norm": w(pre + "post_attention_layernorm.weight")}))
    head_w = (w("hc_head.hc_head_fn"), w("hc_head.hc_head_base"), w("hc_head.hc_head_scale"))
    return Model(embed=Embed(w("embed_tokens.weight").to(eng.device, eng.dtype)), residual=res, sites=sites,
                 head=Head(w("lm_head.weight"), [EngineProduct(eng, "head_rows")]), pick=Pick(),
                 vocab=cfg.vocab_size, hidden=cfg.hidden_size, dtype=eng.dtype,
                 end={"weights": head_w, "norm": w("norm.weight")}, block_rows=E.BLOCK)


def lane(eng, st, M: int, select: bool, c: dict, live) -> Part:
    """A block's lane on the engine's own staging (`run`'s control values), its state by the ops' names."""
    d = dict(c, tok=st.rb[M]["ctl"][:, 0], live=live, select=bool(select))
    rb = {"hidden": torch.zeros(M, eng.cfg.hidden_size, dtype=eng.dtype),
          "logits": torch.zeros(M, eng.cfg.vocab_size, dtype=torch.float32),
          "next": torch.zeros(M, dtype=torch.long), "next_h": torch.zeros(M, dtype=torch.long),
          "scratch": {}, "attn": {}}
    return Part(Named(st), d, rb, M, slice(0, M))
