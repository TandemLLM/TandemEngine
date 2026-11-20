"""A small model made of library ops on plain torch, for the passes' tests that need no family kernel (ENG-504):
the embedding, a plain residual whose add and norm take a row at a time, two layers of the gated delta-rule mixer
(Flash-Next's tiny GDN weights, tests/fn_tiny.py) each with a dense MLP, the head, the pick. Every product is a row at
a time (a CPU's library product may change a row's bits with the call's rows), so a row's bits are its own call's.

    model(layers=2, vocab=64, seed=0) -> engine.methods.passes.plan.Model
    rowwise(x, w, out=None, f32=False)    the product a row at a time
    add_rms(h, d, w, eps)                  (h + d, its norm times w), a row at a time
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from engine.methods.formats.bf16 import Plain
from engine.methods.formats.int8_rows import Int8Rows
from engine.methods.ops.embed import Embed
from engine.methods.ops.head import Head
from engine.methods.ops.linear import Linear
from engine.methods.ops.mix_gdn import MixGDN
from engine.methods.ops.mlp_dense import DenseMLP
from engine.methods.ops.pick import Pick
from engine.methods.ops.residual_add import ResidualAdd
from engine.methods.passes.plan import Model, Site


def rowwise(x, w, out=None, f32=False):
    y = torch.cat([F.linear(x[i:i + 1], w) for i in range(x.shape[0])])
    y = y.float() if f32 else y
    return y if out is None else out.copy_(y)


def _norm_row(h, w, eps):
    hf = h.float()
    return ((hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + eps)).to(h.dtype).float() * w.float()).to(h.dtype)


def add_rms(h, d, w, eps, **kw):
    if d is not None:
        h = (h.float() + d.float()).to(torch.bfloat16)
    n = torch.cat([_norm_row(h[i:i + 1], w, eps) for i in range(h.shape[0])])
    return h, n


FMT = [Plain(rows=rowwise, rows_max=1 << 30)]


def model(layers: int = 2, vocab: int = 64, seed: int = 0, block_rows: int = 32) -> Model:
    from fn_tiny import tiny
    cfg, W, _ = tiny(seed=seed)
    H, eps = cfg.hidden_size, cfg.rms_norm_eps
    g = torch.Generator().manual_seed(100 + seed)

    def r(*shape, scale=0.2):
        return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16)
    sites = []
    li_gdn = [li for li in range(cfg.num_hidden_layers) if cfg.is_linear(li)]
    for k in range(layers):
        li = li_gdn[k % len(li_gdn)]
        p = f"layers.{li}.linear_attn."
        qkvz = torch.cat([W[p + "in_proj_qkv.weight"], W[p + "in_proj_z.weight"]]).to(torch.bfloat16)
        ab = torch.cat([W[p + "in_proj_a.weight"], W[p + "in_proj_b.weight"]]).half()
        mix = MixGDN(k, Linear(qkvz, FMT), Linear(ab, [Int8Rows(bf16=True)]),
                     Linear(W[p + "out_proj.weight"].to(torch.bfloat16), FMT), W[p + "conv1d.weight"], W[p + "A_log"],
                     W[p + "dt_bias"], W[p + "norm.weight"].to(torch.bfloat16), cfg.linear_num_key_heads,
                     cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim, eps,
                     sigmoid_gate=cfg.output_gate_type == "sigmoid")
        mlp = DenseMLP(Linear(r(H, 48), FMT), 48, gate_up=Linear(r(96, H), FMT))
        sites.append(Site(mix, close={"next_norm": r(H, scale=1.0)}))
        sites.append(Site(mlp, close={"next_norm": r(H, scale=1.0)}))
    return Model(embed=Embed(r(vocab, H, scale=1.0)), residual=ResidualAdd(add_rms, eps), sites=sites,
                 head=Head(r(vocab, H), FMT), pick=Pick(), vocab=vocab, hidden=H, dtype=torch.bfloat16,
                 begin={"norm": r(H, scale=1.0)}, block_rows=block_rows)
