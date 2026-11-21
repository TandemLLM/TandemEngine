"""A made-up family of the Qwen line, built from library ops only (ENG-510, R71a; design D59, 6.3): the acceptance test
of "a model is a description". It has no stored bits to keep, so it is held by the passes' own rules: P1's script
twice equal and moved by one ulp, the self-check, two lanes, the prompt pass's cuts, windows and joint prefill against
its decode steps, every cache tier, and its multi-token-prediction head.

    weights(seed=0) -> W           a tiny model's weights (vocab 128, hidden 128, 4 layers: three of `mix.gdn`, one of
                                   gated `attn.gqa`; each with `mlp.moe` and a shared expert; `residual.mixer_hc`)
    describe(W, max_len) -> Model  its forward as sites
    mtp(W, max_len) -> Model       its draft head: `embed.join` of the next token and the main model's final row, one
                                   gated attention site and one dense site on a plain residual, the main model's head
    build(perturb=False)           the family suite's driver (the runtime's verbs and its prompt pass)

On a CPU the kernels handed in (D52) are the host forms below: the attention's prep, rows and chunk, and the experts'
pairs, each a row (or a pair) at a time, so a row's bits are its own in any block or chunk. The library ops' own host
forms do the rest (the gated delta rule, the streams' mixers, `int8_rows` products on fp16 weights, the router's and
the combine's references). On a device the kernels are the line's (wave E, R71b).
"""

from __future__ import annotations

import types

import torch
import torch.nn.functional as F

from engine.methods.formats.int8_rows import Int8Rows
from engine.methods.ops.attn_gqa import AttnGQA
from engine.methods.ops.embed import Embed
from engine.methods.ops.embed_join import EmbedJoin
from engine.methods.ops.head import Head
from engine.methods.ops.linear import Linear
from engine.methods.ops.mix_gdn import MixGDN
from engine.methods.ops.mlp_combine import Combine
from engine.methods.ops.mlp_dense import DenseMLP
from engine.methods.ops.mlp_moe import Experts, MoE
from engine.methods.ops.norm_rms import NormRMS
from engine.methods.ops.pick import Pick
from engine.methods.ops.residual_add import ResidualAdd
from engine.methods.ops.residual_mixer_hc import ResidualMixerHC
from engine.methods.ops.route_topk import RouteTopK
from engine.methods.passes.plan import Model, Site

NEEDS = "host"
#: a weight every row of every call reads (the first site's stream norm; the token table's first row is token 0's,
#: which the suite's script never feeds)
PERTURB = "layers.0.mix.hc_norm"

CFG = types.SimpleNamespace(
    vocab=128, hidden=128, layers=("gdn", "gdn", "gdn", "attn"), streams=2, rank=8, eps=1e-6,
    key_heads=2, value_heads=4, key_dim=16, value_dim=16, taps=4,
    heads=4, kv_heads=2, head_dim=32, experts=4, topk=2, expert_width=128, shared_width=128,
    block_rows=16, chunk_rows=16, rope_theta=10000.0)


def weights(seed: int = 0) -> dict:
    c = CFG
    g = torch.Generator().manual_seed(1000 + seed)
    H, hc, R = c.hidden, c.streams, c.rank

    def r(*shape, scale=0.08, dtype=torch.float16):
        return (torch.randn(*shape, generator=g) * scale).to(dtype)
    W = {"embed_tokens.weight": r(c.vocab, H, scale=1.0, dtype=torch.bfloat16), "lm_head.weight": r(c.vocab, H)}

    def mixer(p, inject=True):
        W[p + "hc_norm"] = r(hc * H, scale=0.1, dtype=torch.bfloat16)
        down = r(R + (hc if inject else 0), hc * H)
        W[p + "down"], W[p + "up"] = down, r(hc * H, R)
    C = 2 * c.key_heads * c.key_dim + c.value_heads * c.value_dim
    for li, kind in enumerate(c.layers):
        p = f"layers.{li}."
        mixer(p + "mix.")
        mixer(p + "mlp_mix.")
        if kind == "gdn":
            W[p + "qkvz"] = r(C + c.value_heads * c.value_dim, H)
            W[p + "ab"] = r(2 * c.value_heads, H)
            W[p + "conv"] = r(C, 1, c.taps, scale=0.5, dtype=torch.float32)
            W[p + "a_log"] = torch.rand(c.value_heads, generator=g) * 2 - 1
            W[p + "dt_bias"] = torch.rand(c.value_heads, generator=g)
            W[p + "gdn_norm"] = r(c.value_dim, scale=0.3, dtype=torch.bfloat16) + 1
            W[p + "gdn_out"] = r(H, c.value_heads * c.value_dim)
        else:
            D = c.head_dim
            W[p + "qkv"] = r((c.heads + 2 * c.kv_heads) * D, H)
            W[p + "attn_gate"] = r(c.heads * D, H)
            W[p + "attn_out"] = r(H, c.heads * D)
            W[p + "q_norm"] = r(D, scale=0.1, dtype=torch.bfloat16) + 1
            W[p + "k_norm"] = r(D, scale=0.1, dtype=torch.bfloat16) + 1
        W[p + "router"] = r(c.experts, H, scale=0.3)
        W[p + "w13"] = r(c.experts, 2 * c.expert_width, H, dtype=torch.bfloat16)
        W[p + "w2"] = r(c.experts, H, c.expert_width, dtype=torch.bfloat16)
        W[p + "shared_gate_up"] = r(2 * c.shared_width, H)
        W[p + "shared_down"] = r(H, c.shared_width)
    mixer("head.", inject=False)
    # the draft head
    D = c.head_dim
    W.update({"mtp.embed_norm": r(H, scale=0.1, dtype=torch.bfloat16) + 1,
              "mtp.hidden_norm": r(H, scale=0.1, dtype=torch.bfloat16) + 1, "mtp.proj": r(H, 2 * H),
              "mtp.attn_norm": r(H, scale=0.1, dtype=torch.bfloat16) + 1, "mtp.qkv": r((c.heads + 2 * c.kv_heads) * D, H),
              "mtp.attn_gate": r(c.heads * D, H), "mtp.attn_out": r(H, c.heads * D),
              "mtp.q_norm": r(D, scale=0.1, dtype=torch.bfloat16) + 1, "mtp.k_norm": r(D, scale=0.1, dtype=torch.bfloat16) + 1,
              "mtp.mlp_norm": r(H, scale=0.1, dtype=torch.bfloat16) + 1, "mtp.gate_up": r(2 * c.shared_width, H),
              "mtp.down": r(H, c.shared_width), "mtp.final_norm": r(H, scale=0.1, dtype=torch.bfloat16) + 1})
    return W


# ------------------------------------------------------------------ the CPU's kernels (the group handed in)
def _rope(max_len: int):
    D = CFG.head_dim
    inv = 1.0 / (CFG.rope_theta ** (torch.arange(0, D, 2, dtype=torch.float32) / D))
    f = torch.arange(max_len, dtype=torch.float32)[:, None] * inv[None, :]
    emb = torch.cat([f, f], -1)
    return emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)


def _norm(x, w, eps):
    xf = x.float()
    n = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(torch.bfloat16)
    return (n.float() * w.float()).to(torch.bfloat16)


def _rot(x, cos, sin):
    h = x.shape[-1] // 2
    rh = torch.cat([-x[..., h:], x[..., :h]], -1).float()
    return ((x.float() * cos.float()).to(torch.bfloat16).float() + (rh * sin.float()).to(torch.bfloat16).float()).to(torch.bfloat16)


def prep(qkv, pos, slot, qw, kw, cos, sin, kc, vc, hq: int, hk: int, eps: float):
    """The query heads normed and turned; the key heads the same and the value heads as they are, into the caches."""
    M, D = qkv.shape[0], kc.shape[2]
    c, s = cos[pos][:, None], sin[pos][:, None]
    q = _rot(_norm(qkv[:, :hq * D].view(M, hq, D), qw, eps), c, s)
    k = _rot(_norm(qkv[:, hq * D:(hq + hk) * D].view(M, hk, D), kw, eps), c, s)
    v = qkv[:, (hq + hk) * D:].view(M, hk, D)
    kc[:, slot] = k.transpose(0, 1).to(kc.dtype)
    vc[:, slot] = v.transpose(0, 1).to(vc.dtype)
    return q


def _attend(q, k, v, rep: int):
    """One row: q [Hq, D] over its keys k, v [Hk, n, D] -> [Hq, D] fp32."""
    D = q.shape[-1]
    kk, vv = k.float().repeat_interleave(rep, 0), v.float().repeat_interleave(rep, 0)
    s = torch.einsum("hd,hnd->hn", q.float(), kk) * D ** -0.5
    return torch.einsum("hn,hnd->hd", torch.softmax(s, -1), vv)


def rows(q, kc, vc, ctl, anc, ns, bufs=None, out=None, ks=None, vs=None):
    """A block's rows a row at a time: each row's visible keys (`ctl`), its ancestors in the block (`anc`)."""
    M, HQ, D = q.shape
    rep = HQ // kc.shape[0]
    out = torch.empty(M, HQ, D, dtype=torch.bfloat16, device=q.device) if out is None else out
    for t in range(M):
        n, L = (int(x) for x in ctl[t, :2].tolist())
        pos = torch.arange(n)
        slot = torch.where(pos >= L, anc[t].long()[(pos - L).clamp(min=0, max=anc.shape[1] - 1)], pos)
        out[t] = _attend(q[t], kc[:, slot], vc[:, slot], rep)
    return out


def chunk(qh, k, v):
    """A prompt chunk's rows a row at a time over the keys up to each, the rows' arithmetic: the chunk equals rows."""
    _, HQ, T, D = qh.shape
    L = k.shape[2] - T
    rep = HQ // k.shape[1]
    o = torch.stack([_attend(qh[0, :, t], k[0, :, :L + t + 1], v[0, :, :L + t + 1], rep) for t in range(T)], 1)
    return o.to(torch.bfloat16).unsqueeze(0)


GROUP = types.SimpleNamespace(prep=prep, rows=rows, chunk=chunk, class_of=lambda rows_, cap: 1)


def pairs(x, ids, bank):
    """Every (row, slot) pair through its expert, a pair at a time -> [M S, H] fp32."""
    M, S = ids.shape
    I = bank.w13.shape[1] // 2
    out = []
    for p, e in enumerate(ids.reshape(-1).tolist()):
        xr = x[p // S].float()
        g = (bank.w13[e, :I].float() @ xr).to(torch.bfloat16).float()
        u = (bank.w13[e, I:].float() @ xr).to(torch.bfloat16).float()
        a = (F.silu(g).to(torch.bfloat16).float() * u).to(torch.bfloat16).float()
        out.append(bank.w2[e].float() @ a)
    return torch.stack(out)


def add_rms(h, d, w, eps, **kw):
    """(h + d, its norm times w), a row at a time."""
    if d is not None:
        h = (h.float() + d.float()).to(torch.bfloat16)
    return h, torch.cat([_norm(h[i:i + 1], w, eps) for i in range(h.shape[0])])


def _lin(w, f32=False, label=""):
    return Linear(w, [Int8Rows()], label=label, f32=f32)


def _router(w):
    rt = RouteTopK(None, logits=_lin(w, f32=True), k=CFG.topk, rule="softmax", renorm=True, score_dtype=torch.float32)
    rt.select = lambda logits: rt.reference(None, logits)
    return rt


def _attention(W, p: str, li: int, cos, sin):
    c = CFG
    return AttnGQA(li, _lin(W[p + "qkv"]), _lin(W[p + "attn_out"]), c.heads, c.kv_heads, c.head_dim, W[p + "q_norm"],
                   W[p + "k_norm"], cos, sin, c.eps, GROUP, gate=_lin(W[p + "attn_gate"]))


def describe(W: dict, max_len: int = 256) -> Model:
    c = CFG
    cos, sin = _rope(max_len)
    sites = []
    for li, kind in enumerate(c.layers):
        p = f"layers.{li}."
        if kind == "gdn":
            mix = MixGDN(li, _lin(W[p + "qkvz"]), Linear(W[p + "ab"], [Int8Rows(bf16=True)]), _lin(W[p + "gdn_out"]),
                         W[p + "conv"], W[p + "a_log"], W[p + "dt_bias"], W[p + "gdn_norm"], c.key_heads, c.value_heads,
                         c.key_dim, c.value_dim, c.eps, sigmoid_gate=True)
        else:
            mix = _attention(W, p, li, cos, sin)
        bank = types.SimpleNamespace(w13=W[p + "w13"], w2=W[p + "w2"], E=c.experts)
        moe = MoE(_router(W[p + "router"]), Experts(bank, rows=pairs, chunk=pairs), Combine(),
                  shared=DenseMLP(_lin(W[p + "shared_down"]), c.shared_width, gate_up=_lin(W[p + "shared_gate_up"])),
                  label=p + "mlp")
        nxt = f"layers.{li + 1}.mix." if li + 1 < len(c.layers) else "head."
        sites.append(Site(mix, open={"norm": W[p + "mix.hc_norm"], "down": W[p + "mix.down"], "up": W[p + "mix.up"]},
                          close={"rank": c.rank, "next_norm": W[p + "mlp_mix.hc_norm"]}))
        sites.append(Site(moe, open={"norm": W[p + "mlp_mix.hc_norm"], "down": W[p + "mlp_mix.down"],
                                     "up": W[p + "mlp_mix.up"]},
                          close={"rank": c.rank, "next_norm": W[nxt + "hc_norm"]}))
    return Model(embed=Embed(W["embed_tokens.weight"]), residual=ResidualMixerHC(c.hidden, c.streams, c.eps),
                 sites=sites, head=Head(W["lm_head.weight"], [Int8Rows()]), pick=Pick(), vocab=c.vocab,
                 hidden=c.hidden, dtype=torch.bfloat16,
                 end={"norm": W["head.hc_norm"], "down": W["head.down"], "up": W["head.up"]},
                 block_rows=c.block_rows, chunk_rows=c.chunk_rows)


def mtp(W: dict, max_len: int = 256) -> Model:
    """The draft head: row i takes token i + 1 and the main model's final row at i, and gives token i + 2's logits."""
    c = CFG
    cos, sin = _rope(max_len)
    join = EmbedJoin(W["embed_tokens.weight"], NormRMS(W["mtp.embed_norm"], c.eps), NormRMS(W["mtp.hidden_norm"], c.eps),
                     _lin(W["mtp.proj"]), label="mtp.join")
    attn = AttnGQA(0, _lin(W["mtp.qkv"]), _lin(W["mtp.attn_out"]), c.heads, c.kv_heads, c.head_dim, W["mtp.q_norm"],
                   W["mtp.k_norm"], cos, sin, c.eps, GROUP, gate=_lin(W["mtp.attn_gate"]))
    mlp = DenseMLP(_lin(W["mtp.down"]), c.shared_width, gate_up=_lin(W["mtp.gate_up"]))
    sites = [Site(attn, close={"next_norm": W["mtp.mlp_norm"]}), Site(mlp, close={"next_norm": W["mtp.final_norm"]})]
    return Model(embed=join, residual=ResidualAdd(add_rms, c.eps), sites=sites, head=Head(W["lm_head.weight"], [Int8Rows()]),
                 pick=Pick(), vocab=c.vocab, hidden=c.hidden, dtype=torch.bfloat16, begin={"norm": W["mtp.attn_norm"]},
                 block_rows=c.block_rows, chunk_rows=c.chunk_rows)


def runtime(W: dict | None = None, max_len: int = 256, head: bool = False):
    from engine.methods.passes.runtime import Runtime
    W = weights() if W is None else W
    return Runtime(mtp(W, max_len) if head else describe(W, max_len), "cpu", max_len)


def build(perturb: bool = False):
    from families.base import one_ulp
    from families.runtime import RuntimeDriver
    W = weights()
    if perturb:
        one_ulp(W[PERTURB])
    return RuntimeDriver("qline", runtime(W), 128)
