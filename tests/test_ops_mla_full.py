"""ENG-593 (WP4): `attn.mla`'s full kind on the CPU, and the window and sparse kinds as they were.

The host group handed in: the row norm and the rotary a row at a time, and the milestone kernels' references for the
rest (engine/models/hy4_flash/kernels.py `mm_reference`, `mla_rows_reference`; the latter behind `mla_rows`' own
asserts, so the host form holds the kernel's contract). The model: two full layers, each with a dense MLP, on a plain
residual whose products take a row at a time; layer 0 with a learned sink, the gate as wide as the output, the
query's low-rank pair and the output norm; layer 1 with the finite sink, the head gate, the query read directly, no
output norm and its own scale.

  1  twins: a chain block's rows (every width) are the decode steps' rows, a tree block's rows its paths' decode
     rows, a prompt chunk's rows the decode steps' (logits, final rows and the view's latents; one chunk a pass, and
     three consecutive chunks of one state in one pass), bit for bit; a chain row reads the range of its keys in
     place, a branch row its list (the committed rows, then its path's)
  2  the commit: a tree verified and a moved path committed leaves the view's rows, the next decode step and the
     next verify as plain decode leaves them; a chain path moves nothing
  3  the self-check passes every case (chains of every width, the tree, two lanes, the image), the prompt fed by
     decode steps and by the prompt pass; a block whose list would be longer than `list_keys` (and any non-chain
     block with no list) is refused on the host, never cut, and a chain block still runs
  4  the arithmetic it names: one full layer's rows against a transcription of gated latent attention in fp32 (keys
     and values expanded by kv_b, every earlier row visible, the sink as one more logit, the head gate in fp32),
     within bf16 rounding; the finite sink is no sink; the head gate is upstream's expression and the channel gate
     the other kinds', to the bit
  5  options: the window and sparse kinds describe their core as before, have no columns and no commit step, and
     refuse the full kind's options; a full layer refuses what it cannot take; its options set are in its scalars and
     the plan digest; only full layers are the runtime's committers
  6  the twins and the self-check on the milestone kernels themselves (kernels.py `norm`, `rot`, `mm`, `mla_rows`) in
     the Triton interpreter (skipped without Triton)

Run: python tests/test_ops_mla_full.py
"""

from __future__ import annotations

import os
import sys
import types
import unittest

os.environ.setdefault("TRITON_INTERPRET", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from engine.methods.formats.bf16 import Plain  # noqa: E402
from engine.methods.ops.attn_mla import FINITE_SINK, AttnMLA  # noqa: E402
from engine.methods.ops.embed import Embed  # noqa: E402
from engine.methods.ops.head import Head  # noqa: E402
from engine.methods.ops.linear import Linear  # noqa: E402
from engine.methods.ops.mlp_dense import DenseMLP  # noqa: E402
from engine.methods.ops.pick import Pick  # noqa: E402
from engine.methods.ops.residual_add import ResidualAdd  # noqa: E402
from engine.methods.passes import plan as P  # noqa: E402
from engine.methods.passes import stage as S  # noqa: E402
from engine.methods.passes.runtime import Ctx, Part, Runtime  # noqa: E402
from engine.methods.passes.selfcheck import self_check  # noqa: E402
from engine.methods.passes.state import GenericState  # noqa: E402
from engine.models.hy4_flash import kernels as K_  # noqa: E402
from families import toy  # noqa: E402

FMT = [Plain(rows=toy.rowwise, rows_max=1 << 30)]
VOCAB, HID, HEADS, NOPE, ROPE, V, RANK, QR, EPS = 64, 32, 2, 16, 16, 16, 16, 16, 1e-6
QK = NOPE + ROPE
MAX_LEN, BLOCK, LIST = 128, 12, 64
PROMPT = [5, 9, 31, 17, 22, 3, 40, 41, 12, 7]


# ------------------------------------------------------------------ the host group
def _norm(x, w, eps, out=None):
    """The row norm, a row at a time (kernels.py `norm`'s arithmetic: x / sqrt(mean(x^2) + eps) to bf16, times w)."""
    ys = []
    for i in range(x.shape[0]):
        xf = x[i:i + 1].float()
        n = (xf * (1.0 / torch.sqrt((xf * xf).sum(-1, keepdim=True) / xf.shape[-1] + eps))).to(torch.bfloat16)
        ys.append(n if w is None else (w.float() * n.float()).to(torch.bfloat16))
    y = torch.cat(ys)
    if out is None:
        return y
    out.copy_(y)
    return out


def _rot(x, cos, sin, d0):
    """The rotary on interleaved pairs from channel d0, in place, a row at a time (kernels.py `rot`'s arithmetic)."""
    n = cos.shape[1]
    for m in range(x.shape[0]):
        a, b = x[m, :, d0:d0 + 2 * n:2].float(), x[m, :, d0 + 1:d0 + 2 * n:2].float()
        c, s = cos[m].float(), sin[m].float()
        x[m, :, d0:d0 + 2 * n:2] = (a * c - b * s).to(x.dtype)
        x[m, :, d0 + 1:d0 + 2 * n:2] = (b * c + a * s).to(x.dtype)


READS: list = []
RECORD = [False]


def _rows(qa, qr, lat, ctl, sel, sink, scale):
    """`mla_rows_reference` behind `mla_rows`' asserts; each call's control kept while RECORD[0]."""
    T, H, R = qa.shape
    assert lat.shape[1] == R + qr.shape[2] and lat.stride(1) == 1 and qa.stride(2) == 1 and qr.stride(2) == 1
    assert ctl.dtype == torch.int32 and ctl.is_contiguous() and sel.dtype == torch.int32 and sel.stride(1) == 1
    assert sink.dtype == torch.float32 and tuple(sink.shape) == (H,) and ctl.shape == (T, 3)
    if RECORD[0]:
        READS.append((ctl.clone(), sel.clone()))
    return K_.mla_rows_reference(qa, qr, lat, ctl, sel, sink, scale)


HOST = types.SimpleNamespace(norm=_norm, rot=_rot, mm=K_.mm_reference, rows=_rows)


def _kernels():
    """The milestone kernels themselves, in the Triton interpreter; `mla_rows` behind the same recorder as the host's
    `_rows`, so the twins' read check sees the kernel group's calls too."""
    def rows(qa, qr, lat, ctl, sel, sink, scale):
        if RECORD[0]:
            READS.append((ctl.clone(), sel.clone()))
        return K_.mla_rows(qa, qr, lat, ctl, sel, sink, scale)
    return types.SimpleNamespace(norm=K_.norm, rot=K_.rot, mm=K_.mm, rows=rows)


# ------------------------------------------------------------------ the model
def _rope_table(n=MAX_LEN, theta=10000.0):
    inv = 1.0 / (theta ** (torch.arange(0, ROPE, 2, dtype=torch.float32) / ROPE))
    f = torch.arange(n, dtype=torch.float32)[:, None] * inv[None, :]
    return f.cos().to(torch.bfloat16), f.sin().to(torch.bfloat16)


def _r(g, *shape, scale=0.2, dtype=torch.bfloat16):
    return (torch.randn(*shape, generator=g) * scale).to(dtype)


def _lin(w):
    return Linear(w, FMT)


def layer(li, form, group=HOST, list_keys=LIST, seed=0):
    """A full layer and what it was given (`cfg`: its weights and options as handed in): form 0 (a learned sink, the
    channel gate, q_a, the output norm), form 1 (the finite sink, the head gate, q direct, no output norm, scale
    0.15)."""
    g = torch.Generator().manual_seed(700 + 11 * li + seed)
    cfg = dict(kv_b=_r(g, HEADS * (NOPE + V), RANK, scale=0.3), kv_a=_r(g, RANK + ROPE, HID, scale=0.3),
               kv_a_norm=_r(g, RANK, scale=0.1) + 1, o_proj=_r(g, HID, HEADS * V), rope_table=_rope_table())
    if form == 0:
        cfg.update(gate=_r(g, HEADS * V, HID), q_a=_r(g, QR, HID, scale=0.3), q_a_norm=_r(g, QR, scale=0.1) + 1,
                   q_b=_r(g, HEADS * QK, QR, scale=0.3), post_norm=_r(g, HID, scale=0.1) + 1,
                   sink=torch.randn(HEADS, generator=g), scale=None, gate_form="channel")
    else:
        cfg.update(gate=_r(g, HEADS, HID, scale=0.5), q_a=None, q_a_norm=None, q_b=_r(g, HEADS * QK, HID, scale=0.3),
                   post_norm=None, sink=None, scale=0.15, gate_form="head")
    op = AttnMLA(li, "full", _lin(cfg["gate"]), q_a=None if cfg["q_a"] is None else _lin(cfg["q_a"]),
                 q_a_norm=cfg["q_a_norm"], q_b=_lin(cfg["q_b"]), kv_a=_lin(cfg["kv_a"]), kv_a_norm=cfg["kv_a_norm"],
                 o_proj=_lin(cfg["o_proj"]), post_norm=cfg["post_norm"], heads=HEADS, qk=QK, nope=NOPE, rope=ROPE,
                 v=V, rank=RANK, eps=EPS, group=group, kv_b=cfg["kv_b"], rope_table=cfg["rope_table"],
                 sink=cfg["sink"], scale=cfg["scale"], gate_form=cfg["gate_form"], list_keys=list_keys)
    return op, cfg


def model(group=HOST, list_keys=LIST, block_rows=BLOCK, seed=0):
    g = torch.Generator().manual_seed(500 + seed)
    sites = []
    for li in range(2):
        op, _ = layer(li, li, group, list_keys, seed)
        mlp = DenseMLP(_lin(_r(g, HID, 48)), 48, gate_up=_lin(_r(g, 96, HID)))
        sites.append(Site_(op, _r(g, HID, scale=1.0)))
        sites.append(Site_(mlp, _r(g, HID, scale=1.0)))
    return P.Model(embed=Embed(_r(g, VOCAB, HID, scale=1.0)), residual=ResidualAdd(toy.add_rms, EPS), sites=sites,
                   head=Head(_r(g, VOCAB, HID), FMT), pick=Pick(), vocab=VOCAB, hidden=HID, dtype=torch.bfloat16,
                   begin={"norm": _r(g, HID, scale=1.0)}, block_rows=block_rows, chunk_rows=8)


def Site_(op, next_norm):
    return P.Site(op, close={"next_norm": next_norm})


def _same(a, b, what):
    assert a.dtype == b.dtype and a.shape == b.shape, (what, a.dtype, b.dtype, a.shape, b.shape)
    assert torch.equal(a, b), (what, (a.float() - b.float()).abs().max().item())


def _chain(n):
    return list(range(-1, n - 1))


def _decoded(rt, st, tokens):
    """Each token decoded at the state's length in turn: its logits and final row; the length moved."""
    lg, hid = [], []
    for t in tokens:
        rb = rt.decode(int(t), st)
        lg.append(rb["logits"][0].clone())
        hid.append(rb["hidden"][0].clone())
        st.length += 1
    return torch.stack(lg), torch.stack(hid)


def _fed(rt, cap=MAX_LEN):
    st = rt.new_state(cap)
    _decoded(rt, st, PROMPT)
    return st


def _path_rows(rt, st, L, tokens, parents):
    """Every row of a block as plain decode gives it: its path's tokens decoded from length L (the view's rows past
    the length are written again by each), the length put back."""
    paths = S.walk(tokens, parents, L).paths
    lg, hid = [], []
    for pa in paths:
        st.length = L
        a, b = _decoded(rt, st, [tokens[r] for r in pa])
        lg.append(a[-1])
        hid.append(b[-1])
    st.length = L
    return torch.stack(lg), torch.stack(hid), paths


def _lats(st, n):
    return [st[f"lat.{li}"][:n].clone() for li in range(2)]


# ------------------------------------------------------------------ 1
def _twins(group):
    rt = Runtime(model(group), "cpu", MAX_LEN)
    st = _fed(rt)
    L = st.length
    toks = [11, 23, 5, 60, 2, 19, 33, 8, 47, 14, 29, 3]
    want_lg, want_h = _decoded(rt, st, toks)
    want_lat = _lats(st, L + len(toks))
    for w in range(1, BLOCK + 1):
        st.length = L
        rb = rt.verify(toks[:w], _chain(w), st)
        _same(rb["logits"], want_lg[:w], f"chain {w}: logits")
        _same(rb["hidden"], want_h[:w], f"chain {w}: final rows")
    for got, want in zip(_lats(st, L + BLOCK), want_lat):
        _same(got, want, "the view after a block of every row: the decode steps' latents")
    tree = ([11, 50, 23, 5, 60, 7], [-1, 0, 0, 2, 3, 2])
    lg, hid, paths = _path_rows(rt, st, L, *tree)
    RECORD[0] = True
    del READS[:]
    try:
        rb = rt.verify(*tree, st)
    finally:
        RECORD[0] = False
    _same(rb["logits"], lg, "tree: logits")
    _same(rb["hidden"], hid, "tree: final rows")
    assert len(READS) == 2, f"{len(READS)} reads: one a full layer"
    for ctl, sel in READS:
        for i, pa in enumerate(paths):
            d = len(pa) - 1
            assert ctl[i].tolist() == [0, L + d + 1, int(pa[-1] != d)], (i, pa, ctl[i].tolist())
            if pa[-1] != d:
                assert sel[i, :L + d + 1].tolist() == list(range(L)) + [L + r for r in pa], (i, sel[i].tolist())
    seq = PROMPT + toks
    plain = rt.new_state(MAX_LEN)
    lg_all, h_all = _decoded(rt, plain, seq)
    for chunk in (8, 5):
        pst = rt.new_state(MAX_LEN)
        out = rt.prompt(pst, seq, head="all", chunk=chunk)
        last = len(seq) - (len(seq) % chunk or chunk)
        _same(out, lg_all[last:], f"prompt chunks of {chunk}: the last chunk's logits")
        _same(pst.hidden, h_all, f"prompt chunks of {chunk}: every chunk's final rows")
        for got, want in zip(_lats(pst, len(seq)), _lats(plain, len(seq))):
            _same(got, want, f"prompt chunks of {chunk}: the latents")
    # consecutive chunks of one state in one pass: each starts past the one before it (its `start`; the state's
    # length moves only after the pass)
    cst = rt.new_state(MAX_LEN)
    cuts = [(0, 8), (8, 16), (16, len(seq))]
    res = rt.chunks([(cst, seq[a:b], "all" if b == len(seq) else "none") for a, b in cuts])
    assert cst.length == len(seq)
    _same(res[-1]["logits"], lg_all[16:], "three chunks in one pass: the last chunk's logits")
    _same(torch.cat([r["hidden"] for r in res]), h_all, "three chunks in one pass: every chunk's final rows")
    for got, want in zip(_lats(cst, len(seq)), _lats(plain, len(seq))):
        _same(got, want, "three chunks in one pass: the latents")
    return f"chains 1..{BLOCK}, a tree of {len(tree[0])} rows ({sum(p[-1] != len(p) - 1 for p in paths)} by list), " \
           f"prompts of {len(seq)} in chunks of 8 and 5, and three chunks in one pass"


def test_full_rows_are_the_decode_steps_rows():
    return _twins(HOST)


# ------------------------------------------------------------------ 2
def test_the_commit_moves_a_path_to_its_positions():
    rt = Runtime(model(), "cpu", MAX_LEN)
    st, ref = _fed(rt), _fed(rt)
    L = st.length
    tree = ([11, 50, 23, 5, 60, 7], [-1, 0, 0, 2, 3, 2])
    rt.verify(*tree, st)
    rt.commit(st, [0, 2, 3, 4])
    assert st.length == L + 4
    _decoded(rt, ref, [11, 23, 5, 60])
    for got, want in zip(_lats(st, L + 4), _lats(ref, L + 4)):
        _same(got, want, "a moved path's latents at its positions")
    a, _ = _decoded(rt, st, [9])
    b, _ = _decoded(rt, ref, [9])
    _same(a, b, "the decode step after the commit")
    rb = rt.verify([4, 44, 13], _chain(3), st)
    want, _ = _decoded(rt, ref, [4, 44, 13])
    _same(rb["logits"], want, "the verify after the commit")
    rt.commit(st, [0, 1, 2])
    for got, want in zip(_lats(st, st.length), _lats(ref, ref.length)):
        _same(got, want, "a chain path: in place")
    c, _ = _decoded(rt, st, [30])
    d, _ = _decoded(rt, ref, [30])
    _same(c, d, "the decode step after a chain's commit")
    return "a moved path and a chain path"


# ------------------------------------------------------------------ 3
def _self_check(group, feeds=("decode", None)):
    rt = Runtime(model(group), "cpu", MAX_LEN)
    out = []
    for feed in feeds:
        res = self_check(rt, PROMPT, feed=feed, log=None)
        assert res["ok"], (feed, res)
        assert {c for c, _ in res["cases"]} == {"chain", "tree", "lanes", "image"} and res["rows"] == BLOCK, res
        assert sorted(w for c, w in res["cases"] if c == "chain") == list(range(2, BLOCK + 1)), res
        out.append(f"{feed or 'prompt pass'}: {len(res['cases'])} cases")
    return "; ".join(out)


def test_the_self_check_passes_with_its_tree_case():
    got = _self_check(HOST)
    tree = ([11, 50, 23, 5, 60, 7], [-1, 0, 0, 2, 3, 2])
    for keys, why in ((len(PROMPT) + 3, "list_keys"), (0, "list_keys")):
        rt = Runtime(model(list_keys=keys), "cpu", MAX_LEN)
        st = _fed(rt)
        try:
            rt.verify(*tree, st)
        except ValueError as err:
            assert why in str(err) and f"length {len(PROMPT)}" in str(err), str(err)
        else:
            raise AssertionError(f"a tree past a list of {keys} ran")
        L = st.length
        want, _ = _decoded(rt, st, [11, 23, 5])
        st.length = L
        _same(rt.verify([11, 23, 5], _chain(3), st)["logits"], want, f"list_keys {keys}: a chain runs")
    return got + f"; a tree past the list refused (list_keys {len(PROMPT) + 3} and 0)"


# ------------------------------------------------------------------ 4
def _transcribed(cfg, x, pos):
    """Gated latent attention as its reference states it, in fp32, from what the layer was handed (never the op's
    attributes): the query (q_a, its norm, q_b; or q_b alone), its rotary part turned; the latent normed, keys and
    values expanded by kv_b, the key's rotary part shared by the heads; each row over every row up to it, scaled
    (qk ** -0.5 by default), a learned sink one more logit; the gate; o_proj and its norm."""
    T = x.shape[0]

    def lin(w, t):
        return t.float() @ w.float().T

    def rms(t, w):
        return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + EPS) * w.float()

    def turn(t, c, s):
        out = torch.empty_like(t)
        a, b = t[..., 0::2], t[..., 1::2]
        out[..., 0::2], out[..., 1::2] = a * c - b * s, b * c + a * s
        return out
    cos, sin = cfg["rope_table"]
    c, s = cos[pos].float(), sin[pos].float()
    qin = x.float() if cfg["q_a"] is None else rms(lin(cfg["q_a"], x), cfg["q_a_norm"])
    q = lin(cfg["q_b"], qin).view(T, HEADS, QK)
    q = torch.cat([q[..., :NOPE], turn(q[..., NOPE:], c[:, None], s[:, None])], -1)
    ckv = lin(cfg["kv_a"], x)
    kv = (rms(ckv[:, :RANK], cfg["kv_a_norm"]) @ cfg["kv_b"].float().T).view(T, HEADS, NOPE + V)
    k = torch.cat([kv[..., :NOPE], turn(ckv[:, RANK:], c, s)[:, None].expand(T, HEADS, ROPE)], -1)
    scale = QK ** -0.5 if cfg["scale"] is None else cfg["scale"]
    sc = torch.einsum("ihd,jhd->hij", q, k) * scale
    sc = sc.masked_fill(~torch.ones(T, T, dtype=torch.bool).tril(), float("-inf"))
    if cfg["sink"] is not None:
        sc = torch.cat([sc, cfg["sink"].float().view(HEADS, 1, 1).expand(HEADS, T, 1)], -1)
    p = torch.softmax(sc, -1)[..., :T]
    o = torch.einsum("hij,jhv->ihv", p, kv[..., NOPE:])
    gate = torch.sigmoid(lin(cfg["gate"], x))
    o = (o * gate[..., None]).reshape(T, -1) if cfg["gate_form"] == "head" else o.reshape(T, -1) * gate
    y = lin(cfg["o_proj"], o)
    return y if cfg["post_norm"] is None else rms(y, cfg["post_norm"])


def test_the_arithmetic_is_gated_latent_attention():
    T = 9
    out = []
    for form in (0, 1):
        op, cfg = layer(form, form)
        x = _r(torch.Generator().manual_seed(40 + form), T, HID, scale=1.0)
        cols = S.columns([op])
        rb = S.row_buffers(cols, T, "cpu", VOCAB, HID, torch.bfloat16)
        S.stage(rb, cols, S.walk(list(range(T)), _chain(T), 0))
        st = GenericState([op.state(64)], 64, "cpu")
        y = op.bind("block")[0](Ctx("block", [Part(st, rb["d"], rb, T, slice(0, T))]), x)
        want = _transcribed(cfg, x, torch.arange(T))
        err = ((y.float() - want).norm() / want.norm()).item()
        assert y.dtype == torch.bfloat16 and err < 2e-2, (form, err)
        out.append(f"form {form}: relative error {err:.1e}")
    assert FINITE_SINK == -1e30
    # the gate to the bit, a row at a time: the head form is upstream's (o [heads, v] in fp32 times sigmoid(g) in
    # fp32, rounded to o's dtype), the channel form the window and sparse kinds' (bf16)
    g = torch.Generator().manual_seed(77)
    o = _r(g, 5, HEADS, V, scale=1.0)
    for form, width in ((1, HEADS), (0, HEADS * V)):
        op, _ = layer(form, form)
        gt = _r(g, 5, width, scale=2.0)
        if form == 1:
            want = [(o[i:i + 1].float() * torch.sigmoid(gt[i:i + 1].float()).unsqueeze(-1)).to(o.dtype).view(1, -1)
                    for i in range(5)]
        else:
            want = [o[i:i + 1].reshape(1, -1) * torch.sigmoid(gt[i:i + 1]) for i in range(5)]
        _same(op._gated(o, gt), torch.cat(want), f"the {op.gate_form} gate")
    return "; ".join(out) + "; both gates to the bit"


# ------------------------------------------------------------------ 5
def test_the_options_and_the_other_kinds():
    import test_ops_gated_mla as GM
    keys = {"kind", "heads", "qk", "nope", "rope", "v", "rank", "eps"}
    for kind in ("window", "sparse"):
        op, G = GM._mla(kind)
        core = op.bind("block")[0].subs[0]
        assert set(core.scalars) == keys and core.launches == ("norm", "rot", "gather", "attend"), core.describe()
        assert op.columns() == () and op.column("lat_ctl") is None and not hasattr(op, "commit_step"), kind
        assert [s[0] for s in op.state(32).scratch][:1] == ["blat.1"], kind
        for bad in ({"kv_b": torch.zeros(1)}, {"gate_form": "head"}, {"list_keys": 8}, {"scale": 0.1},
                    {"sink": torch.zeros(2)}, {"rope_table": (torch.zeros(1), torch.zeros(1))}):
            try:
                GM.AttnMLA(1, kind, *([None] * 8), 1, 1, 1, 1, 1, 1, 1e-6, G, index=op.index, **bad)
            except ValueError as err:
                assert "full kind's options" in str(err), (kind, bad, str(err))
            else:
                raise AssertionError((kind, bad))
    op, cfg = layer(0, 0)
    kv_b = cfg["kv_b"]
    base = dict(kv_a=op.kv_a, kv_a_norm=op.kv_a_norm, o_proj=op.o_proj, heads=HEADS, qk=QK, nope=NOPE, rope=ROPE, v=V,
                rank=RANK, eps=EPS, group=HOST, q_a=op.q_a, q_a_norm=op.q_a_norm, q_b=op.q_b, post_norm=None,
                kv_b=kv_b, rope_table=_rope_table())
    for bad, why in (({"kv_b": None}, "both are needed"), ({"rope_table": None}, "both are needed"),
                     ({"q_a_norm": None}, "come together"), ({"window": 4}, "no window"),
                     ({"kv_b": kv_b[:-1]}, "kv_b"), ({"gate_form": "row"}, "gate_form"), ({"list_keys": -1}, "list_keys"),
                     ({"sink": torch.zeros(3)}, "a sink a head"), ({"index": object()}, "no indexer"),
                     ({"rope_table": (torch.zeros(8, 3), torch.zeros(8, 3))}, "rotary table")):
        try:
            AttnMLA(0, "full", op.gate, **{**base, **bad})
        except ValueError as err:
            assert why in str(err), (bad, str(err))
        else:
            raise AssertionError(bad)
    m = model()
    cores = [P.compile(m, "block").sites[k].op.subs[0] for k in (0, 2)]
    assert {k: cores[0].scalars[k] for k in set(cores[0].scalars) - keys} == {"sink": "learned", "list_keys": LIST}
    assert {k: cores[1].scalars[k] for k in set(cores[1].scalars) - keys} == {
        "scale": 0.15, "gate_form": "head", "q": "direct", "post_norm": False, "list_keys": LIST}, cores[1].scalars
    digests = {P.compile(model(list_keys=k), r).digest() for k in (LIST, LIST + 1) for r in ("row", "block", "chunk")}
    assert len(digests) == 6, "an option and a regime each move the digest"
    rt = Runtime(m, "cpu", MAX_LEN)
    assert [op.layer for op in rt.committers] == [0, 1] and all(op.kind == "full" for op in rt.committers)
    assert [c.name for c in rt.cols if c.name.startswith("lat_")] == ["lat_ctl", "lat_sel"]
    assert "lat_sel" not in [c.name for c in rt.ccols], "the list is a block's column only"
    assert [v.name for d in m.state_decls(64) for v in d.views] == ["lat.0", "lat.1"] and not m.scratch(64), \
        "a full layer: its view, no scratch"
    return "window and sparse as they were; full: 10 refusals, its options in the digest"


# ------------------------------------------------------------------ 6
def test_on_the_milestone_kernels_in_the_interpreter():
    try:
        import triton  # noqa: F401
    except ImportError:
        raise unittest.SkipTest("no Triton (the milestone kernels run in its interpreter here)")
    if not K_.HAVE_TRITON:
        raise unittest.SkipTest("kernels.py found no Triton")
    G = _kernels()
    return _twins(G) + "; " + _self_check(G)


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
