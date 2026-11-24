"""ENG-595 (round 4 V5, V6): `embed.image_rows` as site 0's pre-site op (engine/methods/ops/image_rows.py; design D57,
R79), the plain stream's pre-site seam (engine/methods/ops/residual_add.py `pre_step` with the site's norm,
passes/plan.py `Site.pre_seam`) and attn.mla's staged rotary (`rope_from="staged"`), on LingSante's tiny model
(tests/families/lingsante.py) through its description on the generic runtime, CPU.

The twins (each to the bit, a whole prompt pass and the decode step after it):

  1  a text sequence: the description with the op equals the description without it (no pre-site op, the latent
     attention reading its table), every regime; the row and block steps of the op are the stream itself with no
     launch                                                                  test_a_text_sequence_is_the_text_path
  2  a chunk with no image row equals the text path: an image context whose image sits in a later chunk, chunk by
     chunk, the first chunk's rows equal to the text prompt's            test_a_chunk_without_image_rows_is_the_text_path
  3  image rows: a context whose image rows are the embedding rows of other tokens, its coordinates equal (t = h = w
     = the row's index), equals the text prompt with those tokens in place: whole, cut with a chunk border inside the
     image, and in a burst beside a text prompt (each prompt its lone bits); the rows read once a chunk they reach
                                                                             test_image_rows_twin
  4  the staged rotary: text rows whose rotary positions are the row's index plus 5 (a context with no image) equal a
     text sequence whose state's delta is 5 (the latent attention reading the table at "pos")
                                                                             test_the_staged_rotary_twin
  5  the staged rows: a row with three equal coordinates reads the table's row at its position, any other row
     engine/vision.py mrope_cos_sin of its coordinates and the context's axes, in the table's dtype; a chunk whose rows
     are at their staged positions stages nothing                            test_the_staged_rows
  6  the seam and the option: the plain stream refuses a pre-site op without the norm; a step that returns its input
     passes the stream on as it was; a changed h gets add_rms(h, None, w); attn.mla's rope_from refused off the full
     kind and for an unknown value, in the plan digest only when set   test_the_seam_and_the_option
  7  LayoutMM with the family's layout (lingsante/vision.py) on the tiny model: the image's rows land, the rotary is
     staged for the chunks the image and its positions reach, a prompt cut inside the image equals it whole, and the
     decode after it reads positions index + delta                           test_with_the_familys_layout

CPU. Run: python tests/test_ops_image_rows.py
"""

from __future__ import annotations

import dataclasses
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from engine import vision as V  # noqa: E402
from engine.methods.ops.image_rows import ImageRows  # noqa: E402
from engine.methods.passes import plan as P  # noqa: E402
from engine.methods.passes.runtime import Runtime  # noqa: E402
from families import lingsante as FL  # noqa: E402

MAX_LEN = 160
PROMPT = [5, 9, 31, 17, 22, 3, 40, 41, 12, 7, 60, 2, 19, 33]
ALT = [44, 45, 46, 47, 48]                   # the image's rows: these tokens' embedding rows
SPAN = (4, 5)                                # the image at rows 4 .. 8


class Ctx:
    """The image context's interface (engine/vision.py MMContext's): n, spans, embeds, pos3, axes."""

    def __init__(self, n, spans, rows, pos3, axes):
        self.n, self.spans, self.rows, self.pos3, self.axes = n, spans, rows, pos3, axes
        self.encoded = 0

    def embeds(self, j):
        self.encoded += 1
        return self.rows[j]


def _model(text: bool = False):
    """The served description of the tiny model; `text`: as before V5 and V6 (no pre-site op, the latent attention
    reading its table)."""
    m = FL.describe(FL.loaded(), MAX_LEN)
    if text:
        m.sites[0] = dataclasses.replace(m.sites[0], pre=(), pre_seam={})
        for s in m.sites:
            if getattr(s.op, "name", "") == "attn.mla":
                s.op.rope_from = "table"
    return m


def _rt(text: bool = False):
    return Runtime(_model(text), "cpu", MAX_LEN)


def _run(rt, toks, mm=None, delta=0, chunk=None, after=(7, 30)):
    st = rt.new_state(MAX_LEN)
    if mm is not None:
        st.mm = mm
    st.delta = delta
    lg = rt.prompt(st, toks, head="all", chunk=chunk)
    out = {"logits": lg[-1:].clone(), "hidden": st.hidden.clone()}
    for i, t in enumerate(after):
        rb = rt.decode(t, st)
        out[f"decode{i}"] = rb["logits"][:1].clone()
        st.length += 1
    return out


def _equal(a, b, what):
    for k in a:
        assert torch.equal(a[k], b[k]), f"{what}: {k} differs"


def _equal_ctx(n, rows):
    """A context with one image at SPAN whose rows are `rows` and whose coordinates are equal (t = h = w = index)."""
    pos3 = torch.arange(n).view(1, -1).expand(3, -1).clone()
    return Ctx(n, [V.Span(SPAN[0], SPAN[1], 0)], [rows], pos3, [0] * (FL.config().qk_rope_head_dim // 2))


def test_a_text_sequence_is_the_text_path():
    a, b = _rt(), _rt(text=True)
    for chunk in (None, 5):
        _equal(_run(a, PROMPT, chunk=chunk), _run(b, PROMPT, chunk=chunk), f"chunk {chunk}")
    for regime in ("row", "block"):
        inner = a.plan(regime).sites[0].pre[0].subs[0]
        assert inner.launches == () and inner.name == f"embed.image_rows/{regime}"
    assert a.plan("chunk").digest() != b.plan("chunk").digest()          # the op is in the plan, by name
    return "text prompts (whole, cut at 5) and their decodes equal the description without the op"


def test_a_chunk_without_image_rows_is_the_text_path():
    rt = _rt()
    n = len(PROMPT)
    W = FL.loaded().W["word_embeddings.weight"]
    later = Ctx(n, [V.Span(10, 3, 0)], [W[torch.tensor([50, 51, 52])]],
                torch.arange(n).view(1, -1).expand(3, -1).clone(), [0] * (FL.config().qk_rope_head_dim // 2))
    st, tx = rt.new_state(MAX_LEN), rt.new_state(MAX_LEN)
    st.mm, st.delta, tx.delta = later, 0, 0
    a = rt.chunks([(st, PROMPT[:8], "all")])[0]
    b = rt.chunks([(tx, PROMPT[:8], "all")])[0]
    assert torch.equal(a["logits"], b["logits"]) and torch.equal(a["hidden"], b["hidden"])
    assert later.encoded == 0, "an image no chunk reached was encoded"
    return "rows 0 .. 7 of a prompt whose image is at 10 .. 12: the text prompt's bits; the image not encoded"


def test_image_rows_twin():
    rt = _rt()
    W = FL.loaded().W["word_embeddings.weight"]
    toks = list(PROMPT)
    twin = toks[:SPAN[0]] + ALT + toks[SPAN[0] + SPAN[1]:]
    pads = toks[:SPAN[0]] + [63] * SPAN[1] + toks[SPAN[0] + SPAN[1]:]
    want = _run(rt, twin)
    for chunk in (None, 6, 3):
        mm = _equal_ctx(len(pads), W[torch.tensor(ALT)])
        _equal(_run(rt, pads, mm, chunk=chunk), want, f"image rows, chunk {chunk}")
        assert mm.encoded == (1 if chunk is None else len({(SPAN[0] + i) // chunk for i in range(SPAN[1])})), \
            (chunk, mm.encoded)
    # a burst: the image prompt beside a text prompt, each its lone bits
    other = [11, 23, 35, 47, 2, 8]
    s1, s2 = rt.new_state(MAX_LEN), rt.new_state(MAX_LEN)
    s1.mm, s1.delta, s2.delta = _equal_ctx(len(pads), W[torch.tensor(ALT)]), 0, 0
    out = rt.prompts([(s1, pads), (s2, other)], head="all", chunk=6)
    assert torch.equal(s1.hidden, want["hidden"]) and torch.equal(out[0][-1:], want["logits"])
    lone = _run(rt, other, chunk=6, after=())
    assert torch.equal(s2.hidden, lone["hidden"]) and torch.equal(out[1][-1:], lone["logits"])
    return (f"image rows = their tokens' embeddings: whole and cut at 6 and 3 equal the twin prompt, decodes too; a burst "
            f"(joint {rt.prefill_joint_ok}) beside a text prompt, each its lone bits")


def test_the_staged_rotary_twin():
    rt = _rt()
    n = len(PROMPT)
    shifted = Ctx(n, [], [], torch.arange(n).view(1, -1).expand(3, -1) + 5, [0] * (FL.config().qk_rope_head_dim // 2))
    for chunk in (None, 4):
        a = _run(rt, PROMPT, shifted, delta=5, chunk=chunk)          # positions staged: no rope rows (they match)
        b = _run(rt, PROMPT, shifted, delta=0, chunk=chunk, after=())   # rope rows staged: the table at index + 5
        c = _run(rt, PROMPT, delta=5, chunk=chunk)                   # no context: the table at "pos" = index + 5
        _equal(a, c, f"matched, chunk {chunk}")
        assert torch.equal(b["hidden"], c["hidden"]) and torch.equal(b["logits"], c["logits"]), f"staged, chunk {chunk}"
    # the control: the latent attention's rotary moves the rows (at index, not index + 5, they differ)
    assert not torch.equal(_run(rt, PROMPT, after=())["hidden"], c["hidden"])
    return "rows at index + 5 by staged rotary rows equal the table at a staged delta of 5 (whole, cut at 4)"


def _part(mm, start, M, delta=0):
    return types.SimpleNamespace(state=types.SimpleNamespace(mm=mm, delta=delta), start=start, M=M, d={},
                                 sl=slice(0, M))


def test_the_staged_rows():
    from engine.models.lingsante.describe import rope_inv, rope_table
    cfg = FL.config()
    F_ = cfg.qk_rope_head_dim // 2
    cos, sin = rope_table(cfg, MAX_LEN, torch.bfloat16)
    inv = rope_inv(cfg)
    op = ImageRows(rope=(cos, sin, inv))
    n = 12
    pos3 = torch.arange(n).view(1, -1).expand(3, -1).clone()
    pos3[1, 4:8] = torch.tensor([2, 2, 3, 3])
    pos3[2, 4:8] = torch.tensor([3, 4, 3, 4])
    pos3[:, 8:] -= 3
    axes = [1, 2] * 3 + [0] * (F_ - 6)
    mm = Ctx(n, [], [], pos3, axes)
    p = _part(mm, 0, n)
    op._stage_rope(p, mm, 0, n)
    c, s = p.d["rope_cos"], p.d["rope_sin"]
    assert c.shape == (n, F_) and c.dtype == torch.bfloat16
    eq = [0, 1, 2, 3, 8, 9, 10, 11]
    assert torch.equal(c[eq], cos[pos3[0, eq]]) and torch.equal(s[eq], sin[pos3[0, eq]])
    mc, ms = V.mrope_cos_sin(pos3[:, 4:8], inv, torch.tensor(axes), dtype=torch.bfloat16)
    assert torch.equal(c[4:8], mc[:, :F_]) and torch.equal(s[4:8], ms[:, :F_])
    assert not torch.equal(c[4:8], cos[pos3[0, 4:8]]), "the image rows' rotary is the 1-D table's"
    # rows at their staged positions (index + delta): nothing staged
    q = _part(mm, 8, 4, delta=-3)
    op._stage_rope(q, mm, 8, 12)
    assert q.d == {}
    try:
        ImageRows(rope=(cos, sin, inv[:-1]))
    except ValueError:
        pass
    else:
        raise AssertionError("a table and frequencies of two widths were taken")
    return "equal coordinates read the table, others mrope_cos_sin; rows at their staged positions stage nothing"


def test_the_seam_and_the_option():
    from engine.methods.ops.attn_mla import AttnMLA
    from engine.methods.ops.base import Step
    from engine.models.lingsante import describe as D
    P_ = D.Parts(FL.config(), FL.loaded(), "cpu", MAX_LEN)
    res = P_.residual()
    same = Step("t", "t", lambda ctx, h: h)
    try:
        res.pre_step("chunk", None, same)
    except ValueError:
        pass
    else:
        raise AssertionError("the plain stream took a pre-site op without the norm")
    w = P_.norm(0)
    st = res.pre_step("chunk", None, same, norm=w)
    h = torch.randn(3, FL.config().hidden_size).to(torch.bfloat16)
    s = (h, torch.zeros_like(h))
    assert st(None, s) is s
    h2 = h + 1
    got = res.pre_step("chunk", None, Step("t", "t", lambda ctx, x: h2), norm=w)(None, s)
    assert got[0] is h2 and torch.equal(got[1], res.add_rms(h2, None, w, res.eps)[1])
    # the option
    m = P_.mla(3)
    assert m.rope_from == "staged" and m._options().get("rope") == "staged"
    m.rope_from = "table"
    assert "rope" not in m._options()
    kw = dict(kv_b=m.wk.new_zeros(m.heads * (m.nope + m.v), m.R), rope_table=(P_.cos, P_.sin))
    args = (3, "full", m.gate, None, None, m.q_b, m.kv_a, m.kv_a_norm, m.o_proj, None, m.heads, m.qk, m.nope, m.rope,
            m.v, m.R, m.eps, m.G)
    for bad in ({"rope_from": "pos3"},):
        try:
            AttnMLA(*args, **kw, **bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")
    try:
        AttnMLA(3, "window", m.gate, None, None, m.q_b, m.kv_a, m.kv_a_norm, m.o_proj, None, m.heads, m.qk, m.nope,
                m.rope, m.v, m.R, m.eps, m.G, window=4, rope_from="staged")
    except ValueError:
        pass
    else:
        raise AssertionError("a window layer took rope_from")
    return "no norm refused; the same h passes the stream on; a new h gets its norm; rope_from checked and digested"


def test_with_the_familys_layout():
    from engine.methods.mm_layout import LayoutMM
    from engine.models.lingsante import vision as LV
    cfg = FL.config()
    rope = cfg.qk_rope_head_dim
    W = FL.loaded().W["word_embeddings.weight"]
    g = torch.Generator().manual_seed(7)
    grid = (1, 4, 6)                                   # 2 x 3 merged rows: h and w differ from t
    tower = types.SimpleNamespace(cfg=types.SimpleNamespace(spatial_merge_size=2), calls=0)

    def encode(px, gr):
        tower.calls += 1
        return (torch.randn(6, cfg.hidden_size, generator=g) * W.float().std()).to(torch.bfloat16)
    tower.encode = encode
    img = V.Image(torch.zeros(24, 4), grid, b"\x01" * 16)
    ids = PROMPT[:3] + [63] * 6 + PROMPT[3:9]
    eng_cfg = types.SimpleNamespace(rotary_dim=rope, mrope_section=[2, 3, 3])
    rt = _rt()
    outs = []
    for chunk in (None, 5, 2):
        mm = LayoutMM(ids, [V.Span(3, 6, 0)], [img], tower, eng_cfg, positions=LV.rope_positions, axes=LV.rope_axes)
        if not outs:
            rows = mm.embeds(0)                       # the same rows for every cut (the tower's one encode)
        mm._emb[0] = rows
        outs.append(_run(rt, ids, mm, delta=mm.delta, chunk=chunk))
    for o, chunk in zip(outs[1:], (5, 2)):
        _equal(o, outs[0], f"cut at {chunk}")
    assert mm.delta == int(mm.pos3[0].max()) + 1 - len(ids) < 0
    # the rows landed (a prompt with the placeholders' own rows differs) and the rotary moved them (staged rows)
    plain = _run(rt, ids, delta=mm.delta)
    assert not torch.equal(plain["hidden"][3:9], outs[0]["hidden"][3:9])
    p = _part(mm, 0, len(ids), delta=mm.delta)
    rt.model.sites[0].pre[0]._stage_rope(p, mm, 0, len(ids))
    assert "rope_cos" in p.d
    return f"LayoutMM on the tiny model: image rows and staged rotary, delta {mm.delta}; cut at 5 and 2 equals whole"


# ------------------------------------------------------------------ run
if __name__ == "__main__":
    fails = 0
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        try:
            print(f"  {name:<54} ok   {fn() or ''}", flush=True)
        except AssertionError as e:
            fails += 1
            print(f"  {name:<54} FAIL {e}", flush=True)
    print(f"{len(tests) - fails} passed" + (f", {fails} FAILED" if fails else ""))
    sys.exit(1 if fails else 0)
