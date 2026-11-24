"""ENG-605 D3: `attn.mla`'s full kind with a group's path members (tools/k_mla_full.py `group`: `split`, `class_of`,
`anc`) on the CPU, on tests/test_ops_mla_full.py's two-layer model. The host's `split` is the reference in chunks of 8
keys and steps of 4 (so a short prompt crosses chunks); the kernels' own form runs in the Triton interpreter.

  1  twins: a chain block's rows (every width) are the decode steps' rows, a tree block's rows (their paths through
     "anc") its paths' decode rows, a prompt chunk's rows the decode steps' (chunks of 8 and 5, three chunks in one
     pass), logits, final rows and latents, bit for bit
  2  the commit: a moved path's latents at their positions, the next decode step and verify as plain decode's
  3  the self-check passes every case, fed by decode steps and by the prompt pass; a tree at a length past what a
     list would hold runs and is its paths' decode rows (no list)
  4  the class: the op is classed ("mla", the group's `class_of`), the runtime's parts carry it and the graph key
     moves with it; the columns are the standard "ctl" and the group's "anc"; the core's launches and options name
     the path read; the plan digest is not the serial group's; a group with `split` and a list, or without its
     class or width, is refused; a group without `split` is the op as before (no class, its columns, its launches)
  5  the arithmetic: one full layer's rows against the fp32 transcription (test_ops_mla_full 4), within bf16 rounding
  6  twins (on a feed of 30, so blocks and prompts cross a chunk) and the self-check on the kernels themselves
     (kernels.py `norm`, `rot`, `mm` and k_mla_full.split in chunks of 32) in the Triton interpreter (skipped without
     Triton)
  7  ENG-605 round 4 P4: a group whose `split` runs a prompt chunk's rows on the query-tiled program (`group(tile=3)`,
     its `chunk_launch`): the prompt step's launches name it, the decode and block steps' do not, only the prompt
     plan's digest moves; the twins of 1 hold on the host's tiled schedule
  8  the twins of 6 with the kernels' tiled prompt program in the Triton interpreter (skipped without Triton)

Run: python tests/test_ops_mla_split.py
"""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("TRITON_INTERPRET", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402

import test_ops_mla_full as MF  # noqa: E402
from engine.methods.ops.attn_mla import AttnMLA  # noqa: E402
from engine.methods.passes import graphs as GR  # noqa: E402
from engine.methods.passes import stage as S  # noqa: E402
from engine.methods.passes.runtime import Ctx, Part, Runtime  # noqa: E402
from engine.methods.passes.selfcheck import self_check  # noqa: E402
from engine.methods.passes.state import GenericState  # noqa: E402
from engine.models.hy4_flash import kernels as K_  # noqa: E402
from tools import k_mla_full as KF  # noqa: E402

#: keys a chunk on the host (the reference in steps of 4): the twins cross chunks on a prompt of 10
CHUNK = 8


def _host(chunk=CHUNK, tile=0):
    return types.SimpleNamespace(norm=MF._norm, rot=MF._rot, mm=K_.mm_reference, rows=MF._rows,
                                 **vars(KF.group(chunk=chunk, device=False, bn=4, tile=tile)))


HOST = _host()


def _kernels(chunk=32, tile=0):
    if not KF.HAVE_TRITON:
        from scriptmode import Skip
        raise Skip("no Triton (the interpreter runs on the Spark CPU)")
    return types.SimpleNamespace(norm=K_.norm, rot=K_.rot, mm=K_.mm, rows=K_.mla_rows,
                                 **vars(KF.group(chunk=chunk, tile=tile)))


def _model(group=HOST, block_rows=MF.BLOCK, seed=0):
    return MF.model(group, list_keys=0, block_rows=block_rows, seed=seed)


# ------------------------------------------------------------------ 1
def _twins(group, prompt=MF.PROMPT):
    rt = Runtime(_model(group), "cpu", MF.MAX_LEN)
    st = rt.new_state(MF.MAX_LEN)
    MF._decoded(rt, st, prompt)
    L = st.length
    toks = [11, 23, 5, 60, 2, 19, 33, 8, 47, 14, 29, 3]
    want_lg, want_h = MF._decoded(rt, st, toks)
    want_lat = MF._lats(st, L + len(toks))
    for w in range(1, MF.BLOCK + 1):
        st.length = L
        rb = rt.verify(toks[:w], MF._chain(w), st)
        MF._same(rb["logits"], want_lg[:w], f"chain {w}: logits")
        MF._same(rb["hidden"], want_h[:w], f"chain {w}: final rows")
    for got, want in zip(MF._lats(st, L + MF.BLOCK), want_lat):
        MF._same(got, want, "the view after a block of every row: the decode steps' latents")
    tree = ([11, 50, 23, 5, 60, 7], [-1, 0, 0, 2, 3, 2])
    lg, hid, paths = MF._path_rows(rt, st, L, *tree)
    rb = rt.verify(*tree, st)
    MF._same(rb["logits"], lg, "tree: logits")
    MF._same(rb["hidden"], hid, "tree: final rows")
    seq = list(prompt) + toks
    plain = rt.new_state(MF.MAX_LEN)
    lg_all, h_all = MF._decoded(rt, plain, seq)
    for chunk in (8, 5):
        pst = rt.new_state(MF.MAX_LEN)
        out = rt.prompt(pst, seq, head="all", chunk=chunk)
        last = len(seq) - (len(seq) % chunk or chunk)
        MF._same(out, lg_all[last:], f"prompt chunks of {chunk}: the last chunk's logits")
        MF._same(pst.hidden, h_all, f"prompt chunks of {chunk}: every chunk's final rows")
        for got, want in zip(MF._lats(pst, len(seq)), MF._lats(plain, len(seq))):
            MF._same(got, want, f"prompt chunks of {chunk}: the latents")
    cst = rt.new_state(MF.MAX_LEN)
    cuts = [(0, 8), (8, 16), (16, len(seq))]
    res = rt.chunks([(cst, seq[a:b], "all" if b == len(seq) else "none") for a, b in cuts])
    assert cst.length == len(seq)
    MF._same(res[-1]["logits"], lg_all[16:], "three chunks in one pass: the last chunk's logits")
    MF._same(torch.cat([r["hidden"] for r in res]), h_all, "three chunks in one pass: every chunk's final rows")
    for got, want in zip(MF._lats(cst, len(seq)), MF._lats(plain, len(seq))):
        MF._same(got, want, "three chunks in one pass: the latents")
    return (f"chains 1..{MF.BLOCK}, a tree of {len(tree[0])} rows through anc, prompts of {len(seq)} in chunks of 8 "
            f"and 5 and three chunks in one pass; {L + MF.BLOCK} keys in chunks of {group.split.chunk}")


def test_rows_are_the_decode_steps_rows():
    return _twins(HOST)


# ------------------------------------------------------------------ 2
def test_the_commit_moves_a_path_to_its_positions():
    rt = Runtime(_model(), "cpu", MF.MAX_LEN)
    st, ref = MF._fed(rt), MF._fed(rt)
    L = st.length
    tree = ([11, 50, 23, 5, 60, 7], [-1, 0, 0, 2, 3, 2])
    rt.verify(*tree, st)
    rt.commit(st, [0, 2, 3, 4])
    assert st.length == L + 4
    MF._decoded(rt, ref, [11, 23, 5, 60])
    for got, want in zip(MF._lats(st, L + 4), MF._lats(ref, L + 4)):
        MF._same(got, want, "a moved path's latents at its positions")
    a, _ = MF._decoded(rt, st, [9])
    b, _ = MF._decoded(rt, ref, [9])
    MF._same(a, b, "the decode step after the commit")
    rb = rt.verify([4, 44, 13], MF._chain(3), st)
    want, _ = MF._decoded(rt, ref, [4, 44, 13])
    MF._same(rb["logits"], want, "the verify after the commit")
    return "a moved path, then decode and verify as plain decode"


# ------------------------------------------------------------------ 3
def _self_check(group, feeds=("decode", None)):
    rt = Runtime(_model(group), "cpu", MF.MAX_LEN)
    out = []
    for feed in feeds:
        res = self_check(rt, MF.PROMPT, feed=feed, log=None)
        assert res["ok"], (feed, res)
        assert {c for c, _ in res["cases"]} == {"chain", "tree", "lanes", "image"} and res["rows"] == MF.BLOCK, res
        out.append(f"{feed or 'prompt pass'}: {len(res['cases'])} cases")
    return "; ".join(out)


def test_the_self_check_and_a_tree_past_a_list():
    got = _self_check(HOST)
    rt = Runtime(_model(), "cpu", MF.MAX_LEN)
    st = rt.new_state(MF.MAX_LEN)
    long = [(7 * i + 3) % MF.VOCAB for i in range(MF.LIST + 6)]
    MF._decoded(rt, st, long)
    L = st.length
    tree = ([11, 50, 23, 5, 60, 7], [-1, 0, 0, 2, 3, 2])
    lg, hid, _ = MF._path_rows(rt, st, L, *tree)
    rb = rt.verify(*tree, st)
    MF._same(rb["logits"], lg, f"a tree at length {L}: logits")
    MF._same(rb["hidden"], hid, f"a tree at length {L}: final rows")
    return got + f"; a tree at length {L} (a list of {MF.LIST} would refuse it): its paths' decode rows"


# ------------------------------------------------------------------ 4
def test_the_class_the_columns_and_the_options():
    op, _ = MF.layer(0, 0, HOST, list_keys=0)
    assert op.split and op.cls_key == "mla" and op.ctx_class(33, 128) == KF.class_of(33, 128, CHUNK) == 8
    assert op.columns() == ("pos", "slot", "ctl", "anc"), op.columns()
    col = op.column("anc")
    assert col.width == KF.ANC and col.rows_only and col.key() == S.STANDARD["anc"]().key(), col.key()
    assert op.column("ctl") is None and op.column("lat_ctl") is None
    core = op.bind("block")[0].subs[0]
    assert core.launches == ("norm", "rot", "index_copy", "mm", "split", "combine", "mm", "sigmoid_mul"), core.launches
    assert core.scalars.get("paths") == "anc", core.scalars
    old, _ = MF.layer(0, 0, MF.HOST)
    assert not hasattr(old, "ctx_class") and not old.split and old.columns() == ("pos", "slot", "lat_ctl", "lat_sel")
    oc = old.bind("block")[0].subs[0]
    assert oc.launches == ("norm", "rot", "index_copy", "mm", "rows", "mm", "sigmoid_mul") and "paths" not in oc.scalars
    for bad, why in ((dict(group=HOST, list_keys=8), "list_keys"),
                     (dict(group=types.SimpleNamespace(**{k: v for k, v in vars(HOST).items() if k != "class_of"}),
                           list_keys=0), "class_of")):
        try:
            MF.layer(0, 0, **bad)
        except ValueError as err:
            assert why in str(err), str(err)
        else:
            raise AssertionError(f"a split group with {why} wrong was taken")
    # the runtime's parts carry the class, and the graph key moves with it
    rt = Runtime(_model(), "cpu", MF.MAX_LEN)
    assert [o.cls_key for o in rt.classed] == ["mla", "mla"]
    st = rt.new_state(MF.MAX_LEN)
    keys = []
    for L in (20, 40):
        st.length = L
        p = rt.stage(st, [1, 2, 3], [-1, 0, 1])
        assert p.cls == {"mla": KF.class_of(L + 3, MF.MAX_LEN, CHUNK)}, p.cls
        assert p.d["ctl"].tolist() == [[L + 1, L], [L + 2, L], [L + 3, L]] and p.d["anc"][2, :3].tolist() == \
            [L, L + 1, L + 2]
        keys.append(GR.key(rt.plans["block"], [p], False))
    assert keys[0] != keys[1] and keys[0][3] == (( ("mla", 4),),) and keys[1][3] == ((("mla", 8),),), keys
    d_split = Runtime(_model(), "cpu", MF.MAX_LEN).plan_digest("block")
    d_rows = Runtime(MF.model(MF.HOST), "cpu", MF.MAX_LEN).plan_digest("block")
    assert d_split != d_rows
    return f"classes {[k[3] for k in keys]}; digests split {d_split[:12]} / rows {d_rows[:12]}"


# ------------------------------------------------------------------ 5
def test_the_arithmetic_is_gated_latent_attention():
    T = 9
    out = []
    for form in (0, 1):
        op, cfg = MF.layer(form, form, HOST, list_keys=0)
        x = MF._r(torch.Generator().manual_seed(40 + form), T, MF.HID, scale=1.0)
        cols = S.columns([op])
        rb = S.row_buffers(cols, T, "cpu", MF.VOCAB, MF.HID, torch.bfloat16)
        S.stage(rb, cols, S.walk(list(range(T)), MF._chain(T), 0))
        st = GenericState([op.state(64)], 64, "cpu")
        y = op.bind("block")[0](Ctx("block", [Part(st, rb["d"], rb, T, slice(0, T))]), x)
        want = MF._transcribed(cfg, x, torch.arange(T))
        err = ((y.float() - want).norm() / want.norm()).item()
        assert y.dtype == torch.bfloat16 and err < 2e-2, (form, err)
        out.append(f"form {form}: relative error {err:.1e}")
    return "; ".join(out)


# ------------------------------------------------------------------ 6
def test_the_kernels_in_the_interpreter():
    G = _kernels()
    # a feed of 30: the blocks (to 42 keys) and the prompts cross the kernel's chunk of 32
    got = _twins(G, [(7 * i + 3) % MF.VOCAB for i in range(30)])
    return got + "; " + _self_check(G, feeds=("decode",))


# ------------------------------------------------------------------ 7
def test_the_query_tiled_prompt_program_through_the_op():
    tiled = _host(tile=3)
    assert tiled.chunk_launch == "split_q3" and not hasattr(HOST, "chunk_launch")
    op, _ = MF.layer(0, 0, tiled, list_keys=0)
    want = {"chunk": "split_q3", "block": "split", "row": "split"}
    for regime, name in want.items():
        core = op.bind(regime)[0].subs[0]
        assert core.launches == ("norm", "rot", "index_copy", "mm", name, "combine", "mm", "sigmoid_mul"), \
            (regime, core.launches)
    base, _ = MF.layer(0, 0, HOST, list_keys=0)
    assert base.bind("chunk")[0].subs[0].launches[4] == "split"
    a, b = Runtime(_model(tiled), "cpu", MF.MAX_LEN), Runtime(_model(), "cpu", MF.MAX_LEN)
    assert a.plan_digest("chunk") != b.plan_digest("chunk")
    assert a.plan_digest("row") == b.plan_digest("row") and a.plan_digest("block") == b.plan_digest("block")
    return "launches " + str(want) + "; only the prompt plan's digest moves; " + _twins(tiled)


# ------------------------------------------------------------------ 8
def test_the_kernels_tiled_in_the_interpreter():
    G = _kernels(tile=3)
    return _twins(G, [(7 * i + 3) % MF.VOCAB for i in range(30)])


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
