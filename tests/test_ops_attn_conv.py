"""ENG-498 (R27): `attn.gqa` and `mix.conv` as LFM2.5's description builds them, on its tiny model on the CPU (the row
kernels in the Triton interpreter), held to its engine.

  1  attention, rows: a chain block's rows are the one-row calls' rows at their positions (the block writes its K and
     V rows past the length; each one-row call writes its own), on a prompt's state
  2  attention, a prompt chunk: the engine's `_attn_chunk` bit for bit, and the K and V rows it leaves
  3  two lanes in one call: each lane's rows are its lone call's (the projections once over both lanes' rows, the core
     a lane at a time on its own caches)
  4  conv, rows: a chain block (the state kept) equals one-row calls that shift the state
  5  conv, a prompt chunk: the engine's prompt lines bit for bit (the chunk's window sources from the block's tree walk
     equal the engine's own), and the state they leave
  6  the state each declares: the cache state's names, shapes and token axes

Run: python tests/test_ops_attn_conv.py
"""

from __future__ import annotations

import copy
import os
import sys
import unittest

os.environ.setdefault("TRITON_INTERPRET", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from families.lanes import Ctx, Named, Part, lfm_part  # noqa: E402

PROMPT = torch.tensor([5, 9, 3, 17, 22, 3, 40, 41, 12, 7, 63, 2, 30, 88])


def _skip():
    try:
        import triton  # noqa: F401
    except ImportError:
        raise unittest.SkipTest("no Triton (LFM2.5's row kernels run in its interpreter here)")
    return None


def _tiny():
    from engine.models.lfm2_moe.describe import Parts
    from tests.test_lfm2_moe_engine import tiny
    cfg, eng, _ = tiny()
    return cfg, eng, Parts(cfg, eng.W, eng.experts, device="cpu", max_len=eng.max_len)


def _state(eng, prompt=PROMPT):
    st = eng.new_state(128)
    eng.prefill(prompt, st)
    return st


def _n(M, H, seed=0):
    g = torch.Generator().manual_seed(1000 * seed + M)
    return torch.randn(M, H, generator=g).to(torch.bfloat16)


def _same(a, b, what):
    assert a.dtype == b.dtype and a.shape == b.shape, (what, a.dtype, b.dtype, a.shape, b.shape)
    assert torch.equal(a, b), (what, (a.float() - b.float()).abs().max().item())


def _chain(M):
    return list(range(-1, M - 1))


def _lone_rows(eng, st, step, n, toks, write):
    """Each row of `n` as one decode-step call at the state's length, the length moved after each."""
    L, out = st.length, []
    for i in range(n.shape[0]):
        st.length = L + i
        eng.stage(toks[i], st)
        out.append(step(Ctx("row", [lfm_part(eng, st, 1)], write=write), n[i:i + 1]))
    st.length = L
    return torch.cat(out)


def test_attention_block_rows_are_one_row_calls():
    if _skip():
        return _skip()
    cfg, eng, P = _tiny()
    li = cfg.attention_layers[0]
    op = P.attention(li)
    blk, row = op.bind("block", "cpu")[0], op.bind("row", "cpu")[0]
    for M in (2, 6, 17):
        a = _state(eng)
        b = copy.deepcopy(a)
        toks = [7 + i for i in range(M)]
        n = _n(M, cfg.hidden_size)
        eng.stage_rows(toks, _chain(M), a)
        got = blk(Ctx("block", [lfm_part(eng, a, M)]), n)
        _same(got, _lone_rows(eng, b, row, n, toks, False), f"M={M}")
        L = a.length
        _same(a.k[li][:, :L + M], b.k[li][:, :L + M], f"K rows M={M}")
    return "chains of 2, 6 and 17 rows equal their one-row calls"


def test_attention_chunk_is_the_engines():
    if _skip():
        return _skip()
    cfg, eng, P = _tiny()
    li = cfg.attention_layers[-1]
    chunk = P.attention(li).bind("chunk", "cpu")[0]
    for T in (1, 5, 33):
        a = _state(eng)
        b = copy.deepcopy(a)
        L = a.length
        pos = torch.arange(L, L + T)
        n = _n(T, cfg.hidden_size, 1)
        want = eng._attn_chunk(n, li, a, pos)
        got = chunk(Ctx("chunk", [Part(Named(b), {"pos": pos}, {}, T, slice(0, T))]), n)
        _same(got, want, f"T={T}")
        _same(b.k[li][:, :L + T], a.k[li][:, :L + T], f"K rows T={T}")
        _same(b.v[li][:, :L + T], a.v[li][:, :L + T], f"V rows T={T}")


def test_two_lanes_in_one_call_are_each_lanes_own():
    if _skip():
        return _skip()
    cfg, eng, P = _tiny()
    li = cfg.attention_layers[0]
    blk = P.attention(li).bind("block", "cpu")[0]
    a, b = _state(eng), _state(eng, PROMPT[:9])
    a2, b2 = copy.deepcopy(a), copy.deepcopy(b)
    na, nb = _n(4, cfg.hidden_size, 2), _n(3, cfg.hidden_size, 3)
    eng.stage_rows([7, 19, 23, 44], [-1, 0, 1, 1], a, key=("joint", 0, 4))
    eng.stage_rows([5, 6, 7], _chain(3), b, key=("joint", 1, 3))
    pa, pb = lfm_part(eng, a, 4, ("joint", 0, 4), slice(0, 4)), lfm_part(eng, b, 3, ("joint", 1, 3), slice(4, 7))
    both = blk(Ctx("block", [pa, pb]), torch.cat([na, nb]))
    eng.stage_rows([7, 19, 23, 44], [-1, 0, 1, 1], a2)
    alone_a = blk(Ctx("block", [lfm_part(eng, a2, 4)]), na)
    eng.stage_rows([5, 6, 7], _chain(3), b2)
    alone_b = blk(Ctx("block", [lfm_part(eng, b2, 3)]), nb)
    _same(both[:4], alone_a, "lane 0")
    _same(both[4:], alone_b, "lane 1")


def test_conv_block_rows_are_one_row_calls():
    if _skip():
        return _skip()
    cfg, eng, P = _tiny()
    li = cfg.conv_layers[1]
    op = P.conv(li)
    blk, row = op.bind("block", "cpu")[0], op.bind("row", "cpu")[0]
    for M in (2, 5, 12):
        a = _state(eng)
        b = copy.deepcopy(a)
        conv0 = a.conv[li].clone()
        toks = [9 + i for i in range(M)]
        n = _n(M, cfg.hidden_size, 4)
        eng.stage_rows(toks, _chain(M), a)
        got = blk(Ctx("block", [lfm_part(eng, a, M)]), n)
        assert torch.equal(a.conv[li], conv0), "a block keeps the state"
        _same(got, _lone_rows(eng, b, row, n, toks, True), f"M={M}")
    return "chains of 2, 5 and 12 rows equal decode-step calls"


def test_conv_chunk_is_the_engines_prompt_lines():
    if _skip():
        return _skip()
    from engine.models.lfm2_moe import kernels as K
    cfg, eng, P = _tiny()
    li, S, H = cfg.conv_layers[0], cfg.conv_state_len, cfg.hidden_size
    op = P.conv(li)
    chunk = op.bind("chunk", "cpu")[0]
    p = f"layers.{li}."
    for T in (1, 4, 40):
        a = _state(eng)
        b = copy.deepcopy(a)
        n = _n(T, H, 5)
        i = torch.arange(T)[:, None]
        dist = torch.arange(S, 0, -1)[None, :]
        csrc = torch.where(i - dist >= 0, i - dist, -1 - (S - (dist - i))).to(torch.int32).contiguous()
        walk = torch.tensor(op.window_src(_chain(T)), dtype=torch.int32)
        _same(walk, csrc, f"window sources T={T}")
        bx = torch.empty(T, H, dtype=torch.bfloat16)
        y = K.conv_rows(eng.lin(n, eng.W[p + "conv.in_proj.weight"]), a.conv[li], eng._wc[li], csrc, bx)
        a.conv[li].copy_(torch.cat([a.conv[li], bx], 0)[-S:])
        want = eng.lin(y, eng.W[p + "conv.out_proj.weight"])
        got = chunk(Ctx("chunk", [Part(Named(b), {"csrc": walk}, {}, T, slice(0, T))]), n)
        _same(got, want, f"T={T}")
        _same(b.conv[li], a.conv[li], f"state T={T}")


def test_the_declared_state():
    if _skip():
        return _skip()
    from engine.methods.ops.base import ROWS
    from engine.models.lfm2_moe.serving import Lfm2CacheState
    import types
    cfg, eng, P = _tiny()
    la, lc = cfg.attention_layers[0], cfg.conv_layers[0]
    da, dc = P.attention(la).state(128), P.conv(lc).state(128)
    assert [v.name for v in da.views] == [f"k.{la}", f"v.{la}"] and da.views[0].axis == 1
    assert da.views[0].sized(128) == (cfg.num_key_value_heads, 128, cfg.head_dim)
    assert [s.name for s in dc.sections] == [f"conv.{lc}"] and dc.sections[0].shape == (cfg.conv_state_len, cfg.hidden_size)
    assert dc.scratch == ((f"bx.{lc}", (ROWS, cfg.hidden_size), torch.bfloat16),)
    cs = Lfm2CacheState(types.SimpleNamespace(st=_state(eng)))
    names = set(cs.sections()) | {n for n, _, _ in cs.views()}
    assert {f"k.{la}", f"v.{la}", f"conv.{lc}"} <= names, names


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
