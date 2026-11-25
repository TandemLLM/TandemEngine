"""ENG-605 (WP12, window 1): LingSante's device kernel group (engine/models/lingsante/describe.py KERNELS) on a CUDA
device, over a 4-layer random model at the release's head shapes (`DEV_CFG`: tests/test_lingsante_describe.py's
TINY with 128-wide KDA heads and the release's latent, which the device kernels take; the tiny suite model's 32-wide
heads they do not). Projections plain bf16 (the device: Hy4-flash's `gemv`), the experts a random 4-bit EXL3 bank
(tests/test_k_moe_clamp.py's builder) and, for the host, its dequantised matrices.

  self-check   engine/methods/passes/selfcheck.py on the device model with graphs, to the bit
  P3           the device against the host's bf16 description: a prompt and 32 teacher-forced decode steps, each row's
               logits within RULES (written before the first run, ling3-serve/wp12/rules.md)
  E0           every bf16 gate value with the device's expf: the gate limit is the clamp after the activation
  K1 .. K8     design point 12.2 (parked rows in captures): the fold eager; a decode capture and a verify capture with
               rows parked; the device counts; the capture's loss with b3c4869c's `saved` (K5); drafted rounds equal
               plain with graphs; a prompt pass after a parked commit; one verify graph a row-buffer key
               (round 4 R4-Cpp-2: K2 records the context class of its two decode steps, the second a replay in one
               class and exactly one more capture across two; K8 groups the verify graphs by the class too where the
               description's KDA records are fixed, COMMIT_GRAPH, and leaves it out where they are bound by
               reference, where a red means the description may not serve)
  K9           the captured commit (ENG-607 round 4 D1, describe.py COMMIT_GRAPH): on a description with the commit
               captured, whatever LINGSANTE_TEST_COMMIT_GRAPH says: each commit's state (sections, held rows and
               counts, latent rows) the eager commit's twin, captured and replayed; a commit replayed after an
               eager verify of its key; drafted rounds equal plain with every commit captured; and its mutation
               (K9m: the records by the pass's own tensors, as with the knob off) is caught. The captures counted by
               kind, each exactly (R4-Cppp-2: a verify across a context class exactly one more, a commit replay none);
               K9n: every commit graph forgotten before the replays is caught by the commit count alone
  K10          design point 12.2's K8 follow-up, live with MLA "split" (a context class a verify graph): one state, two
               verify graphs on one row-buffer key (a short prompt's class, then a long one's), the older replayed and
               committed: its state and the next step the eager twin's. Run on the env's description (the knob as
               set: off, the commit reads the records the last capture bound) and on K9's (captured). Needs
               LINGSANTE_TEST_MLA=split and LINGSANTE_TEST_ML of at least K10_LONG + 64
  K10s         K10's three sequences on a side key (the row-buffer key `Serving._key` gives a side lane, (lane, M)) on
               K9's description (the records fixed): the commit is not captured (Runtime.commit captures a block on its
               own key only) and runs eagerly on the scratch records; its state and the next step the eager twin's.
               The same needs as K10 (round 4 R4-Cpp-2)

Every K check is torch.equal on logits rows, sections and counts. Skipped without a CUDA device that builds
fn_kernels inline. Run: python tests/test_lingsante_device.py

The latent attention's kernel and the lengths from the environment (ENG-605 D3, round 4 window C): LINGSANTE_TEST_MLA
(describe.py MLA_KINDS; default describe.MLA), LINGSANTE_TEST_ML (max_len, default 512), LINGSANTE_TEST_PROMPT (the
prompt's tokens, default 24; past 512 keys with "split" only: "rows" reads a tree by a list of LIST_KEYS).
LINGSANTE_TEST_STORED (describe.py STORED_KINDS; default describe.STORED; round 4 P2): the product of a weight read as
stored; with "tile" a prompt of at least TILE_MIN_ROWS tokens reaches tools/k_gemv_tile.
LINGSANTE_TEST_SHARED (describe.py SHARED_KINDS; default describe.SHARED; round 4 D6): the shared expert's form; with
"bank" (or LINGSANTE_TEST_SHARED_EXL3=1 for the "dense" side of an A/B) each MoE layer's shared expert is a random
EXL3 expert at 6 bits on the device (the pack's form: the bank's expert E with "bank", fn_kernels.dense with "dense")
and its dequantised bf16 matrices on the host; otherwise plain bf16 as before.
LINGSANTE_TEST_MLA_TILE (describe.py MLA_TILES; unset: describe's default, MLA_TILE with "split", 0 with "rows";
round 4 P4, a tile with LINGSANTE_TEST_MLA=split only): a prompt chunk's latent attention on k_mla_full's query-tiled program, on the device and on the host (its
schedule's reference).
LINGSANTE_TEST_COMMIT_GRAPH ("1" or "0"; default describe.COMMIT_GRAPH; round 4 D1): the commit captured on the
description every other check runs (the self-check, K3 and K6 then capture their commits).
The kernels' programmatic dependent launch is the process's QWEN38_FN_PDL (engine/settings.py, default "1": on where the
device has it); `test_a_knobs` prints what the process runs with.
"""

from __future__ import annotations

import os
import sys
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import torch  # noqa: E402

from engine.methods.passes import graphs as G  # noqa: E402
from engine.methods.passes.runtime import Runtime  # noqa: E402
from engine.models.lingsante import describe as D  # noqa: E402
from engine.models.lingsante.config import config_from_dict  # noqa: E402
from test_lingsante_describe import TINY, release_tensors  # noqa: E402

DEV_CFG = {**TINY, "hidden_size": 256, "intermediate_size": 384, "moe_intermediate_size": 128,
           "moe_shared_expert_intermediate_size": 128, "num_attention_heads": 2, "num_key_value_heads": 2,
           "head_dim": 128, "kv_lora_rank": 512, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128,
           "rotary_dim": 64, "vocab_size": 128}
MLA = os.environ.get("LINGSANTE_TEST_MLA", D.MLA)
STORED = os.environ.get("LINGSANTE_TEST_STORED", D.STORED)
SHARED = os.environ.get("LINGSANTE_TEST_SHARED", D.SHARED)
MLA_TILE = int(os.environ["LINGSANTE_TEST_MLA_TILE"]) if os.environ.get("LINGSANTE_TEST_MLA_TILE") else None
SHARED_EXL3 = SHARED == "bank" or os.environ.get("LINGSANTE_TEST_SHARED_EXL3") == "1"
COMMIT = (os.environ["LINGSANTE_TEST_COMMIT_GRAPH"] == "1") if os.environ.get("LINGSANTE_TEST_COMMIT_GRAPH") else \
    D.COMMIT_GRAPH
ML = int(os.environ.get("LINGSANTE_TEST_ML", "512"))
PROMPT_N = int(os.environ.get("LINGSANTE_TEST_PROMPT", "24"))
STEPS = 32
#: written before the first device run (ling3-serve/wp12/rules.md)
RULES = {"p3_worst": 5e-2, "p3_median": 1e-2, "p3_state": 5e-2}
#: K10's long prompt: past 4 x 512 keys, the split kernel's second class (tools/k_mla_full `classes`)
K10_LONG = 2100
#: K6's path lengths (the longest a block holds is BLOCK_ROWS); a decode step where 0
K6_PATHS = [1, 32, 3, 0, 5, 8, 2, 16, 1, 0, 4, 7, 32, 1, 2, 3, 6, 9, 12, 0, 1, 5, 2]


def _need():
    if not torch.cuda.is_available():
        raise unittest.SkipTest("no CUDA device (ENG-605 runs this on the box)")
    from tools import gpu as _gpu
    if not _gpu.profile(torch.device("cuda")).inline("fn_kernels"):
        raise unittest.SkipTest("this device does not build fn_kernels inline")


def _bank(dev, H, I, E, kb=4, seed=0):
    from tools import fn_kernels as FK
    g = torch.Generator().manual_seed(seed)

    def proj(kin, n):
        t = torch.randint(-32768, 32767, (kin // 16, n // 16, 16 * kb), generator=g, dtype=torch.int16)
        return (t.contiguous().to(dev), (torch.randn(kin, generator=g) * 0.1).half().to(dev),
                (torch.randn(n, generator=g) * 0.1).half().to(dev))
    return FK.MoEBank([(proj(H, I), proj(H, I), proj(I, H)) for _ in range(E)], dev)


def _plain_bank(bank, E):
    """The bank's experts dequantised, as the host's `pairs` reads them (w13 [E, 2I, H] gate rows first, w2 [E, H, I])."""
    w13 = torch.stack([torch.cat([bank.block(e, 0).dequant(), bank.block(e, 1).dequant()]) for e in range(E)])
    w2 = torch.stack([bank.block(e, 2).dequant() for e in range(E)])
    return types.SimpleNamespace(w13=w13.to(torch.bfloat16).cpu(), w2=w2.to(torch.bfloat16).cpu(), E=E)


_M: dict = {}


def models():
    """(cfg, host runtime, device runtime), made once."""
    if not _M:
        cfg = config_from_dict(DEV_CFG)
        from engine.methods.serving.loader import Loaded
        rel = D.host_loaded(cfg, release_tensors(cfg, 7, 1.0))
        dev = torch.device("cuda")
        banks = {li: _bank(dev, cfg.hidden_size, cfg.moe_intermediate_size, cfg.num_experts, seed=li)
                 for li in rel.experts}
        hw, dw = dict(rel.W), {k: v.to(dev) for k, v in rel.W.items()}
        if SHARED_EXL3:
            for li in rel.experts:
                one = _bank(dev, cfg.hidden_size, cfg.moe_intermediate_size, 1, kb=6, seed=1000 + li)
                s = f"layers.{li}.mlp.shared_experts."
                for j, w in enumerate(("gate_proj", "up_proj", "down_proj")):
                    dw[s + w + ".weight"] = one.block(0, j)
                    hw[s + w + ".weight"] = one.block(0, j).dequant().to(torch.bfloat16).cpu()
        host = Loaded(idx=None, W=hw, cuts={}, experts={li: _plain_bank(b, cfg.num_experts) for li, b in banks.items()})
        dl = Loaded(idx=None, W=dw, cuts={}, experts=banks)
        _M.update(cfg=cfg, dl=dl,
                  host=Runtime(D.describe(cfg, host, "cpu", ML, mla=MLA, shared=SHARED, mla_tile=MLA_TILE,
                                          commit_graph=COMMIT), "cpu", ML),
                  dev=Runtime(D.describe(cfg, dl, "cuda", ML, mla=MLA, stored=STORED, shared=SHARED,
                                         mla_tile=MLA_TILE, commit_graph=COMMIT), "cuda", ML))
    return _M["cfg"], _M["host"], _M["dev"]


def captured():
    """The device description with the commit captured (K9), on the same weights, made once."""
    if "cap" not in _M:
        cfg, _, _ = models()
        _M["cap"] = Runtime(D.describe(cfg, _M["dl"], "cuda", ML, mla=MLA, stored=STORED, shared=SHARED,
                                       mla_tile=MLA_TILE, commit_graph=True), "cuda", ML)
    return _M["cap"]


def _tokens(n, seed=11):
    return torch.randint(0, DEV_CFG["vocab_size"], (n,), generator=torch.Generator().manual_seed(seed)).tolist()


T = _tokens(PROMPT_N + 400)
PROMPT, REST = T[:PROMPT_N], T[PROMPT_N:]


def _secs(st) -> dict:
    return {k: t.clone() for k, t in st.sections().items()}


def _kda(cfg) -> list:
    return [li for li in range(cfg.num_hidden_layers) if not cfg.is_mla(li)]


def counts(rt, st) -> tuple:
    cfg = _M["cfg"]
    return st.parked, [int(st[f"gdn.park.n.{li}"][0]) for li in _kda(cfg)]


_PLAIN: dict = {}


def plain(n: int = 260):
    """The device's plain decode of REST after PROMPT: each step's logits row, the sections after j steps."""
    if not _PLAIN:
        _, _, rt = models()
        st = rt.new_state(ML)
        rt.prompt(st, PROMPT, head="none")
        rows, secs = [], [_secs(st)]
        for t in REST[:n]:
            rows.append(rt.decode(t, st)["logits"][0].clone())
            st.length += 1
            secs.append(_secs(st))
        _PLAIN.update(rows=rows, secs=secs)
    return _PLAIN["rows"], _PLAIN["secs"]


def fresh(rt):
    st = rt.new_state(ML)
    rt.prompt(st, PROMPT, head="none")
    return st


def _diff_secs(a: dict, b: dict) -> list:
    return [k for k in a if not torch.equal(a[k], b[k])]


def _chain(n):
    return [-1] + list(range(n - 1))


def _at(st) -> int:
    return st.length - PROMPT_N


def _verify_commit(rt, st, n, w=None, graphs=None, wrong=0):
    """A chain of w rows from the state's position (its last `wrong` tokens not the plain ones), its first n kept."""
    a = _at(st)
    w = w or n
    toks = REST[a:a + w]
    if wrong:
        toks = toks[:w - wrong] + [(t + 1) % DEV_CFG["vocab_size"] for t in toks[w - wrong:]]
    rb = rt.verify(toks, _chain(w), st, graphs=graphs)
    got = rb["logits"][:w].clone()
    rt.commit(st, list(range(n)), graphs=graphs)
    return got, a


def _check(cond, what):
    assert cond, what


def _cls(rt, st, M: int) -> tuple:
    """The context classes an M-row call stages at the state's length (Runtime.stage's), as the graph key holds them."""
    return tuple(sorted((op.cls_key, op.ctx_class(st.length + M, st.cap)) for op in rt.classed))


# ------------------------------------------------------------------ the knobs the process runs with
def test_a_knobs():
    _need()
    from engine.settings import SETTINGS
    from tools import gpu as _gpu
    pdl = SETTINGS.get("FN_PDL")
    eff = pdl == "1" and _gpu.profile(torch.device("cuda")).pdl()
    msg = (f"MLA {MLA}, STORED {STORED}, SHARED {SHARED}{' (EXL3)' if SHARED_EXL3 else ''}, MLA_TILE {MLA_TILE}, "
           f"COMMIT_GRAPH {COMMIT}, ML {ML}, PROMPT {PROMPT_N}; QWEN38_FN_PDL {pdl!r} "
           f"({'set' if SETTINGS.is_set('FN_PDL') else 'default'}), PDL {'on' if eff else 'off'}")
    print("    knobs", msg)
    return msg


# ------------------------------------------------------------------ the self-check
def test_the_self_check_with_graphs():
    _need()
    from engine.methods.passes.selfcheck import self_check
    _, _, rt = models()
    gc = G.GraphCache()
    res = self_check(rt, PROMPT, graphs=gc, log=lambda *a: None)
    gc.drop()
    assert res["ok"], res.get("first_diff")
    return f"ok: {res['rows']} rows, cases {sorted(res['cases'])}; {gc.captures} captures"


# ------------------------------------------------------------------ P3
def test_p3_against_the_host():
    _need()
    cfg, host, dev = models()
    out = {}
    for name, rt in (("host", host), ("dev", dev)):
        st = rt.new_state(ML)
        lg = [rt.prompt(st, PROMPT, head="last").reshape(-1).float().cpu().clone()]
        for t in REST[:STEPS]:
            lg.append(rt.decode(t, st)["logits"][0].float().cpu().clone())     # the row buffer is reused
            st.length += 1
        out[name] = (torch.stack(lg), {k: v.float().cpu() for k, v in st.sections().items()})
    (hl, hs), (dl, ds) = out["host"], out["dev"]
    rel = ((dl - hl).norm(dim=-1) / hl.norm(dim=-1)).tolist()
    srel = max(((ds[k] - hs[k]).norm() / hs[k].norm().clamp_min(1e-30)).item() for k in hs if k.startswith("gdn.S."))
    agree = int((dl.argmax(-1) == hl.argmax(-1)).sum())
    srt = sorted(rel)
    med = srt[len(srt) // 2]
    msg = (f"{len(rel)} rows: worst rel {max(rel):.2e}, median {med:.2e}; KDA state worst rel {srel:.2e}; "
           f"argmax {agree}/{len(rel)}")
    print("    P3", msg)
    assert max(rel) <= RULES["p3_worst"] and med <= RULES["p3_median"] and srel <= RULES["p3_state"], msg
    return msg


# ------------------------------------------------------------------ E0
def test_e0_on_the_device():
    _need()
    allv = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).cuda()
    vals = allv[torch.isfinite(allv.float())]
    bad = {}
    for L, gs in D.GATE_LIMITS.items():
        g = vals.float()

        def silu(x):
            return (x / (1.0 + torch.exp(-x))).to(torch.bfloat16).float()
        lhs = silu(g.clamp(max=gs))
        rhs = silu(g).clamp(max=L)
        ok = (lhs == rhs) | (lhs.isnan() & rhs.isnan())
        bad[L] = int((~ok).sum())
    assert not any(bad.values()), bad
    return f"{vals.numel()} bf16 gate values x {len(bad)} limits on the device's expf: 0 mismatches"


# ------------------------------------------------------------------ K1, K4
def test_k1_k4_the_fold_eager():
    _need()
    cfg, _, rt = models()
    rows, secs = plain()
    for n in (1, 32):
        w = min(n + 2, 32)
        for form in ("decode", "verify", "flush"):
            st = fresh(rt)
            got, a = _verify_commit(rt, st, n, w)
            _check(all(torch.equal(got[j], rows[a + j]) for j in range(w)), f"n={n}: the chain's rows")
            _check(counts(rt, st) == (n, [n] * len(_kda(cfg))), f"n={n}: counts after the commit {counts(rt, st)}")
            if form == "decode":
                r = rt.decode(REST[n], st)["logits"][0]
                st.length += 1
                _check(torch.equal(r, rows[n]), f"n={n}: the decode row after the parked commit")
                _check(not _diff_secs(_secs(st), secs[n + 1]), f"n={n}: sections after the decode")
            elif form == "verify":
                rb = rt.verify(REST[n:n + 3], _chain(3), st)
                _check(all(torch.equal(rb["logits"][j], rows[n + j]) for j in range(3)), f"n={n}: verify rows")
            else:
                rt.flush(st)
                _check(not _diff_secs(_secs(st), secs[n]), f"n={n}: sections after flush "
                                                           f"{_diff_secs(_secs(st), secs[n])[:3]}")
            _check(counts(rt, st) == (0, [0] * len(_kda(cfg))), f"n={n} {form}: counts after {counts(rt, st)}")
    return "n 1 and 32: decode, verify and flush after a parked commit are plain decode's bits; counts n, then 0"


# ------------------------------------------------------------------ K2, K5
def _k2(saved=None, info=None):
    cfg, _, rt = models()
    rows, secs = plain()
    gc = G.GraphCache()
    real = G.saved
    if saved is not None:
        G.saved = saved
    bad = []
    try:
        st = fresh(rt)
        _verify_commit(rt, st, 5, 7)
        c0 = gc.captures
        cls1 = _cls(rt, st, 1)
        r = rt.decode(REST[5], st, graphs=gc)["logits"][0].clone()
        st.length += 1
        if gc.captures != c0 + 1:
            bad.append(f"captures {c0} -> {gc.captures}")
        if not torch.equal(r, rows[5]):
            bad.append("row 1")
        if counts(rt, st) != (0, [0] * len(_kda(cfg))):
            bad.append(f"counts {counts(rt, st)}")
        rt.flush(st)
        if _diff_secs(_secs(st), secs[6]):
            bad.append("sections 1")
        _verify_commit(rt, st, 3, 4)
        c1 = gc.captures
        cls2 = _cls(rt, st, 1)
        r = rt.decode(REST[9], st, graphs=gc)["logits"][0].clone()
        st.length += 1
        # one class: a replay, no second capture; two classes (the class is in the graph key): exactly one more
        more = 0 if cls2 == cls1 else 1
        if info is not None:
            info.update(classes=(cls1, cls2), captures=gc.captures - c1, wanted=more)
        if gc.captures != c1 + more:
            bad.append(f"a second capture ({c1} -> {gc.captures})" if not more else
                       f"captures {c1} -> {gc.captures} across classes {cls1} -> {cls2}: exactly one more wanted")
        if not torch.equal(r, rows[9]):
            bad.append("row 2 (replay)" if not more else "row 2 (the second class's capture)")
        rt.flush(st)
        if _diff_secs(_secs(st), secs[10]):
            bad.append("sections 2")
    finally:
        G.saved = real
        gc.drop()
    return bad


def test_k2_a_decode_capture_with_rows_parked():
    _need()
    info: dict = {}
    bad = _k2(info=info)
    cls1, cls2 = info.get("classes", ((), ()))
    k2 = (f"classes {cls1} then {cls2}: {info.get('captures')} more capture(s), {info.get('wanted')} wanted"
          if info else "not reached")
    print("    K2", k2)
    assert not bad, bad
    second = "replayed with 3" if cls1 == cls2 else "captured again in the next class with 3"
    return f"captured once with 5 rows parked, {second}: rows and settled sections plain; {k2}"


def test_k5_sections_only_is_caught():
    _need()
    from test_graphs_held import saved_sections_only
    bad = _k2(saved_sections_only)
    assert bad, "b3c4869c's saved() passed K2"
    return f"b3c4869c's saved(): {bad}"


# ------------------------------------------------------------------ K3
def test_k3_a_verify_capture_with_rows_parked():
    _need()
    cfg, _, rt = models()
    rows, secs = plain()
    gc = G.GraphCache()
    try:
        st = fresh(rt)
        _verify_commit(rt, st, 4, 6)
        c0 = gc.captures
        rb = rt.verify(REST[4:4 + 11], _chain(11), st, graphs=gc)
        _check(gc.captures == c0 + 1, f"captures {c0} -> {gc.captures}")
        _check(all(torch.equal(rb["logits"][j], rows[4 + j]) for j in range(11)), "the captured verify's rows")
        _check(counts(rt, st) == (0, [0] * len(_kda(cfg))), f"counts {counts(rt, st)}")
        rt.commit(st, list(range(7)), graphs=gc)
        rt.flush(st)
        _check(not _diff_secs(_secs(st), secs[11]), "sections after commit and settle")
    finally:
        gc.drop()
    return "a verify of width 11 captured with 4 rows parked: rows plain; committed 7, settled: plain sections"


# ------------------------------------------------------------------ K6, K8
def test_k6_k8_drafted_equals_plain_with_graphs():
    _need()
    cfg, _, rt = models()
    rows, secs = plain()
    gc = G.GraphCache()
    try:
        st = fresh(rt)
        n_rounds = 0
        # trees first: a non-chain block reads its latents by a list of at most list_keys (LIST_KEYS, attn.mla's full
        # kind); a side leaf before the branch (path 0, 1, 2), and a moved path (0, 2, 3)
        a = _at(st)
        x = (REST[a + 1] + 1) % DEV_CFG["vocab_size"]
        rb = rt.verify([REST[a], REST[a + 1], REST[a + 2], x], [-1, 0, 1, 0], st, graphs=gc)
        _check(all(torch.equal(rb["logits"][j], rows[a + j]) for j in range(3)), "tree 1 rows")
        rt.commit(st, [0, 1, 2], graphs=gc)
        a = _at(st)
        x = (REST[a + 1] + 1) % DEV_CFG["vocab_size"]
        rb = rt.verify([REST[a], x, REST[a + 1], REST[a + 2]], [-1, 0, 0, 2], st, graphs=gc)
        got = [rb["logits"][j].clone() for j in (0, 2, 3)]
        _check(all(torch.equal(got[j], rows[a + j]) for j in range(3)), "tree 2 rows")
        rt.commit(st, [0, 2, 3], graphs=gc)
        n_rounds += 2
        for i, n in enumerate(K6_PATHS):
            a = _at(st)
            if n == 0:
                r = rt.decode(REST[a], st, graphs=gc)["logits"][0]
                st.length += 1
                _check(torch.equal(r, rows[a]), f"round {i}: decode row at {a}")
            else:
                w = min(32, n + (i % 3))
                got, _ = _verify_commit(rt, st, n, w, graphs=gc, wrong=w - n)
                _check(all(torch.equal(got[j], rows[a + j]) for j in range(n)), f"round {i}: path {n} of {w}")
            n_rounds += 1
        rt.flush(st)
        end = _at(st)
        _check(not _diff_secs(_secs(st), secs[end]), f"settled sections at {end}: {_diff_secs(_secs(st), secs[end])[:3]}")
        # K8: one verify graph a row-buffer key; with KDA's records fixed (the commit's scratch, COMMIT_GRAPH) one a key
        # and context class (a replay reads no record a Python run bound); bound by reference, the class left out (a
        # red: two passes on one key, and that description may not serve, describe.py `check_served`)
        fixed = bool(rt.parkers) and all(op.commit_graph for op in rt.parkers)
        by: dict = {}
        for k in gc.graphs:
            if not k[5]:
                by.setdefault((k[1], k[4], k[6]) + ((k[3],) if fixed else ()), []).append(k)
        two = {kk: v for kk, v in by.items() if len(v) > 1}
        form = "records fixed: by key and class" if fixed else "records by reference: by key, the class left out"
        k8 = (f"one verify graph a row-buffer key ({form})" if not two else
              f"two graphs on a row-buffer key ({form}): {two}")
        print("    K8", k8)
        assert not two, k8
    finally:
        gc.drop()
    return f"{n_rounds} rounds, end {end}: every kept row and the settled sections plain; {gc.captures} captures; {k8}"


# ------------------------------------------------------------------ K7
def test_k7_a_prompt_pass_after_a_parked_commit():
    _need()
    cfg, _, rt = models()
    rows, secs = plain()
    st = fresh(rt)
    _verify_commit(rt, st, 6, 8)
    k = 8
    lg = rt.prompt(st, REST[6:6 + k], head="all")
    _check(counts(rt, st) == (0, [0] * len(_kda(cfg))), f"counts {counts(rt, st)}")
    lg = lg.reshape(k, -1)
    _check(all(torch.equal(lg[j], rows[6 + j]) for j in range(k)), "the prompt pass's rows")
    _check(not _diff_secs(_secs(st), secs[6 + k]), f"sections {_diff_secs(_secs(st), secs[6 + k])[:3]}")
    return f"commit 6 parked, then a prompt pass of {k}: rows and sections are {k} decode steps'"


# ------------------------------------------------------------------ K9 (round 4 D1)
def _whole(st) -> dict:
    """Every tensor of the state: sections, held buffers (parked rows, counts), views (latents) whole."""
    out = {f"s:{k}": t.clone() for k, t in st.sections().items()}
    out.update({f"h:{k}": t.clone() for k, t in st.held().items()})
    out.update({f"v:{k}": t.clone() for k, t, _ in st.views()})
    return out


def _live(st) -> dict:
    """`_whole` with the views' rows below the length only (rows past it are never read; a reset leaves them)."""
    out = {k: v for k, v in _whole(st).items() if not k.startswith("v:")}
    out.update({f"v:{k}": t.narrow(ax, 0, st.length).clone() for k, t, ax in st.views()})
    return out


#: K9's commits: (tokens' offsets, parents, path); a chain kept whole, a prefix, one row, a tree's moved path
K9_COMMITS = [(list(range(7)), _chain(7), list(range(5))), (list(range(32)), _chain(32), list(range(32))),
              ([0, 1, 9], [-1, 0, 1], [0]), ([0, 9, 1, 2], [-1, 0, 0, 2], [0, 2, 3]),
              (list(range(6)), _chain(6), list(range(6)))]


def _k9_twins(rt, gc, eager_verify_first=False, forget_commits=False, info=None) -> list:
    """Two states of one history; each K9 commit after the same block, eagerly on one, through `gc` on the other
    (each shape twice: captured, then replayed at a later position). `eager_verify_first`: the captured side's block
    verified eagerly (the records written outside any graph) before its commit's replay. `forget_commits` (K9n):
    every commit graph forgotten before the replays. The captures are counted by kind, each exactly (R4-Cppp-2): the
    verify's (0 when eager or when its shape was captured in this context class, else exactly 1: a class is in a
    verify graph's key, `graphs.key`), the commit's (exactly 1 at its first run, 0 at its replay; no class in its key,
    Runtime.commit), and the commit graphs at the end (one a shape). Every count entry starts with "captures:".
    `info` takes the counts: verify and commit captures by rep, and rep 1's verify shapes in a new class."""
    cfg = _M["cfg"]
    a, b = fresh(rt), fresh(rt)
    bad, seen = [], set()
    n = {"verify": [0, 0], "commit": [0, 0], "new_class": 0}
    for rep in (0, 1):
        if rep and forget_commits:
            for k in [k for k in gc.graphs if k[0] == "commit"]:
                getattr(gc.graphs.pop(k), "reset", lambda: None)()
        for i, (offs, par, path) in enumerate(K9_COMMITS):
            at = _at(a)
            # offset 9 in a short block: a side token (the next one's successor), off the plain path
            toks = [(REST[at + 1] + 1) % DEV_CFG["vocab_size"] if o == 9 and len(offs) < 9 else REST[at + o]
                    for o in offs]
            rt.verify(toks, par, a)
            rt.commit(a, path)
            eager_v = bool(eager_verify_first and rep)
            vk = (i, _cls(rt, b, len(toks)))
            c0 = gc.captures
            rt.verify(toks, par, b, graphs=None if eager_v else gc)
            c1 = gc.captures
            rt.commit(b, path, graphs=gc)
            c2 = gc.captures
            want_v = 0 if (eager_v or vk in seen) else 1
            if not eager_v:
                n["new_class"] += int(bool(rep) and vk not in seen)
                seen.add(vk)
            n["verify"][rep] += c1 - c0
            n["commit"][rep] += c2 - c1
            if c1 - c0 != want_v:
                bad.append(f"captures: {rep}/{i}: the verify captured {c1 - c0}, {want_v} wanted (class {vk[1]})")
            if c2 - c1 != (0 if rep else 1):
                bad.append(f"captures: {rep}/{i}: " + ("a commit replay captured again" if rep else
                           "the commit's first run did not capture once") + f" ({c1} -> {c2})")
            d = _diff_secs(_whole(a), _whole(b))
            if d:
                bad.append(f"{rep}/{i} path {path} of {len(offs)}: {d[:4]}")
            if counts(rt, a) != counts(rt, b) or counts(rt, b) != (len(path), [len(path)] * len(_kda(cfg))):
                bad.append(f"{rep}/{i}: counts {counts(rt, a)} / {counts(rt, b)}")
            # the next round reads the parked rows in: a plain step on both, its rows equal
            ra = rt.decode(REST[_at(a)], a)["logits"][0].clone()
            a.length += 1
            rb_ = rt.decode(REST[_at(b)], b, graphs=gc)["logits"][0].clone()
            b.length += 1
            if not torch.equal(ra, rb_) or _diff_secs(_whole(a), _whole(b)):
                bad.append(f"{rep}/{i}: the step after the commit")
    keyed = [k for k in gc.graphs if k[0] == "commit"]
    if len(keyed) != len(K9_COMMITS):
        bad.append(f"captures: {len(keyed)} commit graphs, {len(K9_COMMITS)} wanted")
    if info is not None:
        info.update(n)
    return bad


def _k9_counts(n: dict) -> str:
    return (f"verify captures {n['verify'][0]} + {n['verify'][1]} ({n['new_class']} in a new class), "
            f"commit captures {n['commit'][0]} + {n['commit'][1]}")


def test_k9_the_captured_commit():
    _need()
    rt = captured()
    _check(rt.commit_graph, "the K9 description captures its commits")
    rows, secs = plain()
    out = []
    gc = G.GraphCache()
    try:
        cnt: dict = {}
        bad = _k9_twins(rt, gc, info=cnt)
        print("    K9a", _k9_counts(cnt))
        _check(not bad, f"K9a twins: {bad[:3]}")
        n_cg = sum(1 for k in gc.graphs if k[0] == "commit")
        out.append(f"K9a {len(K9_COMMITS)} commit shapes captured, replayed: state the eager twin's ({n_cg} commit "
                   f"graphs; {_k9_counts(cnt)})")
    finally:
        gc.drop()
    gc = G.GraphCache()
    try:
        cnt = {}
        bad = _k9_twins(rt, gc, eager_verify_first=True, info=cnt)
        print("    K9b", _k9_counts(cnt))
        _check(not bad, f"K9b eager verify, replayed commit: {bad[:3]}")
        out.append(f"K9b a replayed commit after an eager verify: the eager twin's ({_k9_counts(cnt)})")
    finally:
        gc.drop()
    # K9c: K6's rounds with every commit captured
    gc = G.GraphCache()
    try:
        st = fresh(rt)
        n_commit = 0
        for i, n in enumerate(K6_PATHS):
            a = _at(st)
            if n == 0:
                r = rt.decode(REST[a], st, graphs=gc)["logits"][0]
                st.length += 1
                _check(torch.equal(r, rows[a]), f"K9c round {i}: decode row at {a}")
            else:
                w = min(32, n + (i % 3))
                got, _ = _verify_commit(rt, st, n, w, graphs=gc, wrong=w - n)
                n_commit += 1
                _check(all(torch.equal(got[j], rows[a + j]) for j in range(n)), f"K9c round {i}: path {n} of {w}")
        rt.flush(st)
        end = _at(st)
        _check(not _diff_secs(_secs(st), secs[end]), f"K9c settled sections at {end}")
        n_cg = sum(1 for k in gc.graphs if k[0] == "commit")
        _check(n_cg > 0, "K9c: no commit was captured")
        out.append(f"K9c {len(K6_PATHS)} rounds, {n_commit} commits ({n_cg} commit graphs): kept rows and settled "
                   "sections plain")
    finally:
        gc.drop()
    msg = "; ".join(out)
    print("    K9", msg)
    return msg


def test_k9m_records_by_reference_are_caught():
    """K9b with the records bound to the pass's own tensors (the knob off's records, under a captured commit): a
    replay after an eager verify reads the captured verify's rows, so the twins must differ. Caught by a state or
    step entry only, never by a count (R4-Cppp-2)."""
    _need()
    rt = captured()
    kda = [op for op in rt.model.ops() if getattr(op, "parks", False)]
    for op in kda:
        op._records = lambda rb, **got: got
    gc = G.GraphCache()
    try:
        bad = _k9_twins(rt, gc, eager_verify_first=True)
    finally:
        gc.drop()
        for op in kda:
            del op._records
    caught = [e for e in bad if not e.startswith("captures:")]
    assert caught, f"K9m: records by reference under a captured commit were not caught (count entries: {bad[:3]})"
    return f"K9m caught: {caught[0]}"


def test_k9n_a_commit_captured_again_is_caught():
    """K9a with every commit graph forgotten before the replays (R4-Cppp-2): each of rep 1's commits captures again,
    so K9's count check gives exactly one entry a commit, "a commit replay captured again", and no state or step
    entry: the catch is the commit count's alone."""
    _need()
    rt = captured()
    gc = G.GraphCache()
    try:
        bad = _k9_twins(rt, gc, forget_commits=True)
    finally:
        gc.drop()
    want = [f"captures: 1/{i}: a commit replay captured again" for i in range(len(K9_COMMITS))]
    ok = len(bad) == len(want) and all(e.startswith(w) for e, w in zip(bad, want))
    msg = f"{len(bad)} entries, {len(want)} wanted" + ("" if ok else f": {bad[:6]}")
    print("    K9n", msg)
    assert ok, f"K9n: {msg}"
    return f"K9n caught: {msg}, each a commit replay captured again"


# ------------------------------------------------------------------ K10 (round 4 D1, design point 12.2)
def _k10(rt, side=None) -> list:
    """One state through three sequences (reset in place, as the serving object's restart): a short prompt and a
    verify of 5 (its class's graph), a long prompt and a verify of 5 (the long class's graph, the same row-buffer
    key), the short prompt again and a verify of 5 other tokens (the first graph replayed), each kept to 3. The
    third against an eager twin: its state after the commit and the step after it. `side`: the calls on a side
    lane's row-buffer keys ((side, M), `Serving._key`), K10s: no commit graph may be captured, and the commit reads
    the records from the side key's scratch."""
    short, long_ = T[:24], _tokens(K10_LONG, seed=29)
    vkey, dkey = (None, None) if side is None else ((side, 5), (side, 1))
    gc = G.GraphCache()
    bad = []
    try:
        b = rt.new_state(ML)
        cls = []
        for prompt, toks in ((short, REST[:5]), (long_, REST[5:10]), (short, REST[10:15])):
            b.reset_inplace()
            rt.prompt(b, prompt, head="none")
            rt.verify(toks, _chain(5), b, key=vkey, graphs=gc)
            cls.append({op.cls_key: op.ctx_class(b.length + 5, b.cap) for op in rt.classed})
            rt.commit(b, [0, 1, 2], graphs=gc)
        a = rt.new_state(ML)
        rt.prompt(a, short, head="none")
        rt.verify(REST[10:15], _chain(5), a)
        rt.commit(a, [0, 1, 2])
        d = _diff_secs(_live(a), _live(b))
        if d:
            bad.append(f"after the replayed verify's commit: {d[:4]}")
        ra = rt.decode(REST[13], a)["logits"][0].clone()
        a.length += 1
        rb_ = rt.decode(REST[13], b, key=dkey)["logits"][0].clone()
        b.length += 1
        if not torch.equal(ra, rb_):
            bad.append("the step after it")
        verify_graphs = [k for k in gc.graphs if k[0] != "commit" and not k[5] and k[2] == 5]
        if len(verify_graphs) < 2:
            bad.append(f"K10 did not reach two verify graphs on one key (classes {cls}, {len(verify_graphs)} graphs)")
        if side is not None:
            n_cg = sum(1 for k in gc.graphs if k[0] == "commit")
            if n_cg:
                bad.append(f"K10s: {n_cg} commit graph(s) captured on a side key (its commit runs eagerly)")
            srb = rt._rb.get(vkey)
            kda = [op for op in rt.parkers]
            off = [op.layer for op in kda if srb is None or not op.commit_graph or any(
                srb[("gdn", op.layer)][k].data_ptr() != srb["scratch"][op.rec[k]].data_ptr() for k in op.rec)]
            if off:
                bad.append(f"K10s: the side key's records are not its scratch (layers {off[:4]})")
    finally:
        gc.drop()
    return bad


def test_k10_two_verify_graphs_on_one_key():
    _need()
    if MLA != "split" or ML < K10_LONG + 64:
        raise unittest.SkipTest(f"K10 needs LINGSANTE_TEST_MLA=split and LINGSANTE_TEST_ML >= {K10_LONG + 64}")
    _, _, rt = models()
    got = {"env (COMMIT_GRAPH %s)" % COMMIT: _k10(rt), "captured (K9's)": _k10(captured())}
    msg = "; ".join(f"{k}: {'equal' if not v else v[0]}" for k, v in got.items())
    print("    K10", msg)
    assert not any(got.values()), msg
    return msg


def test_k10s_side_key_commit_eager_on_the_scratch():
    _need()
    if MLA != "split" or ML < K10_LONG + 64:
        raise unittest.SkipTest(f"K10s needs LINGSANTE_TEST_MLA=split and LINGSANTE_TEST_ML >= {K10_LONG + 64}")
    rt = captured()
    _check(rt.commit_graph, "the K10s description has the records fixed (K9's)")
    bad = _k10(rt, side="lane-k10s")
    msg = "side key, commit eager on the scratch records: " + ("equal" if not bad else bad[0])
    print("    K10s", msg)
    assert not bad, bad
    return msg


def test_drop_parked_then_a_capture():
    """Rows parked, then forgotten: a captured decode on that state is the eager decode's on its twin (nothing walked
    in: gdn.S as before the commit), and the counts stay 0."""
    _need()
    cfg, _, rt = models()
    a, b = fresh(rt), fresh(rt)
    for st in (a, b):
        _verify_commit(rt, st, 5, 5)
        rt.drop_parked(st)
        _check(counts(rt, st) == (0, [0] * len(_kda(cfg))), f"counts after drop {counts(rt, st)}")
    S0 = {k: v.clone() for k, v in b.sections().items() if k.startswith("gdn.S.")}
    gc = G.GraphCache()
    try:
        ra = rt.decode(REST[5], a)["logits"][0].clone()
        kept = G.saved([b])
        rb = rt.decode(REST[5], b, graphs=gc)["logits"][0].clone()
        _check(gc.captures == 1, "one capture")
        _check(torch.equal(ra, rb) and not _diff_secs(_secs(a), _secs(b)), "captured decode after drop vs eager")
        G.restore(kept)
        _check(all(torch.equal(v, b[k]) for k, v in S0.items()), "gdn.S before the decode is the pre-commit state")
        _check(counts(rt, b) == (0, [0] * len(_kda(cfg))), f"counts {counts(rt, b)}")
    finally:
        gc.drop()
    return "drop_parked, then a captured decode: the eager twin's bits, gdn.S the pre-commit state, counts 0"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
