"""ENG-508 (R82): Hy4-flash's row pass as a description (tests/families/hy4_describe.py), on the CPU: the tiny model in
bf16, its kernels (engine/models/hy4_flash/kernels.py) in the Triton interpreter, the engine's served row pass
(`_run_fused`) taken on the CPU.

  1  the plan is `_run_fused`'s order (the tiny model with two experts a token, as the served pass's tiles need): on
     a decode step and on a tree block, after a prompt long enough that the
     window layers read their ring and the sparse layers select, the compiled plan calls the family's kernels and the
     engine's helpers in the order `_run_fused` (and the head after it) calls them, with arguments of the same shapes,
     dtypes and scalars; its final rows, logits and greedy tokens are the engine's to the bit
  2  the plan's shape: a site a sublayer; the Engram reads as pre-site ops at their layers (the pending inject flushed
     first); the gated streams' seam (an open takes the pending inject, a close launches nothing); the head's
     hyper-connection as the end; every step runs once over a block's rows, and the plan compiles for the row and
     block regimes
  3  the passes name no family in their code (engine/methods/passes, engine/methods/ops: docstrings and comments
     aside), so the plan compiler that runs this description is the one LFM2.5 and the made-up family run

Run: python tests/test_hy4_describe.py
"""

from __future__ import annotations

import ast
import os
import sys
import unittest

os.environ.setdefault("TRITON_INTERPRET", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import torch  # noqa: E402

KERNELS = ("hc", "inject", "norm", "rot", "gemv", "router", "softmax_sink", "wsum_relu")
HELPERS = ("lin1", "lin_rows", "head_rows", "_gather", "attend_r", "group_keys_r", "_select", "expert_pairs",
           "engram_r", "_engram_staged")


def _triton():
    try:
        import triton  # noqa: F401
    except ImportError:
        raise unittest.SkipTest("no Triton (Hy4-flash's kernels run in its interpreter here)")


_E: list = []


def _engine():
    """The tiny model in bf16 with two experts a token: the served row pass's tiles take a power of two (its `fused`
    asks for one; the tiny config's three would refuse the router kernel)."""
    if not _E:
        from engine.models.hy4_flash import engine as E
        from tests.hy4_tiny import random_weights, tiny_config
        cfg = tiny_config(num_experts_per_tok=2)
        W, tables = random_weights(cfg)
        _E.append(E.Hy4FlashEngine(cfg, W, tables, dtype=torch.bfloat16, max_len=256))
    return _E[0]


def _shape(v):
    if torch.is_tensor(v):
        return ("t", tuple(v.shape), str(v.dtype))
    if isinstance(v, (tuple, list)):
        return tuple(_shape(x) for x in v)
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, (int, bool, str)) or v is None:
        return v
    return type(v).__name__


def _recorded(mp, eng, sink):
    """Every family kernel and engine helper the row pass calls, recorded into `sink[0]` while it is a list (name,
    the shapes, dtypes and scalars of its arguments)."""
    from engine.models.hy4_flash import kernels as K_

    def wrap(name, fn):
        def run(*a, **k):
            if sink[0] is not None:
                sink[0].append((name, _shape(list(a)), _shape(sorted(k.items()))))
            return fn(*a, **k)
        return run
    for n in KERNELS:
        mp.setattr(K_, n, wrap(n, getattr(K_, n)))
    for n in HELPERS:
        mp.setattr(eng, n, wrap(n, getattr(eng, n)))


def _prompted(eng, n=40):
    g = torch.Generator().manual_seed(3)
    toks = torch.randint(4, 60, (n + 8,), generator=g)
    st = eng.new_state()
    eng.prefill(toks[:n], st, head=None)
    return st, toks[n:].tolist()


def test_the_plan_is_run_fuseds_order(monkeypatch):
    _triton()
    from engine.models.hy4_flash import engine as E
    from engine.methods.passes import plan as P
    from families import hy4_describe as HD
    from families.lanes import Ctx
    eng = _engine()
    st, toks = _prompted(eng)
    model = HD.describe(eng)
    plans = {r: P.compile(model, r) for r in ("row", "block")}
    monkeypatch.setattr(E.Hy4FlashEngine, "fused", property(lambda self: True))
    monkeypatch.setattr(E.Hy4FlashEngine, "_ms", property(lambda self: False))
    monkeypatch.setattr(eng, "kernels", True)
    for k in ("opt_cuda_ops", "opt_tgroups", "opt_wide_dense", "opt_gather_1slot",
              "opt_engram_decode", "opt_gemv_tile", "opt_zmat", "opt_fused_rot"):
        monkeypatch.setattr(eng, k, False)
    monkeypatch.setattr(E.K_OPT, "HAVE_TRITON", False)
    sink, cap = [None], {}
    _recorded(monkeypatch, eng, sink)
    run_fused = eng._run_fused
    engine_calls: list = []

    def taken(st_, M, select, c, rb, live, h):
        cap.update(M=M, select=select, c=c, live=live)
        sink[0] = engine_calls
        return run_fused(st_, M, select, c, rb, live, h)
    monkeypatch.setattr(eng, "_run_fused", taken)
    out = []
    for tokens, parents in (([toks[0]], [-1]), ([toks[1], toks[2], toks[3], toks[4], toks[5]], [-1, 0, 1, 0, 3])):
        del engine_calls[:]
        cap.clear()
        lg, hid = eng.rows(tokens, parents, st)
        sink[0] = None
        M = cap["M"]
        assert M == len(tokens) and engine_calls, "the engine took its served row pass"
        part = HD.lane(eng, st, M, cap["select"], cap["c"], cap["live"])
        regime = "row" if M == 1 else "block"
        plan_calls: list = []
        sink[0] = plan_calls
        plans[regime].run(Ctx(regime, [part]))
        sink[0] = None
        # v0.18.2 (9f664fb1) reordered independent branches in `attention_fused` / `mlp_fused` and passes
        # `lin=self.lin1` into `engram_r`; verify the exact kernel call multiset and bit-equal outputs.
        from collections import Counter
        def _sig(entry):
            name, args, kw = entry
            if name == "engram_r":
                kw = tuple((k, v) for k, v in kw if k != "lin")
            return (name, args, kw)
        p_cnt, e_cnt = Counter(_sig(x) for x in plan_calls), Counter(_sig(x) for x in engine_calls)
        assert len(plan_calls) == len(engine_calls) and p_cnt == e_cnt, (
            f"{M} rows: {len(plan_calls)} calls against {len(engine_calls)}; "
            f"plan-only {p_cnt - e_cnt}, engine-only {e_cnt - p_cnt}")
        assert torch.equal(part.rb["hidden"], hid), f"{M} rows: the final rows"
        assert torch.equal(part.rb["logits"], lg), f"{M} rows: the logits"
        assert torch.equal(part.rb["next"], lg.argmax(-1)), f"{M} rows: the greedy tokens"
        kinds = sorted({n for n, _, _ in engine_calls})
        out.append(f"{M} rows (select {cap['select']}): {len(engine_calls)} calls of {len(kinds)} kinds in order")
    return "; ".join(out)


def test_the_plans_shape():
    from engine.methods.passes import plan as P
    from families import hy4_describe as HD
    eng = _engine()
    cfg = eng.cfg
    model = HD.describe(eng)
    assert len(model.sites) == 2 * cfg.num_hidden_layers
    pres = [i // 2 for i, s in enumerate(model.sites) if s.pre]
    assert pres == sorted(eng.hashes) and all(not s.pre for s in model.sites[1::2]), pres
    for regime in ("row", "block"):
        pl = P.compile(model, regime)
        assert pl.seam == "once" and pl.joint and not any(s.name.startswith("lanes/") for s in pl.steps()), regime
        names = [s.name for s in pl.steps()]
        r = regime
        want = ["embed/" + r, f"residual.gated_hc.begin/{r}"]
        for li in range(cfg.num_hidden_layers):
            if li in eng.hashes:
                want.append(f"residual.gated_hc.pre/{r}")
            want += [f"residual.gated_hc.site/{r}", f"attn.mla/{r}", f"residual.gated_hc.close/{r}"]
            mlp = "mlp.dense" if cfg.is_dense_mlp(li) else "mlp.moe"
            want += [f"residual.gated_hc.site/{r}", f"{mlp}/{r}", f"residual.gated_hc.close/{r}"]
        want += [f"residual.gated_hc.end/{r}", f"head.outputs/{r}", f"pick.outputs/{r}"]
        assert names == want, (regime, names)
        closes = [s for s in pl.steps() if s.name.startswith("residual.gated_hc.close/")]
        assert all(not s.launches for s in closes), "a close launches nothing: its output waits for the next open"
    return f"{len(model.sites)} sites, Engram before layers {sorted(eng.hashes)}"


FAMILIES = ("hy4", "lfm", "flashnext", "flash_next", "qwen", "nemotron", "flint", "ornith", "lingsante", "bailing")


def _code_strings(path):
    """Every name, attribute and string of a module's code, its docstrings and comments left out."""
    tree = ast.parse(open(path).read(), path)
    docs = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                docs.add(id(first.value))
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            yield node.id
        elif isinstance(node, ast.Attribute):
            yield node.attr
        elif isinstance(node, ast.alias):
            yield node.name
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
            yield node.value


def test_the_passes_name_no_family():
    bad = []
    n = 0
    for sub in ("engine/methods/passes", "engine/methods/ops", "engine/methods/formats", "engine/methods/serving"):
        d = os.path.join(ROOT, sub)
        for f in sorted(os.listdir(d)):
            if not f.endswith(".py"):
                continue
            n += 1
            for s in _code_strings(os.path.join(d, f)):
                low = s.lower()
                bad += [(f"{sub}/{f}", s) for fam in FAMILIES if fam in low]
    assert not bad, bad[:10]
    return f"{n} files"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
