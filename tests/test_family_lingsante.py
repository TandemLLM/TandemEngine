"""ENG-599 (WP8b layer B): LingSante-3.1-air-VL's tiny model (tests/families/lingsante.py: the release's layer kinds on
4 layers, random weights) through its description and the generic serving object, on a CPU. A process of its own.

  the family suite   P1's script runs; two runs give the same digests; one ulp of one stored weight moves them
  T1 to T12          tests/test_serving_generic.py's checks over this family: its tests run with that file's case
                     (the made-up line) swapped for this one (`_case`); T5 and T11's wrong kernel are this family's
                     where the made-up line's do not apply (said at each)
  the entry          the registry picks the release's and the pack's config by architecture and model type; its
                     builder is the generic one over FAMILY; its manifest is the description's, and the manifest's
                     modules are the description's import closure less what computes no row

Run: python tests/test_family_lingsante.py
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from families import base  # noqa: E402

NAME = "lingsante"
for _k, _v in base.cpu_env(base.FAMILIES[NAME]).items():
    os.environ.setdefault(_k, _v)

import torch  # noqa: E402

import test_serving_generic as G  # noqa: E402
from engine.methods.ops.attn_mla import AttnMLA  # noqa: E402
from engine.methods.ops.mix_gdn import MixGDN  # noqa: E402
from engine.methods.passes.runtime import Runtime  # noqa: E402
from engine.methods.serving.serving import Serving  # noqa: E402
from engine.models.lingsante import describe as D  # noqa: E402
from families import lingsante as L  # noqa: E402

NS = types.SimpleNamespace
#: the latent attention's layer in the tiny model (KDA on 0 to 2)
MLA = 3


# ------------------------------------------------------------------ the case tests/test_serving_generic.py runs on
_RT: dict = {}
#: the commit the runtime's default model makes: the description's own ("parked"); T4 sets "walk" for its twin
_COMMIT = {"default": "parked"}


def _model(perturb: bool, max_len: int, commit: str):
    m = L.describe(L.loaded(perturb), max_len)
    if commit != "parked":
        for s in m.sites:
            if isinstance(s.op, MixGDN):
                s.op.commit_kind = commit
    return m


def _rt(perturb: bool = False, max_len: int = G.ML, parked: bool | None = None, fresh: bool = False):
    """test_serving_generic's `_rt` on this family: `parked=True` is the description as served (KDA's parked
    commit), the default its commit of `_COMMIT` (the description's own outside T4)."""
    commit = "parked" if parked else _COMMIT["default"]
    key = (perturb, max_len, commit)
    if fresh or key not in _RT:
        rt = Runtime(_model(perturb, max_len, commit), "cpu", max_len)
        if fresh:
            return rt
        _RT[key] = rt
    return _RT[key]


def _W(perturb: bool = False) -> dict:
    return L.tensors(L.loaded(perturb))


class _TierLing(Serving):
    """The object as the tier scenarios' toy: their two view aliases on the latent attention's view ([rows, R + rope]:
    `va` [1, rows, R + rope], `vb` rows first)."""

    def __init__(self, max_len: int = 512, wide: int = 0):
        super().__init__(_rt(max_len=512), max_len, G.FAMILY, G.CFG)
        lat = self.st[f"lat.{MLA}"]
        self.va, self.vb = lat[None], lat[:, None]


def _bad_at(width: int):
    """The description with its latent attention's rows kernel wrong in the last row of a `width`-row block (the
    made-up line's `_bad_at` wrongs its GQA rows; this family's block attention is the latent one): the group's `rows`,
    or with the path members (MLA "split", ENG-605 D3) its `split`, the one the op reads."""
    def describe(Lo, max_len):
        m = L.describe(Lo, max_len)
        for s in m.sites:
            if isinstance(s.op, AttnMLA):
                g = s.op.G
                name = "split" if s.op.split else "rows"

                def rows(qa, *a, _r=getattr(g, name), **k):
                    out = _r(qa, *a, **k)
                    if qa.shape[0] == width:
                        out[-1] += 1.0
                    return out
                s.op.G = NS(**{**vars(g), name: rows})
        return m
    return describe


CASE = {"_rt": _rt, "_W": _W, "family": L.family, "FAMILY": L.family(), "CFG": L.config(), "CAPS": D.CAPS,
        "manifest": D.manifest, "Q": NS(PERTURB=L.PERTURB, CFG=NS(chunk_rows=D.CHUNK_ROWS)), "_TierLine": _TierLing,
        "_bad_at": _bad_at}


@contextlib.contextmanager
def _case(commit: str = "parked"):
    """tests/test_serving_generic.py's module names that hold its family, this family's for the block."""
    assert G.V == L.VOCAB == L.config().vocab_size and max(G.PROMPT + G.PROMPT2) < G.V
    saved = {k: getattr(G, k) for k in CASE}
    was = _COMMIT["default"]
    try:
        for k, v in CASE.items():
            setattr(G, k, v)
        _COMMIT["default"] = commit
        kinds = [type(s.op).__name__ for s in G._srv().fn.model.sites]
        assert kinds == ["MixGDN", "DenseMLP", "MixGDN", "MoE", "MixGDN", "MoE", "AttnMLA", "MoE"], kinds
        yield
    finally:
        for k, v in saved.items():
            setattr(G, k, v)
        _COMMIT["default"] = was


# ------------------------------------------------------------------ the family suite
def test_p1_script_on_the_tiny_model():
    from families import cases
    return cases.check(NAME)


# ------------------------------------------------------------------ T1 to T12
def test_t1_the_loops_verbs_are_the_runtimes():
    with _case():
        return G.test_t1_the_loops_verbs_are_the_runtimes()


def test_t2_the_prompt_forms():
    with _case():
        return G.test_t2_the_prompt_forms()


def test_t3_p1_twice_equal_and_moved_by_one_ulp():
    with _case():
        return G.test_t3_p1_twice_equal_and_moved_by_one_ulp()


def test_t4_pending_work():
    """The generic file's T4 with its walked side the description with KDA's commit walked (`commit="walk"`) and its
    parked side the description as served: the description's parked commit, settled, is the walked commit's state."""
    with _case(commit="walk"):
        return G.test_t4_pending_work()


def test_t5_the_cold_verbs():
    """The generic file's T5 on this family. The one change: the latent attention declares no context class
    (engine/methods/ops/attn_mla.py has no `ctx_class`), so the description's own read is the no-key case (0)."""
    with _case():
        s = G._at(G._srv(fam=L.family(prefill_tok_s=123.0)))
        s.loaded = L.loaded()
        c = s.cost()
        sec = sum(t.numel() * t.element_size() for t in s.st.sections().values())
        row = sum(t.numel() // t.shape[ax] * t.element_size() for _, t, ax in s.st.views())
        assert (c.section_bytes, c.view_bytes_per_token, c.prefill_tok_s) == (sec, row, 123.0) and row > 0 and sec > 0
        assert c.parts == {"recurrent": sec, "conv": 0}
        mp = s.memory_parts()
        packed = sum({t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in _W().values()}.values())
        views = sum(t.numel() * t.element_size() for _, t, _ in s.st.views())
        assert mp["weights"] >= packed and mp["kv_pool"] == views and mp["gdn_state"] == sec, mp
        assert mp["drafter_kv"] == 0, mp
        att = [op for op in s.fn.model.ops() if hasattr(op, "ctx_class")]
        if D.MLA == "split":
            # ENG-605 D3: the latent attention's class (tools/k_mla_full), one key, the draft prices' class
            from tools import k_mla_full as KF
            assert att and {op.cls_key for op in att} == {"mla"}, att
            assert s.price_class(100) == KF.class_of(100, s.max_len) and \
                s.price_class(5000) == KF.class_of(5000, s.max_len)
        else:
            assert att == [] and s.price_class(100) == 0 and s.price_class(5000) == 0

        def op(key, k):
            return NS(cls_key=key, ctx_class=lambda rows, cap: k * rows)
        assert G._srv(G._Classed(_rt(), [op("a", 2), op("a", 2)])).price_class(5) == 10
        try:
            G._srv(G._Classed(_rt(), [op("a", 2), op("b", 3)]))
        except ValueError:
            pass
        else:
            raise AssertionError("two class keys and no price_class: the build must stop")
        two = G._srv(G._Classed(_rt(), [op("a", 2), op("b", 3)]), fam=L.family(price_class=lambda n, cap: 7))
        assert two.price_class(5) == 7
        assert s.manifest() == D.manifest() and s.resident_files() == [] and s.draft_heads() == {}
        assert G.protocol.check(s) == [], G.protocol.check(s)
        for name in G.protocol.ABSENT:
            if "." not in name:
                assert not hasattr(s, name) and not hasattr(Serving, name), name
        assert not hasattr(s.state, "primed")
        return (f"cost {sec} B + {row} B a token; weights {mp['weights']} B; "
                + ("the latent attention's class" if att else "no context class: price class 0"))


def test_t6_the_tier_scenarios_on_the_object():
    with _case():
        return G.test_t6_the_tier_scenarios_on_the_object()


def test_t6_the_tiers_after_drafted_rounds_with_a_chain_pending():
    with _case():
        return G.test_t6_the_tiers_after_drafted_rounds_with_a_chain_pending()


def test_t6_a_guests_pending_chain_leaves_the_resident_rows():
    with _case():
        return G.test_t6_a_guests_pending_chain_leaves_the_resident_rows()


def test_t7_p6_the_state_is_the_declarations():
    with _case():
        return G.test_t7_p6_the_state_is_the_declarations()


def test_t8_graphs_plumbing():
    with _case():
        return G.test_t8_graphs_plumbing()


def test_t9_the_pools_ensure():
    with _case():
        return G.test_t9_the_pools_ensure()


def test_t10_lanes():
    with _case():
        return G.test_t10_lanes()


def test_t11_the_self_check_at_every_width():
    with _case():
        return G.test_t11_the_self_check_at_every_width()


def test_t11_the_build_refuses_what_the_object_does_not_hold():
    with _case():
        return G.test_t11_the_build_refuses_what_the_object_does_not_hold()


def test_t12_the_request_path_without_caches():
    with _case():
        return G.test_t12_the_request_path_without_caches()


def test_t12_the_request_path_with_the_declared_capabilities():
    with _case():
        return G.test_t12_the_request_path_with_the_declared_capabilities()


# ------------------------------------------------------------------ the registry entry and the fingerprint
def test_the_registry_entry():
    from engine import models
    from engine.methods.serving.build import Family
    from engine.models.lingsante.config import LingSanteConfig
    from engine.models.lingsante.spec import SPEC
    with open(os.path.join(ROOT, "tests", "data", "lingsante-3.1-air-vl.config.json")) as f:
        vl = json.load(f)
    a = models.architecture(vl)
    tiny = models.architecture({"architectures": ["BailingMoeV3ForCausalLM"], "model_type": "bailing_hybrid"})
    assert a is tiny is models.REGISTRY["bailing_hybrid"] and a.package == "models/lingsante"
    assert a.serve_builder() is D.serve and a.engine_class() is Serving and a.spec is SPEC
    assert a.manifest_of() == D.manifest() and isinstance(D.FAMILY, Family) and D.FAMILY.caps is D.CAPS
    assert D.FAMILY.describe is D.describe and D.FAMILY.manifest is D.manifest
    assert D.FAMILY.caps.side_slots == a.spec.side_slots
    import shutil
    import tempfile
    d = tempfile.mkdtemp(prefix="lingsante-entry-")
    try:
        shutil.copy(os.path.join(ROOT, "tests", "data", "lingsante-3.1-air-vl.config.json"),
                    os.path.join(d, "config.json"))
        cfg = a.load_config(d)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    assert isinstance(cfg, LingSanteConfig) and cfg.num_hidden_layers == 42, cfg
    shared = {f for b in models.REGISTRY.values() for f in b.shares}
    assert set(a.uses) <= shared, set(a.uses) - shared
    return f"{a.name}: {', '.join(a.architectures)}; uses {len(a.uses)} shared files"


#: files the description's imports reach that compute no row (besides every package's __init__.py but the
#: family's own, docstrings): the server's types, the pool that holds rows (the 27B's v2 holds engine/*.py), the graph
#: capture lock, the 27B's config, and LFM2.5's own config (pack.py's import for LFM2.5's open; LingSante's loader
#: hands its own reader, names.LAYOUT)
NO_ROWS = {"engine/capture_lock.py", "engine/config.py", "engine/kvpool.py", "engine/models/adapter.py",
           "engine/models/lfm2_moe/config.py"}
#: code the walk does not enter: the builder chooses how a slot is built, the manifest names files; neither computes
#: a row
NOT_ENTERED = {"engine/methods/serving/build.py", "engine/methods/manifest.py"}


def _closure(starts) -> set:
    import ast

    def mod_file(mod):
        p = os.path.join(ROOT, *mod.split("."))
        for f in (p + ".py", os.path.join(p, "__init__.py")):
            if os.path.isfile(f):
                return os.path.relpath(f, ROOT)
        return None
    seen, stack = set(), list(starts)
    while stack:
        rel = stack.pop()
        if rel in seen:
            continue
        seen.add(rel)
        if rel in NOT_ENTERED:
            continue
        for n in ast.walk(ast.parse(open(os.path.join(ROOT, rel), encoding="utf-8").read())):
            mods = []
            if isinstance(n, ast.ImportFrom) and n.module and n.module.split(".")[0] == "engine":
                mods = [n.module] + [n.module + "." + a.name for a in n.names]
            elif isinstance(n, ast.Import):
                mods = [a.name for a in n.names if a.name.split(".")[0] == "engine"]
            stack += [f for f in map(mod_file, mods) if f]
            if mods and isinstance(n, ast.ImportFrom):
                parts = n.module.split(".")
                for i in range(1, len(parts)):         # a package's __init__ runs before its module
                    f = mod_file(".".join(parts[:i]))
                    if f:
                        stack.append(f)
    return seen


def test_the_manifest_is_the_import_closure():
    got = _closure(["engine/models/lingsante/describe.py", "engine/models/lingsante/arch.py",
                    "engine/methods/passes/runtime.py"])
    inits = {p for p in got if p.endswith("/__init__.py") and not p.startswith("engine/models/lingsante/")}
    want = got - NO_ROWS - NOT_ENTERED - inits - {"engine/models/lingsante/arch.py", "engine/models/lingsante/spec.py"}
    assert set(D.MODULES) == want, (sorted(set(D.MODULES) - want), sorted(want - set(D.MODULES)))
    assert len(D.MODULES) == len(set(D.MODULES)) and all(os.path.isfile(os.path.join(ROOT, p)) for p in D.MODULES)
    assert NO_ROWS <= got, sorted(NO_ROWS - got)
    return f"{len(D.MODULES)} modules: the closure of {len(got)} files less {len(got) - len(want)} without rows"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
