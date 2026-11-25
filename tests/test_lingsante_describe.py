"""ENG-595: LingSante's description (engine/models/lingsante/describe.py) on a CPU, over a tiny random model of its
layer kinds (KDA, gated MLA, a dense MLP, MoE layers with and without SwiGLU limits) from release-named tensors.

  1  the forward as sites: two a layer, each kind's op with its options, the state the ops declare, the plans of
     every regime and their digests reproducible                    test_the_forward_as_sites
  2  the release's tensors in the pack's form: q | k | v and the three convolutions joined in that order, each
     MoE layer's experts one bank (gate rows first), a cast exact; a layer short of a stream or an expert stops
                                                                     test_release_tensors_in_the_packs_form
  3  in bf16 (the served dtype): the self-check passes at every width (chains, the tree, two lanes, the image); the
     prompt pass's rows are the decode steps'; a verified chain committed (KDA's parked rows) then decoded is plain
     decode, bit for bit                                             test_the_self_check_and_twins
  4  in fp32 nothing rounds: the gated output norm takes the fp32 rows, beta is not rounded, every state section and
     row buffer is fp32; the run is deterministic                    test_the_fp32_form
  5  the SwiGLU clamp: the gate limits are E0's (tools/clamp_threshold.py), and in bf16 the activation with the gate
     limit is the clamp after the activation on every bf16 gate value; in fp32 it is the definition
                                                                     test_the_clamp
  6  the capabilities hold against the runtime (engine/methods/serving/build.py `check_caps`); on a CUDA device the
     description computes in bf16 only (its kernels' dtype; the device group itself runs in
     tests/test_lingsante_device.py)                                 test_capabilities_and_the_device
  7  on a device, a prompt chunk's experts in one grouped call: the shared fn_prefill_kernels.moe_grouped without a
     limit, tools/k_moe_clamp.chunk with the layer's pair (host form, the binding only)
                                                       test_the_device_binds_a_chunk_of_experts_in_one_grouped_call
  8  ENG-605 D3: `mla="split"` (tools/k_mla_full, the host's form its reference): every MLA layer classed with the
     path members and no list, the default still "rows"; the self-check passes, the prompt pass's rows are the decode
     steps', a tree past the list's width runs as its paths' decode rows; the plans' digests differ from "rows"; the
     same answers as "rows" within bf16 rounding; an unknown kind refused
                                                       test_the_split_latent_attention
  9  ENG-605 round 4 P2: `stored="tile"`: a call of at least TILE_MIN_ROWS rows on tools/k_gemv_tile.gemv with
     STORED_TILE, fewer on Hy4-flash's `gemv`, the same roundings after; a call of more than TILE_MAX_K (the kernel's
     KB_MAX, one step of its K loop) columns on `gemv` at any row count; the plan digest names the kernel; the default
     still "gemv"; the host's description unchanged by it; an unknown kind refused (the kernel's bits:
     tests/test_k_gemv_tile.py, on the device)                 test_the_stored_products_of_a_chunk_in_tiles
 10  ENG-605 round 4 P4: `mla_tile` (with "split" only): a prompt chunk's rows on k_mla_full's query-tiled program
     (the host's form: its schedule's reference), its name in the prompt plan's launches (decode and block plans
     unchanged); the prompt pass's rows, its state and the decode after it are "split"'s to the bit; MLA_TILE 0, the
     default None follows the kernel (MLA_TILE with "split", 0 with "rows"); a tile on "rows" and an unknown tile
     refused (the kernel's bits: tests/test_k_mla_tiled.py, on the device)
                                                       test_the_query_tiled_prompt_program

The E1 proof (the description in fp32 against the vendor's model) runs outside the repository (it needs the vendor's
code). CPU, no Triton. Run: python tests/test_lingsante_describe.py
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from engine.methods.passes import plan as P  # noqa: E402
from engine.methods.passes.runtime import Runtime  # noqa: E402
from engine.methods.passes.selfcheck import self_check  # noqa: E402
from engine.models.lingsante import describe as D  # noqa: E402
from engine.models.lingsante import names as N  # noqa: E402
from engine.models.lingsante.config import config_from_dict  # noqa: E402

#: 4 layers: KDA on 0-2, MLA on 3 (layer_group_size 4); layer 0 dense; layer 1 a shared limit only, layer 2 both,
#: layer 3 both with the wider shared limit (the release's three classes: 34, 35 and 40-41)
TINY = {
    "architectures": ["BailingMoeV3ForCausalLM"], "model_type": "bailing_hybrid", "num_hidden_layers": 4,
    "layer_group_size": 4, "first_k_dense_replace": 1, "hidden_size": 64, "intermediate_size": 96,
    "moe_intermediate_size": 32, "moe_shared_expert_intermediate_size": 32, "num_attention_heads": 2,
    "num_key_value_heads": 2, "head_dim": 32, "kv_lora_rank": 32, "qk_nope_head_dim": 16, "qk_rope_head_dim": 16,
    "v_head_dim": 24, "rotary_dim": 16, "partial_rotary_factor": 0.5, "num_experts": 8, "num_experts_per_tok": 2,
    "n_group": 4, "topk_group": 2, "routed_scaling_factor": 2.5, "short_conv_kernel_size": 4,
    "kda_lower_bound": -5.0, "expert_swiglu_limit_list": [0, 0, 4, 4], "share_expert_swiglu_limit_list": [0, 5, 5, 7],
    "vocab_size": 64, "rms_norm_eps": 1e-6, "rope_theta": 6e6, "max_position_embeddings": 4096, "eos_token_id": 63,
}
PROMPT = [5, 9, 31, 17, 22, 3, 40, 41, 12, 7, 60, 2]
MAX_LEN = 160
F32 = ("A_log", "dt_bias", "expert_bias")


def shapes(cfg) -> dict:
    """Every release key's shape (a fused holder's part: its rows)."""
    proj = {b: (n, k) for b, n, k in N.projections(cfg)}
    plain = dict(N.plain_names(cfg))
    out = {}
    for key, holder, rows in N.release(cfg):
        full = proj.get(holder) or plain[holder]
        out[key] = (rows[1] - rows[0],) + tuple(full[1:]) if rows else tuple(full)
    return out


def release_tensors(cfg, seed: int = 0, gain: float = 1.0) -> dict:
    """A random release (its keys, shapes and stored dtypes: bf16, the three fp32 kinds fp32); `gain` scales the
    experts' gate and up rows (a larger gain makes the SwiGLU limits fire)."""
    g = torch.Generator().manual_seed(4000 + seed)
    out = {}
    for key, shape in shapes(cfg).items():
        r = torch.randn(*shape, generator=g)
        if key.endswith("A_log"):
            t = torch.log(torch.rand(*shape, generator=g) * 15 + 1)
        elif key.endswith("dt_bias"):
            t = r * 0.5
        elif key.endswith("expert_bias"):
            t = r * 0.01
        elif "norm" in key:
            t = 1 + 0.1 * r
        elif key.endswith("conv1d.weight"):
            t = 0.5 * r
        elif key.endswith("word_embeddings.weight"):
            t = r
        else:
            t = r / math.sqrt(shape[-1]) * (gain if ".experts." in key and not key.endswith("down_proj.weight") else 1)
        out[key] = t if key.endswith(F32) else t.to(torch.bfloat16)
    return out


def build(dtype=torch.bfloat16, seed: int = 0, gain: float = 3.0):
    cfg = config_from_dict(TINY)
    loaded = D.host_loaded(cfg, release_tensors(cfg, seed, gain), dtype=None if dtype == torch.bfloat16 else dtype)
    model = D.describe(cfg, loaded, "cpu", MAX_LEN, dtype=dtype, list_keys=64)
    return cfg, loaded, model, Runtime(model, "cpu", MAX_LEN)


def _find(d: dict, prefix: str) -> dict:
    """The first step (depth first) of a plan's description whose name starts with `prefix`."""
    for s in d["steps"] if "steps" in d else d.get("subs", ()):
        if s["name"].startswith(prefix):
            return s
        got = _find(s, prefix) if s.get("subs") else None
        if got is not None:
            return got
    return None


def _decode(rt, tokens):
    st = rt.new_state(MAX_LEN)
    rows = []
    for t in tokens:
        rows.append(rt.decode(int(t), st)["logits"][0].clone())
        st.length += 1
    return st, torch.stack(rows)


def test_the_forward_as_sites():
    cfg, _, model, rt = build()
    assert len(model.sites) == 2 * cfg.num_hidden_layers and model.block_rows == 32 and model.chunk_rows == D.CHUNK_ROWS
    kinds = [type(s.op).__name__ for s in model.sites]
    assert kinds == ["MixGDN", "DenseMLP", "MixGDN", "MoE", "MixGDN", "MoE", "AttnMLA", "MoE"], kinds
    names = [n for d in model.state_decls(MAX_LEN) for n in d.names()]
    assert names == ["gdn.S.0", "gdn.conv.0", "gdn.S.1", "gdn.conv.1", "gdn.S.2", "gdn.conv.2", "lat.3"], names
    decl = model.sites[0].op.state(MAX_LEN)
    assert decl.sections[0].shape == (1, 2, 32, 32) and decl.sections[1].shape == (1, 3 * 64, 3)
    assert model.sites[6].op.state(MAX_LEN).views[0].shape == ("rows", 32 + 16)
    digests = {}
    for regime in ("row", "block", "chunk"):
        pl = P.compile(model, regime)
        d = pl.describe()
        core = _find(d, "mix.gdn.core/")
        assert {k: core["scalars"][k] for k in ("decay", "gate", "lower", "beta_dtype", "commit")} == {
            "decay": "channel", "gate": "bounded", "lower": "-5.0", "beta_dtype": "torch.bfloat16", "commit": "parked"}
        mla = _find(d, "attn.mla.core/")["scalars"]
        assert mla["kind"] == "full" and mla["gate_form"] == "head" and mla["q"] == "direct" and not mla["post_norm"]
        route = _find(d, "route.topk.select/")["scalars"]
        assert route["groups"] == [4, 2, 2] and route["logits_dtype"] == "torch.float32" and route["eps"] == "1e-20"
        digests[regime] = pl.digest()
    _, _, again, _ = build()
    assert {r: P.compile(again, r).digest() for r in digests} == digests, "the plans' digests reproduce"
    assert rt.parkers and rt.commit_graph, "KDA's parked commit, captured on its fixed records (COMMIT_GRAPH)"
    clamps = [s.op.experts.clamp for s in model.sites if type(s.op).__name__ == "MoE"]
    assert clamps == [None, (4.0625, 4.0), (4.0625, 4.0)], clamps
    return f"{len(model.sites)} sites; digests {', '.join(f'{r} {d[:8]}' for r, d in digests.items())}"


def test_release_tensors_in_the_packs_form():
    cfg = config_from_dict(TINY)
    T = release_tensors(cfg)
    L = D.host_loaded(cfg, T)
    a = "layers.0.attention."
    assert torch.equal(L.W[a + "qkv_proj.weight"], torch.cat([T[f"model.{a}{s}_proj.weight"] for s in "qkv"]))
    assert torch.equal(L.W[a + "conv1d.weight"], torch.cat([T[f"model.{a}{s}_conv1d.weight"] for s in "qkv"]))
    b = L.experts[2]
    I = cfg.moe_intermediate_size
    for e in (0, 5):
        m = f"model.layers.2.mlp.experts.{e}."
        assert torch.equal(b.w13[e, :I], T[m + "gate_proj.weight"]) and torch.equal(b.w13[e, I:], T[m + "up_proj.weight"])
        assert torch.equal(b.w2[e], T[m + "down_proj.weight"])
    assert sorted(L.experts) == [1, 2, 3] and L.W["lm_head.weight"] is T["lm_head.weight"]
    assert L.W["layers.3.attention.kv_b_proj.weight"] is T["model.layers.3.attention.kv_b_proj.weight"]
    f = D.host_loaded(cfg, T, dtype=torch.float32)
    assert f.W[a + "qkv_proj.weight"].dtype == torch.float32 and torch.equal(
        f.W[a + "qkv_proj.weight"].to(torch.bfloat16), L.W[a + "qkv_proj.weight"]), "bf16 -> fp32 is exact"
    one = {k: v for k, v in T.items() if ".layers.1." in k}
    assert sorted(D.host_loaded(cfg, one).experts) == [1], "a subset of whole layers"
    for drop, needle in (("model.layers.0.attention.k_proj.weight", "2 of q, k and v"),
                         ("model.layers.2.mlp.experts.3.up_proj.weight", "layer 2: 8 of 8 experts")):
        try:
            D.host_loaded(cfg, {k: v for k, v in T.items() if k != drop})
        except ValueError as e:
            assert needle in str(e), (needle, str(e))
        else:
            raise AssertionError(f"{drop} missing and nothing stopped")
    return f"{len(L.W)} tensors, {len(L.experts)} banks of {cfg.num_experts}"


def test_the_self_check_and_twins():
    cfg, _, model, rt = build()
    r = self_check(rt, PROMPT, log=lambda *a: None)
    assert r["ok"], r
    st, rows = _decode(rt, PROMPT)
    pst = rt.new_state(MAX_LEN)
    lg = rt.prompt(pst, PROMPT, head="all")
    assert torch.equal(lg.float(), rows), "the prompt pass's rows are the decode steps'"
    for k in pst.names():
        assert torch.equal(pst[k], st[k]), k
    # a verified chain, its first rows committed (KDA parks them), then decoded: plain decode's rows
    toks = [11, 23, 5, 48, 30, 2]
    _, want = _decode(rt, PROMPT + toks + [19, 44])
    vst = rt.new_state(MAX_LEN)
    rt.prompt(vst, PROMPT)
    out = rt.verify(toks, list(range(-1, len(toks) - 1)), vst)["logits"][:len(toks)]
    assert torch.equal(out, want[len(PROMPT):len(PROMPT) + len(toks)]), "a chain block's rows are the decode steps'"
    rt.commit(vst, [0, 1, 2, 3])
    assert rt.parked(vst), "the commit parked KDA's rows"
    got = []
    for t in toks[4:] + [19, 44]:
        got.append(rt.decode(t, vst)["logits"][0].clone())
        vst.length += 1
    assert torch.equal(torch.stack(got), want[len(PROMPT) + 4:]), "commit then decode is plain decode"
    rt.flush(vst)
    assert not rt.parked(vst)
    return f"self-check ok ({len(r['cases'])} cases, {r['rows']} rows); prompt = decode; commit then decode = decode"


def test_the_fp32_form():
    cfg, loaded, model, rt = build(torch.float32)
    gdn = model.sites[0].op
    assert gdn.norm.rows is D.gated_rows and gdn.beta_dtype == torch.float32 and "beta_dtype" not in gdn._options()
    _, _, b16, _ = build()
    assert b16.sites[0].op.norm.rows is None, "bf16 takes the shared bf16 reference"
    st = rt.new_state(MAX_LEN)
    lg = rt.prompt(st, PROMPT, head="all")
    assert all(st[k].dtype == torch.float32 for k in st.names()) and lg.dtype == torch.float32
    rb = rt.row_buffers(1)
    assert rb["hidden"].dtype == torch.float32
    st2 = rt.new_state(MAX_LEN)
    assert torch.equal(rt.prompt(st2, PROMPT, head="all"), lg), "deterministic"
    o = torch.randn(3, 32, dtype=torch.float32) * 3
    z = torch.randn(3, 32, dtype=torch.float32)
    w = torch.randn(32) * 0.1 + 1
    ref = (o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6) * w * torch.sigmoid(z))
    assert torch.allclose(D.gated_rows(o, z, w, 1e-6, True), ref, rtol=1e-6, atol=0), "no bf16 rounding in fp32"
    # the rotary in place on interleaved pairs, in fp32 and bf16, against the pairs turned out of place
    cs, sn = D.rope_table(cfg, 8, torch.float32)
    for dt in (torch.float32, torch.bfloat16):
        q = (torch.randn(8, 3, 24) * 2).to(dt)
        x = q.clone()
        D.host_rot(x, cs.to(dt), sn.to(dt), 8)
        pr = q[..., 8:].float().view(8, 3, 8, 2)
        c, s = cs.to(dt).float()[:, None], sn.to(dt).float()[:, None]
        want = torch.stack((pr[..., 0] * c - pr[..., 1] * s, pr[..., 1] * c + pr[..., 0] * s), -1).flatten(-2).to(dt)
        assert torch.equal(x[..., :8], q[..., :8]) and torch.equal(x[..., 8:], want), f"{dt}: the rotary in place"
    return f"fp32 prompt of {len(PROMPT)} rows, every section fp32"


def test_the_clamp():
    from tools import clamp_threshold as CT
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "e0.json")
        CT.main(["--limits", ",".join(str(x) for x in D.GATE_LIMITS), "--json", path])
        res = json.load(open(path))
    assert {r["L"]: r["g_star"] for r in res["limits"]} == D.GATE_LIMITS, res["limits"]
    assert all(r["verdict"] == "threshold" for r in res["limits"])
    g = torch.arange(1 << 16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).float()
    g = g[g.isfinite()]                                      # silu(-inf) is NaN on both sides
    u = torch.ones_like(g)
    for L, gs in D.GATE_LIMITS.items():
        a = D.act(g, u, torch.bfloat16, gs, L)
        b = ((g / (1.0 + torch.exp(-g))).to(torch.bfloat16).float().clamp(max=L) * u).to(torch.bfloat16).float()
        assert torch.equal(a, b), f"L={L}: the gate limit is the clamp after the activation in bf16"
        x = torch.linspace(-12, 12, 4001)
        f = D.act(x, x, torch.float32, gs, L)
        assert torch.equal(f, torch.nn.functional.silu(x).clamp(max=L) * x.clamp(-L, L)), f"L={L}: fp32's definition"
        assert (f.amax() > 0) and (torch.nn.functional.silu(x) > L).any()
    cfg, loaded, model, rt = build(gain=6.0)
    moe = model.sites[5].op                                   # layer 2: routed 4, shared 5
    x = torch.randn(9, cfg.hidden_size).to(torch.bfloat16) * 4
    step = moe.bind("block", None)[0]
    rows = torch.cat([step(None, x[i:i + 1]) for i in range(x.shape[0])])
    assert torch.equal(step(None, x), rows), "a block's rows are its one-row calls'"
    return f"{len(D.GATE_LIMITS)} limits, {g.numel()} bf16 gate values"


def test_capabilities_and_the_device():
    from engine.methods.serving import build as B
    cfg, loaded, model, rt = build()
    c = D.CAPS
    assert (c.caches, c.side_slots, c.shadow, c.joint_verify, c.side_lane, c.joint_plain, c.chat_first, c.head_mark,
            c.prompt_rows, c.reread_end) == (True, True, False, D.JOINT, False, D.JOINT, False, False, False, False)
    # ENG-607 round 4 D4a-G: the caches keep the grid, and neither the end read nor the prompt rows (R4-Dp-3)
    assert c.grid_only is True and not c.reread_end and not c.prompt_rows
    assert c.conductor == {"notes": False} and c.anchor_grid == model.chunk_rows and D.PREFILL_TOK_S == 1062.0
    fam = B.Family(label="lingsante", model_id="lingsante-3.1-air-vl", caps=c, manifest=lambda: None,
                   load=lambda *a: None, describe=lambda *a: model)
    B.check_caps(fam, rt, arch_side_slots=True)
    try:
        D.Parts(cfg, loaded, device="cuda", dtype=torch.float32)
    except ValueError as e:
        assert "bf16" in str(e)
    else:
        raise AssertionError("an fp32 description bound on a device whose kernels compute in bf16")
    assert {"mix.gdn", "route.topk", "mlp.experts", "attn.mla"} <= set(D.KERNELS)
    return "capabilities hold; a device takes bf16 only"


def test_the_device_binds_a_chunk_of_experts_in_one_grouped_call():
    """Round 4 P1 (host form): the device description's experts. An EXL3 bank's rows and blocks on
    tools/k_moe_clamp.pairs; its prompt chunk in one grouped call: a layer without a limit on the shared
    fn_prefill_kernels.moe_grouped (chunk=None, the op's bank branch), a layer with one on tools/k_moe_clamp.chunk with
    its pair; plain experts on `pairs` everywhere, the host's description as before. The device's own pieces (the
    router's kernel) are stood in: only the experts' binding is read here. SHARED "dense" named (round 4 D6's
    "bank" binding: tests/test_lingsante_shared.py 5)."""
    import types
    from tools import fn_kernels as FK
    from tools import k_moe_clamp as KM
    cfg = config_from_dict(TINY)
    loaded = D.host_loaded(cfg, release_tensors(cfg, 0, 3.0))
    model = D.describe(cfg, loaded, "cpu", MAX_LEN, list_keys=64, shared="dense")
    host = [s.op.experts for s in model.sites if type(s.op).__name__ == "MoE"]
    assert all(e.rows is D.pairs and e.chunk is D.pairs for e in host), "the host: `pairs` for rows and chunks"
    lim = {li: cfg.expert_limits[li] for li in range(cfg.num_hidden_layers) if not cfg.is_dense(li)}
    assert sorted(set(bool(v) for v in lim.values())) == [False, True], f"layers with and without a limit: {lim}"
    hp = D.Parts(cfg, loaded, "cpu", MAX_LEN, shared="dense")
    bare = object.__new__(FK.MoEBank)
    holder = types.SimpleNamespace(bank=lambda device: bare)       # the pack's holder (lfm2_moe/load.py ExpertsEXL3)

    def device_parts(experts):
        p = object.__new__(D.Parts)
        p.__dict__.update(hp.__dict__)
        p.cuda, p.router, p.experts = True, hp.router, experts
        return p
    for form in (holder, bare):
        p = device_parts({li: form for li in lim})
        for li, L in lim.items():
            ex = p.moe(li).experts
            assert ex.bank is bare and ex.rows is KM.pairs, (li, ex.rows)
            if L:
                assert ex.chunk is KM.chunk and ex.clamp == (D.GATE_LIMITS[L], L), (li, ex.chunk, ex.clamp)
                kind = "chunk"
            else:
                assert ex.chunk is None and ex.clamp is None, (li, ex.chunk, ex.clamp)
                kind = "fn_prefill_kernels.moe_grouped"
            assert ex.bind("chunk")[0].describe()["launches"] == [kind], (li, ex.bind("chunk")[0].describe())
            for regime in ("row", "block"):
                assert ex.bind(regime)[0].describe()["launches"] == ["rows"], (li, regime)
    plain = device_parts(loaded.experts)
    assert all(plain.moe(li).experts.chunk is D.pairs and plain.moe(li).experts.rows is D.pairs for li in lim)
    return (f"{len(lim)} MoE layers: a chunk in one grouped call (moe_grouped, or k_moe_clamp.chunk with the pair); "
            "plain experts and the host as before")


def test_the_split_latent_attention():
    """ENG-605 D3 on the host: the description with `mla="split"` (B1 moves the default once, in window C)."""
    from tools import k_mla_full as KF
    assert D.MLA == "split" and D.MLA_KINDS == ("rows", "split")
    cfg = config_from_dict(TINY)
    loaded = D.host_loaded(cfg, release_tensors(cfg, 0, 3.0))
    rows = D.describe(cfg, loaded, "cpu", MAX_LEN, list_keys=64, mla="rows")
    split = D.describe(cfg, loaded, "cpu", MAX_LEN, list_keys=64, mla="split")
    mla = [s.op for s in split.sites if type(s.op).__name__ == "AttnMLA"]
    assert mla and all(op.split and op.list_keys == 0 and op.cls_key == "mla" for op in mla)
    assert all(isinstance(op.G.split, KF._Host) and op.G.split.chunk == KF.CHUNK for op in mla)
    assert not any(getattr(s.op, "split", False) for s in rows.sites)
    rt, rr = Runtime(split, "cpu", MAX_LEN), Runtime(rows, "cpu", MAX_LEN)
    for regime in ("row", "block", "chunk"):
        assert rt.plan_digest(regime) != rr.plan_digest(regime), regime
    r = self_check(rt, PROMPT, log=lambda *a: None)
    assert r["ok"], r
    st, want = _decode(rt, PROMPT)
    pst = rt.new_state(MAX_LEN)
    assert torch.equal(rt.prompt(pst, PROMPT, head="all").float(), want), "the prompt pass's rows are the decode steps'"
    # a tree at a length past the list's 64 keys: its rows are its paths' decode rows
    long = [(5 * i + 1) % 60 for i in range(70)]
    tree = ([11, 50, 23, 5], [-1, 0, 0, 2])
    vst, _ = _decode(rt, long)
    got = rt.verify(*tree, vst)["logits"]
    for i, path in enumerate(([0], [0, 1], [0, 2], [0, 2, 3])):
        _, one = _decode(rt, long + [tree[0][j] for j in path])
        assert torch.equal(got[i], one[-1]), f"tree row {i} at length {len(long)}"
    _, base = _decode(rr, PROMPT)
    err = max(((want[i] - base[i]).norm() / base[i].norm()).item() for i in range(len(PROMPT)))
    assert err < 5e-2, err
    try:
        D.describe(cfg, loaded, "cpu", MAX_LEN, mla="tiled")
    except ValueError as e:
        assert "tiled" in str(e)
    else:
        raise AssertionError("an unknown mla kind was taken")
    return (f"{len(mla)} MLA layers on the path members; self-check ok ({len(r['cases'])} cases); prompt = decode; a "
            f"tree at length {len(long)}; logits against rows: worst rel {err:.1e}")


def test_the_stored_products_of_a_chunk_in_tiles():
    """ENG-605 round 4 P2 (host form): the dispatch of `dev_rows_tile` with both kernels stood in by the torch twin,
    the binding's record, the host description. The kernels' bits are compared on the device only."""
    from engine.methods.formats.bf16 import Plain
    from engine.models.hy4_flash import kernels as HK
    from tools import k_gemv_tile as KT
    assert D.STORED == "gemv" and D.STORED_KINDS == ("gemv", "tile")
    assert 33 < D.TILE_MIN_ROWS <= D.CHUNK_ROWS and len(D.STORED_TILE) == 2
    assert D.TILE_MAX_K == KT.KB_MAX == 4096
    calls = []
    real = HK.gemv, KT.gemv

    def g(x, w):
        calls.append(("gemv", x.shape[0]))
        return KT.reference(x, w)

    def t(x, w, tm=KT.TM, tn=KT.TN):
        calls.append(("tile", x.shape[0], (tm, tn)))
        return KT.reference(x, w)
    HK.gemv, KT.gemv = g, t
    try:
        w = (torch.randn(24, 40) * 0.1).half()
        for M in (1, 2, 32, 33, D.TILE_MIN_ROWS - 1, D.TILE_MIN_ROWS, 2048):
            x = torch.randn(M, 40).to(torch.bfloat16)
            for f32 in (False, True):
                want = KT.reference(x, w)
                want = want if f32 else want.to(x.dtype)
                for out in (None, torch.empty(M, 24, dtype=want.dtype)):
                    calls.clear()
                    y = D.dev_rows_tile(x, w, out=out, f32=f32)
                    tiled = M >= D.TILE_MIN_ROWS
                    assert calls == ([("tile", M, D.STORED_TILE)] if tiled else [("gemv", M)]), (M, calls)
                    assert y.dtype == want.dtype and torch.equal(y, want) and (out is None or y is out), (M, f32)
        # the guard: past one step of the K loop every call is gemv's, whatever its rows
        for Kc in (D.TILE_MAX_K - 1, D.TILE_MAX_K, D.TILE_MAX_K + 1, 5000):
            wk = (torch.randn(8, Kc) * 0.05).half()
            for M in (1, 33, D.TILE_MIN_ROWS, 130):
                x = torch.randn(M, Kc).to(torch.bfloat16)
                for f32 in (False, True):
                    want = KT.reference(x, wk)
                    want = want if f32 else want.to(x.dtype)
                    calls.clear()
                    y = D.dev_rows_tile(x, wk, f32=f32)
                    tiled = M >= D.TILE_MIN_ROWS and Kc <= D.TILE_MAX_K
                    assert calls == ([("tile", M, D.STORED_TILE)] if tiled else [("gemv", M)]), (Kc, M, calls)
                    assert y.dtype == want.dtype and torch.equal(y, want), (Kc, M, f32)
    finally:
        HK.gemv, KT.gemv = real
    kern = {f.__qualname__: Plain(rows=f, rows_max=D.ANY_ROWS).bind(w, "chunk").scalars["rows_kernel"]
            for f in (D.dev_rows, D.dev_rows_tile)}
    assert kern == {"dev_rows": "dev_rows", "dev_rows_tile": "dev_rows_tile"}, kern
    cfg = config_from_dict(TINY)
    loaded = D.host_loaded(cfg, release_tensors(cfg, 0, 3.0))
    a = Runtime(D.describe(cfg, loaded, "cpu", MAX_LEN, list_keys=64, stored="tile"), "cpu", MAX_LEN)
    b = Runtime(D.describe(cfg, loaded, "cpu", MAX_LEN, list_keys=64), "cpu", MAX_LEN)
    for regime in ("row", "block", "chunk"):
        assert a.plan_digest(regime) == b.plan_digest(regime), regime
    try:
        D.describe(cfg, loaded, "cpu", MAX_LEN, stored="tiled")
    except ValueError as e:
        assert "tiled" in str(e)
    else:
        raise AssertionError("an unknown stored kind was taken")
    return (f"from {D.TILE_MIN_ROWS} rows on the tile {D.STORED_TILE}, fewer on gemv; past K {D.TILE_MAX_K} on gemv; "
            "the digest names the kernel; the host unchanged")


def test_the_query_tiled_prompt_program():
    """ENG-605 round 4 P4 on the host: the description with `mla="split", mla_tile=t` against `mla="split"` (whatever
    describe.MLA is: the option names the split kernel's prompt program)."""
    from tools import k_mla_full as KF
    assert D.MLA_TILE == 2 and D.MLA_TILES == (0, 2, 3)
    cfg = config_from_dict(TINY)
    loaded = D.host_loaded(cfg, release_tensors(cfg, 0, 3.0))
    base = D.describe(cfg, loaded, "cpu", MAX_LEN, mla="split", mla_tile=0)
    rb = Runtime(base, "cpu", MAX_LEN)
    long = [(7 * i + 3) % 60 for i in range(90)]
    st_b = rb.new_state(MAX_LEN)
    want = rb.prompt(st_b, long, head="all").float()
    _, dec_b = _decode(rb, long[:20])
    out = []
    for t in (2, 3):
        m = D.describe(cfg, loaded, "cpu", MAX_LEN, mla="split", mla_tile=t)
        mla = [s.op for s in m.sites if type(s.op).__name__ == "AttnMLA"]
        assert mla and all(isinstance(op.G.split, KF._Host) and op.G.split.tile == t
                           and op.G.chunk_launch == f"split_q{t}" for op in mla), t
        rt = Runtime(m, "cpu", MAX_LEN)
        assert rt.plan_digest("chunk") != rb.plan_digest("chunk"), t
        assert rt.plan_digest("row") == rb.plan_digest("row") and rt.plan_digest("block") == rb.plan_digest("block"), t
        launches = json.dumps(P.compile(m, "chunk").describe())
        assert f'"split_q{t}"' in launches and '"split_q' not in json.dumps(P.compile(base, "chunk").describe())
        st = rt.new_state(MAX_LEN)
        got = rt.prompt(st, long, head="all").float()
        assert torch.equal(got.view(torch.int32), want.view(torch.int32)), f"tile {t}: the prompt's rows"
        for (k, a), (_, b) in zip(sorted(st.sections().items()), sorted(st_b.sections().items())):
            assert torch.equal(a, b), (t, k)
        for (n, a, _), (_, b, _) in zip(sorted(st.views(), key=lambda v: v[0]), sorted(st_b.views(), key=lambda v: v[0])):
            assert torch.equal(a, b), (t, n)
        _, dec = _decode(rt, long[:20])
        assert torch.equal(dec.view(torch.int32), dec_b.view(torch.int32)), f"tile {t}: decode"
        out.append(t)
    for bad in ({"mla": "rows", "mla_tile": 3}, {"mla": "split", "mla_tile": 1}, {"mla": "split", "mla_tile": 4},
                {"mla": "split", "mla_tile": 5}):
        try:
            D.describe(cfg, loaded, "cpu", MAX_LEN, **bad)
        except ValueError as e:
            assert "mla_tile" in str(e), (bad, e)
        else:
            raise AssertionError(f"{bad} was taken")
    if D.MLA == "rows":
        try:
            D.describe(cfg, loaded, "cpu", MAX_LEN, mla_tile=2)
        except ValueError as e:
            assert "split" in str(e)
        else:
            raise AssertionError("a tile on the rows kernel was taken")
    # the default follows the kernel: an explicit "rows" never meets a tile, "split" takes MLA_TILE
    old = D.MLA_TILE
    try:
        D.MLA_TILE = 3
        rows = D.describe(cfg, loaded, "cpu", MAX_LEN, mla="rows")
        assert not any(getattr(s.op, "split", False) for s in rows.sites)
        sp = [s.op for s in D.describe(cfg, loaded, "cpu", MAX_LEN, mla="split").sites
              if type(s.op).__name__ == "AttnMLA"]
        assert sp and all(op.G.split.tile == 3 for op in sp)
    finally:
        D.MLA_TILE = old
    return (f"tiles {out}: a {len(long)}-row prompt's rows, state and 20 decode steps equal split's; the prompt plan "
            "names split_q<tile>, row and block plans unchanged; rows and unknown tiles refused")


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
