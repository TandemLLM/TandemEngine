"""ENG-607 round 4 D5b: the DSpark probe's parts on the host (engine/methods/ops/tap.py, engine/methods/
dspark_draft_only.py, tools/dspark_family_probe.py), on LingSante's tiny model (tests/families/lingsante.py) and a
made-up DSpark checkpoint in the legacy export's layout (inclusionAI/Ling-3.0-flash-dspark's config keys).

  1  the name-coverage list: every tensor a module tensor or a named role, its shape checked; an extra tensor is
     unmapped, a wrong shape or a missing tensor is reported; the legacy layout reads as the module's config, a
     config with its own dflash_config passes unchanged; with DSPARK_VENDOR (a folder with the vendor's config.json
     and tensors.json) the real header covers                                        test_the_name_coverage_list
  2  taps change nothing: the tapped description's greedy tokens and every step's logits equal the untapped one's
     to the bit, before and after window C's flip; the untapped plans' digests are those of the description; the
     stream entering layer 0 is the embedding's rows; a prompt cut in two gives the same tap rows (R)
                                                                                    test_taps_change_nothing
  3  the draft-only block equals a reference written from the trainer's definitions (every row predicts p+j+1, the
     sequential Markov bias from the anchor, the confidence on [hidden, latent]), tokens equal and confidences within
     1e-5 in fp32; the anchored control reads rows 1..                         test_the_block_against_its_definition
  4  the rounds: accepted prefix, tokens a round with the bonus, the next anchor, the cuts ("first", "prod", k = 0),
     and the composed ratio on a hand example                                         test_the_rounds_and_the_cuts
  5  the verdict as rule.md writes it: PASS by the mean, PASS by the ratio, FAIL, VOID (taps, Z), UNDECIDED, flags
                                                                                                test_the_verdict
  6  the whole run on the tiny model and the made-up checkpoint: every arm, cut and control, the taps check, the
     limits, and the same record twice                                                         test_the_whole_run
  7  the 27B's DSpark keeps its defaults                                             test_the_27b_defaults_stay

CPU, no Triton. Run: [DSPARK_VENDOR=<dir>] python tests/test_dspark_family_probe.py
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

import dspark_family_probe as PR  # noqa: E402
from engine.methods import dspark_draft_only as DO  # noqa: E402
from engine.methods.ops.tap import Tap, TapSink, tapped  # noqa: E402
from engine.methods.passes import plan as PL  # noqa: E402
from engine.methods.passes.runtime import Runtime  # noqa: E402
from engine.methods.serving.serving import Serving  # noqa: E402
from engine.models.lingsante import describe as D  # noqa: E402
from families import lingsante as FL  # noqa: E402

ML = 256
BEFORE = {"mla": "rows", "shared": "dense", "stored": "gemv"}
AFTER = {"mla": "split", "shared": "bank", "stored": "tile"}
#: the vendor's config keys (inclusionAI/Ling-3.0-flash-dspark at d60b0e12), at the tiny model's sizes
LEGACY = {"architectures": ["LingDSparkModel"], "model_type": "qwen3", "block_size": 8,
          "confidence_head_with_markov": True, "enable_confidence_head": True, "head_dim": 16, "hidden_size": 64,
          "intermediate_size": 96, "layer_types": ["full_attention"] * 2, "markov_head_type": "vanilla",
          "markov_rank": 8, "mask_token_id": 127, "num_attention_heads": 4, "num_hidden_layers": 2,
          "num_key_value_heads": 4, "rms_norm_eps": 1e-6, "rope_parameters": {"rope_theta": 6000000.0,
                                                                             "rope_type": "default"},
          "rope_theta": 6000000, "sliding_window": None, "target_layer_ids": [0, 1, 2], "vocab_size": 128}


def fake_checkpoint(folder: str, dtype=torch.bfloat16, seed: int = 0, extra: dict | None = None,
                    drop: str | None = None, raw: dict | None = None) -> str:
    raw = dict(raw or LEGACY)
    cfg = DO.DSparkConfig(DO.config_dict(raw))
    g = torch.Generator().manual_seed(seed)
    w = {}
    for name, shape in cfg.expected_tensors().items():
        if name.endswith("norm.weight"):
            t = 1.0 + 0.05 * torch.randn(shape, generator=g)
        elif name.endswith("bias"):
            t = 0.1 * torch.randn(shape, generator=g)
        else:
            t = torch.randn(shape, generator=g) / math.sqrt(shape[-1])
        w[name] = t
    w["embed_tokens.weight"] = torch.randn(cfg.vocab_size, cfg.hidden_size, generator=g)
    w["lm_head.weight"] = torch.randn(cfg.vocab_size, cfg.hidden_size, generator=g) / math.sqrt(cfg.hidden_size)
    w.update(extra or {})
    if drop:
        w.pop(drop)
    os.makedirs(folder, exist_ok=True)
    save_file({k: v.to(dtype).contiguous() for k, v in w.items()}, os.path.join(folder, "model.safetensors"))
    with open(os.path.join(folder, "config.json"), "w") as f:
        json.dump(raw, f)
    return folder


def _fam(form: dict, **over):
    return FL.family(describe=lambda L, max_len: D.describe(FL.config(), L, "cpu", max_len, **form), **over)


def _prompt(n: int, seed: int) -> list:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1, FL.VOCAB - 2, (n,), generator=g).tolist()


# ------------------------------------------------------------------ 1
def test_the_name_coverage_list():
    with tempfile.TemporaryDirectory() as d:
        ok = DO.coverage(DO.read_config(fake_checkpoint(d + "/a")), DO.header(d + "/a"))
        assert ok["ok"] and ok["module_tensors"] == len(ok["tensors"]) - 2
        assert ok["roles"] == {"noise embedding": "embed_tokens.weight", "draft head": "lm_head.weight"}
        extra = DO.coverage(DO.read_config(d + "/a"),
                            DO.header(fake_checkpoint(d + "/b", extra={"layers.0.attn_gate.weight": torch.ones(4)})))
        assert not extra["ok"] and extra["unmapped"] == ["layers.0.attn_gate.weight"]
        bad = DO.coverage(DO.read_config(d + "/a"),
                          DO.header(fake_checkpoint(d + "/c", extra={"fc.weight": torch.ones(64, 128)})))
        assert not bad["ok"] and bad["shape_mismatch"] == ["fc.weight"]
        gone = DO.coverage(DO.read_config(d + "/a"),
                           DO.header(fake_checkpoint(d + "/e", drop="markov_head.markov_w2.weight")))
        assert not gone["ok"] and gone["missing"] == ["markov_head.markov_w2.weight"]
        try:
            DO.load(d + "/b", "cpu")
            raise AssertionError("an unmapped tensor loaded")
        except ValueError as e:
            assert "attn_gate" in str(e)
    real = dict(LEGACY, hidden_size=2560, head_dim=128, intermediate_size=6144, markov_rank=256, num_attention_heads=32,
                num_key_value_heads=32, num_hidden_layers=5, layer_types=["full_attention"] * 5, mask_token_id=156892,
                target_layer_ids=[1, 11, 23, 29, 35], vocab_size=157184)
    c = DO.DSparkConfig(DO.config_dict(real))
    assert (c.block_size, c.mask_token_id, c.target_layer_ids, c.rope_theta, c.rope_type) == \
        (8, 156892, [1, 11, 23, 29, 35], 6e6, "default")
    assert (c.markov_rank, c.enable_confidence_head, c.confidence_head_with_markov) == (256, True, True)
    assert c.expected_tensors()["confidence_head.proj.weight"] == (1, 2560 + 256)
    own = {"dflash_config": {"mask_token_id": 5, "target_layer_ids": [1]}, "block_size": 7}
    assert DO.config_dict(own) is own
    vendor = os.environ.get("DSPARK_VENDOR")
    if vendor:
        with open(os.path.join(vendor, "config.json")) as f:
            vc = DO.DSparkConfig(DO.config_dict(json.load(f)))
        with open(os.path.join(vendor, "tensors.json")) as f:
            shapes = {k: v["shape"] for k, v in json.load(f).items()}
        cov = DO.coverage(vc, shapes)
        assert cov["ok"] and len(shapes) == 64 and cov["module_tensors"] == 62, cov


# ------------------------------------------------------------------ 2
def test_taps_change_nothing():
    keys = ["in0", "in1", "in2", "in3"]
    for form in (BEFORE, AFTER):
        base = D.describe(FL.config(), FL.loaded(), "cpu", ML, **form)
        before = {r: PL.compile(base, r, "cpu").digest() for r in ("row", "block", "chunk")}
        m = tapped(base, {2 * int(k[2:]): k for k in keys})
        assert [type(p).__name__ for p in m.sites[0].pre] == ["ImageRows", "Tap"]
        assert all(isinstance(m.sites[2 * L].pre[-1], Tap) for L in range(4)) and not base.sites[2].pre
        assert {r: PL.compile(base, r, "cpu").digest() for r in before} == before
        assert all(PL.compile(m, r, "cpu").digest() != before[r] for r in before)
        fam = _fam(form, graphs=lambda: False)
        s1 = Serving(Runtime(m, "cpu", ML), ML, fam, FL.config())
        s0 = Serving(Runtime(base, "cpu", ML), ML, fam, FL.config())
        sink = TapSink(keys, ML, FL.config().hidden_size)
        ids = _prompt(19, 1)
        a, la = PR.generate(s1, ids, 14, (), sink, logits=True)
        b, lb = PR.generate(s0, ids, 14, (), None, logits=True)
        assert a == b and len(la) == len(lb) == 14 and all(torch.equal(x, y) for x, y in zip(la, lb))
        n = len(ids) + len(a) - 1
        assert all(sink.hi[k] == n for k in keys)
        emb = next(iter(m.embed.weights().values()))
        seq = torch.tensor(ids + a[:-1])
        assert torch.equal(sink.get("in0", 0, n), emb[seq])
        assert not torch.equal(sink.get("in1", 0, n), sink.get("in0", 0, n))
        # the same prompt in two prompt passes: the tap rows of the cut do not move (every op R)
        cut = TapSink(keys, ML, FL.config().hidden_size)
        s1.restart()
        s1.st.taps = cut
        s1.forward(torch.tensor(ids[:11]), 0)
        s1.forward(torch.tensor(ids[11:]), 11, prompt=True)
        s1.st.taps = None
        assert all(torch.equal(cut.get(k, 0, len(ids)), sink.get(k, 0, len(ids))) for k in keys)
    try:
        sink.put("in0", ML - 1, torch.zeros(2, FL.config().hidden_size, dtype=torch.bfloat16))
        raise AssertionError("a write past the sink")
    except ValueError:
        pass


# ------------------------------------------------------------------ 3
def _reference(cfg, w, feats, gen_ids, p, layout="draft_only"):
    """The trainer's definitions in plain torch, fp32: context rows 0..p-1 fused, the block [anchor, MASK..] at
    p.., non-causal, every row (or rows 1..) through the head, the sequential Markov bias, the confidence."""
    eps, H, nh, hd = cfg.rms_norm_eps, cfg.hidden_size, cfg.num_attention_heads, cfg.head_dim

    def rms(x, wt):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * wt

    def rope(x, pos):
        inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        f = pos.float()[:, None] * inv[None]
        cos, sin = torch.cat([f, f], -1).cos(), torch.cat([f, f], -1).sin()
        a, b = x.chunk(2, -1)
        return x * cos[:, None] + torch.cat([-b, a], -1) * sin[:, None]
    ctx = rms(feats[:p] @ w["fc.weight"].T, w["hidden_norm.weight"])
    B = cfg.block_size
    ids = torch.tensor([gen_ids[p]] + [cfg.mask_token_id] * (B - 1))
    pos = torch.arange(p, p + B)
    h = w["embed_tokens.weight"][ids]
    for i in range(cfg.num_hidden_layers):
        q_ = f"layers.{i}."
        x = rms(h, w[q_ + "input_layernorm.weight"])
        q = rope(rms((x @ w[q_ + "self_attn.q_proj.weight"].T).view(B, nh, hd), w[q_ + "self_attn.q_norm.weight"]), pos)
        kb = rope(rms((x @ w[q_ + "self_attn.k_proj.weight"].T).view(B, nh, hd), w[q_ + "self_attn.k_norm.weight"]),
                  pos)
        vb = (x @ w[q_ + "self_attn.v_proj.weight"].T).view(B, nh, hd)
        kc = rope(rms((ctx @ w[q_ + "self_attn.k_proj.weight"].T).view(p, nh, hd), w[q_ + "self_attn.k_norm.weight"]),
                  torch.arange(p))
        vc = (ctx @ w[q_ + "self_attn.v_proj.weight"].T).view(p, nh, hd)
        k, v = torch.cat([kc, kb]), torch.cat([vc, vb])
        att = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(hd)
        o = torch.einsum("hqk,khd->qhd", att.softmax(-1), v).reshape(B, nh * hd)
        h = h + o @ w[q_ + "self_attn.o_proj.weight"].T
        x = rms(h, w[q_ + "post_attention_layernorm.weight"])
        h = h + (F.silu(x @ w[q_ + "mlp.gate_proj.weight"].T) * (x @ w[q_ + "mlp.up_proj.weight"].T)) @ \
            w[q_ + "mlp.down_proj.weight"].T
    h = rms(h, w["norm.weight"])
    rows = h if layout == "draft_only" else h[1:]
    logits = rows @ w["lm_head.weight"].T
    toks, lats, prev = [], [], gen_ids[p]
    for j in range(rows.shape[0]):
        lat = w["markov_head.markov_w1.weight"][prev]
        prev = int((logits[j] + w["markov_head.markov_w2.weight"] @ lat).argmax())
        toks.append(prev)
        lats.append(lat)
    z = torch.cat([rows, torch.stack(lats)], -1) @ w["confidence_head.proj.weight"].T + w["confidence_head.proj.bias"]
    return toks, torch.sigmoid(z[:, 0]).tolist()


def test_the_block_against_its_definition():
    with tempfile.TemporaryDirectory() as d:
        snap = fake_checkpoint(d + "/f", dtype=torch.float32, seed=3)
        cfg, w = DO.load(snap, "cpu")
        assert w["fc.weight"].dtype == torch.bfloat16      # load_weights' dtype
        w = {k: v.float() for k, v in w.items()}
        g = torch.Generator().manual_seed(5)
        n = 40
        feats = torch.randn(n, 3 * 64, generator=g)
        gen_ids = torch.randint(0, 126, (n,), generator=g).tolist()
        for layout in DO.LAYOUTS:
            dr = DO.DraftOnly(cfg, w, DO.own_embed(w), DO.own_head(w), layout=layout)
            assert dr.proposals == (8 if layout == "draft_only" else 7)
            ctx = DO.Context(dr.m, n)
            ctx.extend(feats[:17], torch.arange(17))
            ctx.extend(feats[17:], torch.arange(17, n))
            for p in (1, 9, 23, 31):
                toks, conf = dr.propose(ctx.kv(p), gen_ids[p], p)
                rt, rc = _reference(cfg, w, feats, gen_ids, p, layout)
                assert toks == rt, (layout, p, toks, rt)
                assert len(conf) == len(rc) and max(abs(a - b) for a, b in zip(conf, rc)) < 1e-5
        off = DO.DraftOnly(cfg, w, DO.own_embed(w), DO.own_head(w), markov="off")
        assert len(off.propose(ctx.kv(9), gen_ids[9], 9)[0]) == 8


# ------------------------------------------------------------------ 4
def test_the_rounds_and_the_cuts():
    P, gen = 10, list(range(100, 140))                 # g[p] at position P + i
    oracle = lambda p: ([gen[p + 1 + j - P] for j in range(8)], [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
    r = PR.walk(oracle, gen, P, 8, "none", None)
    assert [x[0] for x in r] == [10, 19, 28, 37] and all(x[1] == 8 and x[3] == 9 for x in r)
    assert r[-1][0] + 8 <= P + len(gen) - 1
    wrong = lambda p: ([0] * 8, None)
    r = PR.walk(wrong, gen, P, 8, "first", 0.5)
    assert all(x[1] == 0 and x[3] == 1 for x in r) and [x[0] for x in r[:3]] == [10, 11, 12]
    assert DO.cut([0.9, 0.8, 0.7, 0.6, 0.5, 0.4], 6, "first", 0.55) == 4
    assert DO.cut([0.9, 0.8, 0.7, 0.6], 4, "prod", 0.6) == 2          # 0.9, 0.72, 0.504
    assert DO.cut([0.05, 0.9], 2, "first", 0.1) == 0 and DO.cut(None, 8, "first", 0.9) == 8
    r = PR.walk(oracle, gen, P, 8, "first", 0.55)                      # kept 4: accepted 4, tokens 5
    assert all(x[2] == 4 and x[3] == 5 for x in r) and r[1][0] == 15
    price = {"class": lambda p: 4, "plain": lambda c: 20.0, "chain": lambda rows, c: 20.0 + 2.0 * rows}
    s = PR.summarize({"prose": [(10, 8, 8, 9), (19, 0, 0, 1)]}, price, {0: 0.0, 9: 1.0, 1: 0.5}, 10.0)["prose"]
    # round 1: 10 + 0 + chain[9] 38 = 48; round 2: 10 + ctx[9] 1 + plain 20 = 31; plain time 10 tokens x 20 = 200
    assert (s["rounds"], s["tokens"], s["mean"], s["spec_ms"], s["plain_ms"]) == (2, 10, 5.0, 79.0, 200.0)
    assert abs(s["ratio"] - 200 / 79) < 1e-4 and s["rows_mean"] == 5.0


# ------------------------------------------------------------------ 5
def _rec(means: dict, ratio=None, dms=14.0, z=1.0, taps=True, prices=True, ctx=0.0):
    def by(m):
        return {c: {"mean": m[c], "ratio": ratio} for c in PR.CLASSES}
    arms = {n: {"draft_ms": dms if n in ("A1", "A3") else dms * 11.4 / 14.1, "context_round_ms": ctx,
                "cuts": {"none": by(means), "first@0.5": by(means)}} for n in PR.ARMS}
    return {"self_check_ok": True, "taps_check": {"equal": taps}, "prices": {} if prices else None, "arms": arms,
            "controls": {"Z": {n: {c: {"mean": z} for c in PR.CLASSES} for n in PR.ARMS}}}


def test_the_verdict():
    low = {"prose": 2.0, "code": 3.0, "tool": 3.5}
    assert PR.verdict(_rec({"prose": 2.0, "code": 4.0, "tool": 3.0}))["verdict"] == "PASS"
    assert PR.verdict(_rec(low, ratio=1.15))["verdict"] == "PASS"
    v = PR.verdict(_rec(low, ratio=1.1))
    assert v["verdict"] == "FAIL" and "dropped" in v["why"][-1]
    assert PR.verdict(_rec(low, ratio=1.1, taps=False))["verdict"] == "VOID"
    assert PR.verdict(_rec(low, z=3.0))["verdict"] == "VOID"
    # draft time outside its window: the tok/s clause passes nothing and the mean clause decides alone (rule.md 4)
    u = PR.verdict(_rec(low, ratio=2.0, dms=30.0))
    assert u["verdict"] == "FAIL" and any("needs verification" in f for f in u["flags"])
    assert all(a["tok_s_decided"] and a["best_ratio"] is None and not a["pass"] for a in u["arms"].values())
    assert PR.verdict(_rec({"prose": 2.0, "code": 4.5, "tool": 3.0}, dms=30.0))["verdict"] == "PASS"
    assert PR.verdict(_rec(low, ratio=2.0, prices=False))["verdict"] == "UNDECIDED"   # no price file: not a miss
    # the window is on rule.md 2's draft_ms: propose() plus the context rows the round adds
    assert PR.verdict(_rec(low, ratio=2.0, dms=14.0, ctx=1.0))["verdict"] == "PASS"
    c = PR.verdict(_rec(low, ratio=2.0, dms=14.0, ctx=8.0))                           # 22.0 and 19.3 ms
    assert c["verdict"] == "FAIL" and len([x for x in c["flags"] if "outside" in x]) == 4
    assert c["arms"]["A1"]["draft_round_ms"] == 22.0
    # a mean above the card passes nothing before the hand check
    f = PR.verdict(_rec({"prose": 6.0, "code": 7.0, "tool": 3.0}))
    assert f["verdict"] == "NEEDS_VERIFICATION" and len([x for x in f["flags"] if "above the card" in x]) == 8
    assert all(not a["pass"] and a["needs_verification"] for a in f["arms"].values())
    g = PR.verdict(_rec({"prose": 6.0, "code": 4.5, "tool": 3.0}))                    # code 4.5 passes, unflagged
    assert g["verdict"] == "PASS" and len([x for x in g["flags"] if "above the card" in x]) == 4
    assert PR.verdict(_rec({"prose": 6.0, "code": 3.0, "tool": 3.0}, ratio=1.2))["verdict"] == "PASS"
    assert PR.verdict({"self_check_ok": False})["verdict"] == "VOID"


# ------------------------------------------------------------------ 6
def test_the_whole_run():
    with tempfile.TemporaryDirectory() as d:
        snap = fake_checkpoint(d + "/g", seed=7)
        prompts = [{"name": f"{c}-{i}", "class": c, "ids": _prompt(9 + 3 * i, 20 + i + 7 * k)}
                   for k, c in enumerate(PR.CLASSES) for i in range(2)]
        doc = {"0": {"chain": {str(r): 10.0 + r for r in range(1, 33)}, "plain": {"1": 10.0}}, "measured": "made up"}
        fam = _fam(AFTER)
        recs = [PR.run(fam, d, snap, prompts, gen=24, max_len=ML, check=2, warm=2, price_doc=doc, ends=(),
                       device="cpu", log=lambda *a: None) for _ in range(2)]
        rec = recs[0]
        assert rec["coverage"]["ok"] and rec["self_check_ok"] and rec["taps_check"]["equal"]
        assert len(rec["taps_check"]["prompts"]) == 2
        assert set(rec["arms"]) == set(PR.ARMS) and len(rec["arms"]["A1"]["cuts"]) == len(PR.CUTS)
        for a in rec["arms"].values():
            for by in a["cuts"].values():
                assert set(by) == set(PR.CLASSES) and all(v["rounds"] > 0 and 1 <= v["mean"] <= 9 for v in by.values())
                assert all("ratio" in v for v in by.values())
        assert set(rec["controls"]["Z"]) == set(PR.ARMS) and set(rec["controls"]["L"]) == set(PR.CLASSES)
        assert set(rec["draft_parts_ms"]) == set(PR.ARMS) and \
            all(set(v) == {"block", "head", "markov_conf"} for v in rec["draft_parts_ms"].values())
        assert rec["verdict"]["verdict"] in ("PASS", "FAIL", "VOID", "UNDECIDED", "NEEDS_VERIFICATION")
        assert all(a["context_round_ms"] is not None and a["context_round_ms"] >= 0 for a in rec["arms"].values())
        lim = rec["limits"]
        assert lim["graphs"] is False and lim["taps"] == ["in0", "in1", "in2", "in3"] and lim["block"] == 8
        strip = lambda r: {k: v for k, v in r.items()
                           if k not in ("draft_ms", "draft_parts_ms", "context_ms", "arms", "verdict", "self_check")}
        assert strip(recs[0]) == strip(recs[1])
        assert {n: {c: v["mean"] for c, v in a["cuts"]["none"].items()} for n, a in recs[0]["arms"].items()} == \
            {n: {c: v["mean"] for c, v in a["cuts"]["none"].items()} for n, a in recs[1]["arms"].items()}
        bad = fake_checkpoint(d + "/h", extra={"extra.weight": torch.ones(2)})
        stop = PR.run(fam, d, bad, prompts, gen=8, max_len=ML, ends=(), device="cpu", log=lambda *a: None)
        assert stop["verdict"]["verdict"] == "STOP" and stop["coverage"]["unmapped"] == ["extra.weight"]


# ------------------------------------------------------------------ 7
def test_the_27b_defaults_stay():
    import inspect
    from engine.drafters import dspark
    assert dspark.DEFAULT_REPO == "Doopeworld/Qwen3.8-27B-DSpark-vLLM"
    sig = inspect.signature(dspark.DSparkDrafter.__init__)
    assert (sig.parameters["markov"].default, sig.parameters["tap"].default, sig.parameters["block"].default) == \
        (True, "output", None)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
