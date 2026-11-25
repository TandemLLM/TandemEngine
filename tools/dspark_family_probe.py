"""The DSpark probe (ENG-607 round 4 D5b): does a DSpark drafter trained on another trunk propose for a family served
from its description? Accepted tokens a round on prose, code and tool calls, both tap conventions, the drafter's own
embedding and head against the target's, and confidence cuts. The pass rule is the record's
(ling3-serve/round4/D5b/rule.md), written before any run; `verdict` applies it as written.

    python tools/dspark_family_probe.py coverage --draft SNAPSHOT [--out FILE]
    python tools/dspark_family_probe.py coverage --config CONFIG.json --header TENSORS.json [--out FILE]
        the name-coverage list (engine/methods/dspark_draft_only.py `coverage`); exit 1 when a tensor is unmapped,
        a shape differs or one the module expects is missing: stop there, no device time
    python tools/dspark_family_probe.py run --family MOD:ATTR --model PACK --draft SNAPSHOT --prompts FILE --out FILE
        [--gen 256] [--max-len 8192] [--check 2] [--warm 20] [--prices FILE]
        the target's greedy continuations on the generic serving object with pre-site taps (graphs off, the taps are
        host writes), the rounds of every arm, the composed tok/s with a price file, the verdict

HOW A ROUND IS SCORED (rule.md section 2). The target's greedy tokens g at positions P .. (P the prompt's length) and
its tap rows for every position are taken once. A round at anchor p reads the context rows 0 .. p-1 and the anchor
g[p] and proposes d_0 .. (draft-only: d_j for p+1+j); accepted a is the longest prefix equal to g; the round yields
a + 1 tokens and the next anchor is p + a + 1. A round's draft depends only on p (the context is the target's own
rows), so each arm drafts a position once and every cut's walk reads the same drafts.

WHERE THE TAPS SIT. "Entering layer L" is the stream before layer L's first site. The description's sites are taken
as num_hidden_layers equal groups (refused otherwise). Convention "output": tap k = entering layer k+1 (the trainer's
`TargetFeatureSpec`); "entry": tap k = entering layer k.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import torch  # noqa: E402

from engine.methods import dspark_draft_only as DO  # noqa: E402

CUTS = [("none", None)] + [(f, round(c / 10, 1)) for f in ("first", "prod") for c in range(1, 10)]
CLASSES = ("prose", "code", "tool")
#: rule.md section 3 and 4, as written there
RULE = {"mean": 4.0, "ratio": 1.15, "draft_ms_model": {"own": 14.1, "target": 11.4}, "x": 1.5,
        "card_max": 6.57, "prose_flag": 5.88}
ARMS = {"A1": ("output", "own"), "A2": ("output", "target"), "A3": ("entry", "own"), "A4": ("entry", "target")}


# ------------------------------------------------------------------ the target with taps
def layer_sites(model, n_layers: int) -> int:
    n = len(model.sites)
    if n_layers < 1 or n % n_layers:
        raise ValueError(f"{n} sites are not {n_layers} equal layer groups")
    return n // n_layers


def tap_plan(ids, convention: str) -> list:
    """The stream keys ("in<L>": entering layer L) a convention reads for tap ids `ids`, in their order."""
    if convention not in ("output", "entry"):
        raise ValueError(f"convention 'output' or 'entry', not {convention!r}")
    return [f"in{int(k) + (1 if convention == 'output' else 0)}" for k in ids]


def streams(ids) -> list:
    return sorted({k for c in ("output", "entry") for k in tap_plan(ids, c)}, key=lambda s: int(s[2:]))


def tapped_family(family, keys):
    """The family's record with its description tapped at `keys` and its graphs off."""
    from engine.methods.ops.tap import tapped

    def describe(cfg, loaded, device, max_len):
        m = family.describe(cfg, loaded, device, max_len)
        spl = layer_sites(m, int(cfg.num_hidden_layers))
        return tapped(m, {int(k[2:]) * spl: k for k in keys})
    return dataclasses.replace(family, describe=describe, graphs=lambda: False)


@torch.no_grad()
def generate(srv, ids, n: int, ends=(), sink=None, logits=False):
    """Greedy: the prompt `ids`, then up to `n` tokens (stopping after an end id). -> (tokens, [step logits])."""
    srv.restart()
    srv.st.taps = sink
    if sink is not None:
        sink.reset()
    lg = srv.forward(torch.tensor(ids), 0)
    out, keep, pos = [], [], len(ids)
    while len(out) < n:
        if logits:
            keep.append(lg.view(-1).clone())
        t = int(lg.view(-1).argmax())
        out.append(t)
        if t in ends or len(out) == n:
            break
        lg = srv.forward(torch.tensor([t]), pos)
        pos += 1
    srv.st.taps = None
    return out, keep


# ------------------------------------------------------------------ the rounds
def walk(draft_at, gen: list, P: int, k_max: int, form: str, c):
    """One cut's rounds over a continuation: [(p, accepted, kept, tokens)]."""
    rounds, p, end = [], P, P + len(gen) - 1
    while p + k_max <= end:
        toks, conf = draft_at(p)
        a = 0
        while a < k_max and toks[a] == gen[p + 1 + a - P]:
            a += 1
        k = DO.cut(conf, k_max, form, c if c is not None else 0.0)
        acc = min(a, k)
        rounds.append((p, a, k, acc + 1))
        p += acc + 1
    return rounds


class Arm:
    """One arm's drafts for one continuation, each anchor position drafted once (timed)."""

    def __init__(self, drafter, feats, n_rows: int, gen: list, P: int, sync, zero: bool = False):
        self.d, self.gen, self.P, self.sync = drafter, gen, P, sync
        self.ctx = DO.Context(drafter.m, n_rows)
        f = feats(0, n_rows)
        if zero:
            f = torch.zeros_like(f)
        for a in range(0, n_rows, 512):
            b = min(a + 512, n_rows)
            self.ctx.extend(f[a:b], torch.arange(a, b, device=drafter.m.device))
        self.memo, self.ms = {}, []

    def __call__(self, p: int):
        got = self.memo.get(p)
        if got is None:
            self.sync()
            t0 = time.perf_counter()
            got = self.d.propose(self.ctx.kv(p), self.gen[p - self.P], p)
            self.sync()
            self.ms.append((time.perf_counter() - t0) * 1e3)
            self.memo[p] = got
        return got


def context_ms(drafter, width: int, sync, reps: int = 5, upto: int = 10) -> dict:
    """The context's cost a round: extend by m rows (m = 1 .. upto), median of `reps` after one warm call."""
    dev = drafter.m.device
    out = {0: 0.0}
    for m in range(1, upto + 1):
        f = torch.randn(m, width, device=dev, dtype=drafter.m.dtype)
        got = []
        for r in range(reps + 1):
            ctx = DO.Context(drafter.m, 600)
            ctx.extend(torch.randn(512, width, device=dev, dtype=drafter.m.dtype), torch.arange(512, device=dev))
            sync()
            t0 = time.perf_counter()
            ctx.extend(f, torch.arange(512, 512 + m, device=dev))
            sync()
            if r:
                got.append((time.perf_counter() - t0) * 1e3)
        out[m] = statistics.median(got)
    return out


def draft_parts(drafter, arm, positions, sync, reps: int = 3) -> dict:
    """The split of a round's draft time (rule.md 4: the A/B when draft_ms is off its byte model): the block pass,
    the head, the Markov steps and confidence, medians over `positions` x `reps` calls after one warm call."""
    got: dict = {}
    drafter.propose(arm.ctx.kv(positions[0]), arm.gen[positions[0] - arm.P], positions[0])
    for p in positions:
        for _ in range(reps):
            parts = {"sync": sync}
            drafter.propose(arm.ctx.kv(p), arm.gen[p - arm.P], p, parts=parts)
            for k, v in parts.items():
                if k != "sync":
                    got.setdefault(k, []).append(v)
    return {k: round(statistics.median(v), 3) for k, v in got.items()}


def summarize(rounds_by_class: dict, price=None, ctx_ms=None, draft_ms=None) -> dict:
    """Per class: rounds, tokens, mean tokens a round, mean verify rows, and with prices the composed ms and ratio
    (plain time of the same tokens over the drafted time)."""
    out = {}
    for cls, rounds in rounds_by_class.items():
        n, tok = len(rounds), sum(r[3] for r in rounds)
        s = {"rounds": n, "tokens": tok, "mean": round(tok / n, 4) if n else None,
             "rows_mean": round(sum(r[2] + 1 for r in rounds) / n, 3) if n else None}
        if price is not None and n:
            spec = plain = 0.0
            prev = 0
            for (p, a, k, t), first in zip(rounds, [True] + [False] * (n - 1)):
                cls_p = price["class"](p)
                plain_ms = price["plain"](cls_p)
                verify = plain_ms if k == 0 else price["chain"](k + 1, cls_p)
                add = 0 if first else prev
                spec += draft_ms + ctx_ms[min(add, max(ctx_ms))] + verify
                plain += t * plain_ms
                prev = t
            s.update({"spec_ms": round(spec, 3), "plain_ms": round(plain, 3), "ratio": round(plain / spec, 4)})
        out[cls] = s
    return out


def round_context_ms(rounds_by_class: dict, ctx_ms: dict) -> float | None:
    """The context part of rule.md 2's draft_ms: the median over the scored rounds of context_ms[m], m the rows the
    round adds (the previous round's tokens, 0 for a class's first round), as `summarize` composes it."""
    got = []
    for rounds in rounds_by_class.values():
        prev = 0
        for r in rounds:
            got.append(ctx_ms[min(prev, max(ctx_ms))])
            prev = r[3]
    return statistics.median(got) if got else None


# ------------------------------------------------------------------ the verdict (rule.md section 3 and 4)
def verdict(rec: dict) -> dict:
    why, flags = [], []
    if not rec.get("self_check_ok", False):
        return {"verdict": "VOID", "why": ["the load-time self-check did not pass"], "arms": {}, "flags": []}
    if not rec["taps_check"]["equal"]:
        return {"verdict": "VOID", "why": ["the taps changed the target's tokens or logits"], "arms": {}, "flags": []}
    arms = {}
    for name in ARMS:
        a = rec["arms"].get(name)
        if a is None:
            continue
        head = ARMS[name][1]
        model = RULE["draft_ms_model"][head]
        priced = rec.get("prices") is not None
        dms = a.get("draft_ms")
        # rule.md 2: draft_ms counts the context rows a round adds (fc, K and V) plus the block pass, head, Markov
        # and confidence; the record keeps the propose() part and the round's context part apart
        round_ms = None if dms is None else dms + a["context_round_ms"]
        in_window = round_ms is not None and model / RULE["x"] <= round_ms <= model * RULE["x"]
        timed = priced and in_window
        if priced and round_ms is not None and not in_window:
            flags.append(f"{name}: draft_ms {round_ms:.2f} (propose {dms:.2f} + context {a['context_round_ms']:.2f}) "
                         f"outside 1/1.5 .. 1.5x of {model} ms: the tok/s clause needs verification and passes "
                         "nothing (time the draft's parts); the mean clause decides alone")
        means = {c: a["cuts"]["none"][c]["mean"] for c in CLASSES if a["cuts"]["none"].get(c, {}).get("mean")}
        above = {c for c, m in means.items() if m > RULE["card_max"] or (c == "prose" and m > RULE["prose_flag"])}
        for c in sorted(above):
            flags.append(f"{name} {c}: mean {means[c]} needs verification (above the card)")
        # a mean above the card passes nothing before the hand check (rule.md 4)
        mean_pass = any(m >= RULE["mean"] for c, m in means.items() if c not in above)
        best_ratio = None
        if timed:
            rs = [(cls, cut, v["ratio"]) for cut, by in a["cuts"].items() for cls, v in by.items()
                  if v.get("ratio") is not None]
            best_ratio = max(rs, key=lambda x: x[2]) if rs else None
        ratio_pass = best_ratio is not None and best_ratio[2] >= RULE["ratio"]
        needs = not (mean_pass or ratio_pass) and any(means[c] >= RULE["mean"] for c in above)
        # decided: the tok/s clause was judged (inside the window) or passes nothing (outside it); undecided only
        # without a price file or without a draft time
        arms[name] = {"pass": bool(mean_pass or ratio_pass), "needs_verification": bool(needs), "means": means,
                      "best_ratio": best_ratio, "draft_round_ms": round_ms,
                      "tok_s_decided": bool(priced and round_ms is not None)}
    if not arms:
        return {"verdict": "VOID", "why": ["no arm ran"], "arms": {}, "flags": flags}
    best = max(arms, key=lambda n: max(arms[n]["means"].values(), default=0.0))
    z = rec["controls"].get("Z", {}).get(best)
    z_lower = z is not None and all(z[c]["mean"] is not None and arms[best]["means"].get(c) is not None
                                    and z[c]["mean"] < arms[best]["means"][c] for c in CLASSES if c in z)
    if not z_lower:
        return {"verdict": "VOID", "why": [f"control Z of {best} is not lower on every class: features unused"],
                "arms": arms, "flags": flags, "best": best}
    passing = [n for n in arms if arms[n]["pass"]]
    if passing:
        pick = max(passing, key=lambda n: (arms[n]["best_ratio"][2] if arms[n]["best_ratio"] else 0.0,
                                           max(arms[n]["means"].values())))
        why.append(f"passing arms {passing}; D5c would take {pick}")
        return {"verdict": "PASS", "why": why, "arms": arms, "flags": flags, "best": best, "pick": pick}
    undecided = [n for n in arms if not arms[n]["tok_s_decided"]]
    hand = [n for n in arms if arms[n]["needs_verification"]]
    if hand:
        return {"verdict": "NEEDS_VERIFICATION",
                "why": [f"{hand} pass only by a mean above the card: check the scoring on 3 rounds by hand against "
                        "the target's tokens before it passes anything (rule.md 4)"]
                + ([f"the tok/s clause is not decided for {undecided}"] if undecided else []),
                "arms": arms, "flags": flags, "best": best}
    if undecided:
        return {"verdict": "UNDECIDED", "why": [f"no arm passes by its mean and the tok/s clause is not decided for "
                                                f"{undecided}"], "arms": arms, "flags": flags, "best": best}
    why.append("every arm's mean is below 4.0 on all three classes and no cut reaches 1.15x: D5c is dropped")
    return {"verdict": "FAIL", "why": why, "arms": arms, "flags": flags, "best": best}


# ------------------------------------------------------------------ the run
def render(tok, item) -> list:
    if "ids" in item:
        return [int(t) for t in item["ids"]]
    kw = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
    if item.get("tools"):
        kw["tools"] = item["tools"]
    text = tok.apply_chat_template(item["messages"], **kw)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    return [int(t) for t in (ids.view(-1).tolist() if torch.is_tensor(ids) else ids)]


def end_ids(path: str, tok) -> set:
    out = set()
    try:
        with open(os.path.join(path, "generation_config.json")) as f:
            e = json.load(f).get("eos_token_id")
        out |= set(e if isinstance(e, list) else [e]) if e is not None else set()
    except OSError:
        pass
    if tok is not None and getattr(tok, "eos_token_id", None) is not None:
        out.add(int(tok.eos_token_id))
    return {int(x) for x in out}


def run(family, path: str, draft: str, prompts: list, gen: int = 256, max_len: int = 8192, check: int = 2,
        warm: int = 20, price_doc: dict | None = None, tok=None, device=None, log=print,
        dtype=torch.bfloat16, ends=None) -> dict:
    from engine.methods.ops.tap import TapSink
    from engine.methods.passes.runtime import Runtime
    from engine.methods.serving import build as B
    from engine.methods.serving.serving import Serving
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    sync = torch.cuda.synchronize if str(device).startswith("cuda") else (lambda: None)
    cfg_d = DO.read_config(draft)
    cov = DO.coverage(cfg_d, DO.header(draft))
    rec = {"coverage": {k: cov[k] for k in ("unmapped", "shape_mismatch", "missing", "roles", "ok", "module_tensors")}}
    if not cov["ok"]:
        rec["verdict"] = {"verdict": "STOP", "why": ["the checkpoint does not fit the module (name coverage)"]}
        return rec
    keys = streams(cfg_d.target_layer_ids)
    # the target, tapped, and the same description untapped over the same weights (the taps-change-nothing check)
    srv, info = B.build(tapped_family(family, keys), path, max_len, tok, log=log, device=device)
    rec["self_check_ok"] = bool(info["self_check"] and info["self_check"]["ok"])
    rec["self_check"] = info["self_check"]
    if not rec["self_check_ok"]:
        rec["verdict"] = verdict(rec)
        return rec
    dev = info["device"]
    plain_fam = dataclasses.replace(family, graphs=lambda: False)
    rt0 = Runtime(family.describe(srv.cfg, srv.loaded, dev, max_len), dev, max_len)
    srv0 = Serving(rt0, max_len, plain_fam, srv.cfg)
    H = int(srv.fn.model.hidden)
    sink = TapSink(keys, max_len, H, device=dev, dtype=srv.fn.model.dtype)
    ends = set(ends) if ends is not None else end_ids(path, tok)
    # the drafter: its weights once; the target's embedding and head as the other source
    cfg_d, w = DO.load(draft, dev)
    t_embed_w = next(iter(srv.fn.model.embed.weights().values()))
    t_head = srv.fn.model.head.bind("block", dev, cfg_d.block_size)[0]
    sources = {"own": (DO.own_embed(w), DO.own_head(w)),
               "target": (lambda ids: torch.nn.functional.embedding(ids, t_embed_w),
                          lambda rows: t_head(None, rows.to(srv.fn.model.dtype).contiguous()))}
    drafters = {name: DO.DraftOnly(cfg_d, w, *sources[src]) for name, (conv, src) in ARMS.items()}
    drafters["L"] = DO.DraftOnly(cfg_d, w, *sources["own"], layout="anchored")
    width = len(cfg_d.target_layer_ids) * H
    rec["context_ms"] = ctx_ms = context_ms(drafters["A1"], width, sync)
    price = None
    if price_doc is not None:
        from engine.methods.staircut import PriceModel
        pm = PriceModel.from_doc(price_doc)
        price = {"class": srv.price_class, "chain": lambda r, c: pm.price(r, "chain", c),
                 "plain": lambda c: pm.prior(1, "plain", c)}
    rec["prices"] = None if price_doc is None else {"measured": price_doc.get("measured"),
                                                   "classes": sorted(k for k in price_doc if k.lstrip("-").isdigit())}
    # the check: tapped against untapped, tokens and every step's logits to the bit
    eq = []
    for item in prompts[:check]:
        ids = render(tok, item)
        a, la = generate(srv, ids, gen, ends, sink, logits=True)
        b, lb = generate(srv0, ids, gen, ends, None, logits=True)
        eq.append({"name": item["name"], "tokens_equal": a == b,
                   "logits_equal": len(la) == len(lb) and all(torch.equal(x, y) for x, y in zip(la, lb))})
    rec["taps_check"] = {"prompts": eq, "equal": all(e["tokens_equal"] and e["logits_equal"] for e in eq)}
    del srv0, rt0
    rounds = {n: {cut: {c: [] for c in CLASSES} for cut in CUTS} for n in ARMS}
    ctrl = {"Z": {n: {c: [] for c in CLASSES} for n in ARMS}, "L": {c: [] for c in CLASSES}}
    times = {n: [] for n in list(ARMS) + ["L"]}
    parts_ms: dict = {}
    rec["prompts"] = []
    for item in prompts:
        ids = render(tok, item)
        P = len(ids)
        g, _ = generate(srv, ids, gen + cfg_d.block_size, ends, sink)
        n_rows = P + len(g) - 1                     # rows fed: the prompt and every token but the last
        cls = item["class"]
        rec["prompts"].append({"name": item["name"], "class": cls, "prompt": P, "generated": len(g),
                               "ended": bool(g and g[-1] in ends)})

        def feats_of(conv):
            ks = tap_plan(cfg_d.target_layer_ids, conv)
            return lambda a, b: torch.cat([sink.get(k, a, b) for k in ks], -1)
        for name, (conv, src) in ARMS.items():
            arm = Arm(drafters[name], feats_of(conv), n_rows, g, P, sync)
            for cut in CUTS:
                rounds[name][cut][cls] += walk(arm, g, P, drafters[name].proposals, *cut)
            times[name] += arm.ms
            z = Arm(drafters[name], feats_of(conv), n_rows, g, P, sync, zero=True)
            ctrl["Z"][name][cls] += walk(z, g, P, drafters[name].proposals, "none", None)
            if name not in parts_ms and n_rows - P > 16:
                parts_ms[name] = draft_parts(drafters[name], arm, [P, P + 8], sync)
        lay = Arm(drafters["L"], feats_of("output"), n_rows, g, P, sync)
        ctrl["L"][cls] += walk(lay, g, P, drafters["L"].proposals, "none", None)
        times["L"] += lay.ms
        log(f"[probe] {item['name']} ({cls}): prompt {P}, generated {len(g)}, A1 none "
            f"{summarize({cls: rounds['A1'][CUTS[0]][cls]})[cls]['mean']}")
    rec["draft_ms"] = {n: (statistics.median(t[warm:]) if len(t) > warm else None) for n, t in times.items()}
    rec["draft_parts_ms"] = parts_ms
    rec["arms"] = {}
    for name in ARMS:
        dms = rec["draft_ms"][name]
        rec["arms"][name] = {"convention": ARMS[name][0], "embed_head": ARMS[name][1], "draft_ms": dms,
                             "context_round_ms": (round_context_ms(rounds[name][CUTS[0]], ctx_ms)
                                                  if dms is not None else None),
                             "cuts": {(cut[0] if cut[1] is None else f"{cut[0]}@{cut[1]}"):
                                      summarize(rounds[name][cut], price if dms is not None else None, ctx_ms, dms)
                                      for cut in CUTS}}
        rec["arms"][name]["cuts"]["none"] = rec["arms"][name]["cuts"].pop("none")
    rec["controls"] = {"Z": {n: summarize(ctrl["Z"][n]) for n in ARMS}, "L": summarize(ctrl["L"])}
    rec["slots"] = slot_stats(rounds)
    rec["verdict"] = verdict(rec)
    rec["limits"] = {"max_len": max_len, "gen": gen, "extra": cfg_d.block_size, "block": cfg_d.block_size,
                     "warm_rounds": warm, "check_prompts": check, "graphs": False, "lanes": 1, "kv_pool": "off",
                     "prefix_cache": "n/a", "block_rows": srv.fn.model.block_rows,
                     "chunk_rows": srv.fn.model.chunk_rows, "drafter_dtype": str(w["fc.weight"].dtype),
                     "device": str(dev), "taps": keys}
    return rec


def slot_stats(rounds) -> dict:
    """A1..A4 at cut none: the share of rounds whose slot j was reached and accepted (a diagnostic)."""
    out = {}
    for name, by in rounds.items():
        rs = [r for c in CLASSES for r in by[CUTS[0]][c]]
        n = len(rs)
        out[name] = [round(sum(1 for r in rs if r[1] > j) / n, 4) if n else None for j in range(8)]
    return out


def main(argv=None) -> int:
    import importlib
    ap = argparse.ArgumentParser(prog="tools/dspark_family_probe.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("coverage")
    c.add_argument("--draft")
    c.add_argument("--config")
    c.add_argument("--header")
    c.add_argument("--out")
    r = sub.add_parser("run")
    for k in ("--family", "--model", "--draft", "--prompts", "--out"):
        r.add_argument(k, required=True)
    r.add_argument("--gen", type=int, default=256)
    r.add_argument("--max-len", type=int, default=8192)
    r.add_argument("--check", type=int, default=2)
    r.add_argument("--warm", type=int, default=20)
    r.add_argument("--prices")
    a = ap.parse_args(argv)
    if a.cmd == "coverage":
        if a.draft:
            cfg, shapes = DO.read_config(a.draft), DO.header(a.draft)
        else:
            with open(a.config) as f:
                cfg = DO.DSparkConfig(DO.config_dict(json.load(f)))
            with open(a.header) as f:
                shapes = {k: v["shape"] if isinstance(v, dict) else v for k, v in json.load(f).items()}
        cov = DO.coverage(cfg, shapes)
        text = json.dumps(cov, indent=1)
        if a.out:
            with open(a.out, "w") as f:
                f.write(text + "\n")
        print(json.dumps({k: cov[k] for k in ("ok", "unmapped", "shape_mismatch", "missing", "roles",
                                               "module_tensors")}, indent=1))
        return 0 if cov["ok"] else 1
    mod, _, attr = a.family.partition(":")
    family = getattr(importlib.import_module(mod), attr or "FAMILY")
    if family.tokenizer is not None:
        tok = family.tokenizer(a.model)
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
    with open(a.prompts) as f:
        prompts = json.load(f)
    doc = None
    if a.prices:
        with open(a.prices) as f:
            doc = json.load(f)
    t0 = time.time()
    rec = run(family, a.model, a.draft, prompts, gen=a.gen, max_len=a.max_len, check=a.check, warm=a.warm,
              price_doc=doc, tok=tok)
    rec["args"] = vars(a)
    rec["wall_s"] = round(time.time() - t0, 1)
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1, default=str)
        f.write("\n")
    print(json.dumps(rec.get("verdict"), indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
