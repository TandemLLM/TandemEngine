"""DSpark's draft-only block on the engine's DSpark module (ENG-607 round 4 D5b): the layout SpecForge trains DSpark
with, read off a checkpoint in its legacy export, for a target served from a description.

WHAT IS REUSED. The module is engine/drafters/dspark.py's `DSparkModule` over `DSparkConfig` (dflash2.py's
`DFlash2Module`: `project_context`, `context_kv`, `forward_block`, the plain rotary; dspark.py's Markov latent, bias and
confidence), the weights through dflash2.py's `load_weights`. Nothing in those files changes, so the 27B's DSpark
drafter (its repo, block 7, YaRN, its anchored rows 1..) keeps its defaults.

WHAT IS DIFFERENT, ALL OF IT FROM THE TRAINER'S OWN CODE (SpecForge, `DraftOnlyBlockSpec`, `prepare_blocks` with
label offset 1, `VanillaMarkovHead.sample_block_tokens`, `TargetFeatureSpec`):

  * **Every row predicts.** The block is [anchor, MASK, ...] at positions p .. p+B-1 and row j predicts the token at
    p+j+1: B proposals a round (the anchored DFlash layout reads rows 1.. for p+1 .., B-1 proposals). `layout=
    "anchored"` gives that one, for a control.
  * **The Markov bias is sequential.** Row j's logits plus markov_w2(markov_w1(prev_j)), prev_0 the anchor and prev_j
    the token row j-1 took (greedy). `markov="off"` leaves the bias out.
  * **The confidence** of row j is sigmoid(proj([hidden_j, markov_w1(prev_j)])), the trained probability that the
    slot is accepted (`DSparkModule.confidence`).
  * **The config.** The legacy export holds `mask_token_id` and `target_layer_ids` at the top level and no
    `dflash_config`; `config_dict` gives the module's config its block (a config with one passes unchanged).
  * **Embedding and head are handed in.** The checkpoint may carry its own copies (`embed_tokens`, `lm_head`: the
    trainer's target bindings); `coverage` names them, and the caller picks those or the target's.

The context: the rows before the anchor, each `hidden_norm(fc(taps))`, as K and V of every layer (`Context`).

WHERE IT LIVES. Under engine/methods/ (written once for every model), not engine/drafters/: the 27B's frozen
fingerprint v2 reads every file under engine/ but methods/, models/ and two others (engine/disk_cache.py
`_engine_files`), so a new file beside dspark.py would move it and sweep the 27B's disk tier.
"""

from __future__ import annotations

import json
import os

import torch
import torch.nn.functional as F

from engine.drafters.dflash2 import load_weights, resolve_checkpoint
from engine.drafters.dspark import DSparkConfig, DSparkModule

#: checkpoint tensors the module does not read, by the role the caller gives them
ROLES = {"embed_tokens.weight": "noise embedding", "lm_head.weight": "draft head"}
LAYOUTS = ("draft_only", "anchored")
MARKOV = ("seq", "off")


def config_dict(raw: dict) -> dict:
    """`raw` as `DSparkConfig` reads it: the legacy export's top-level `mask_token_id` and `target_layer_ids` put in a
    `dflash_config` block when it has none."""
    if "dflash_config" in raw:
        return raw
    miss = [k for k in ("mask_token_id", "target_layer_ids", "block_size") if k not in raw]
    if miss:
        raise KeyError(f"no dflash_config and no top-level {', '.join(miss)}")
    out = dict(raw)
    out["dflash_config"] = {"mask_token_id": int(raw["mask_token_id"]),
                            "target_layer_ids": [int(x) for x in raw["target_layer_ids"]]}
    return out


def read_config(snapshot: str) -> DSparkConfig:
    with open(os.path.join(resolve_checkpoint(snapshot), "config.json")) as f:
        return DSparkConfig(config_dict(json.load(f)))


def header(snapshot: str) -> dict:
    """name -> shape of every tensor in the snapshot's safetensors files (the headers only)."""
    import glob
    from safetensors import safe_open
    out = {}
    for path in sorted(glob.glob(os.path.join(resolve_checkpoint(snapshot), "*.safetensors"))):
        with safe_open(path, framework="pt", device="cpu") as f:
            for k in f.keys():
                out[k] = tuple(f.get_slice(k).get_shape())
    return out


def coverage(cfg: DSparkConfig, shapes: dict) -> dict:
    """The name-coverage list: each checkpoint tensor's role ("module", or a ROLES role), its shape and the shape the
    role needs; the unmapped, the mismatched and the missing; `ok` when all three are empty."""
    exp = cfg.expected_tensors()
    role_shape = (cfg.vocab_size, cfg.hidden_size)
    rows, unmapped, mismatch = [], [], []
    for name in sorted(shapes):
        got = tuple(int(d) for d in shapes[name])
        if name in exp:
            role, want = "module", tuple(exp[name])
        elif name in ROLES:
            role, want = ROLES[name], role_shape
        else:
            role, want = None, None
        rows.append({"name": name, "role": role, "shape": list(got), "expected": None if want is None else list(want)})
        if role is None:
            unmapped.append(name)
        elif got != want:
            mismatch.append(name)
    missing = sorted(n for n in exp if n not in shapes)
    return {"tensors": rows, "unmapped": unmapped, "shape_mismatch": mismatch, "missing": missing,
            "module_tensors": len(exp), "roles": {r: n for n, r in ROLES.items() if n in shapes},
            "ok": not (unmapped or mismatch or missing)}


class Context:
    """The draft's context K and V a layer, for rows 0 .. n-1 of a sequence: `extend(feats, positions)` adds rows
    (feats [m, taps * H], the target's tap rows concatenated in the config's order); `kv(n)` the first n rows."""

    def __init__(self, m: DSparkModule, cap: int):
        cfg = m.cfg
        dev, dt = m.device, m.dtype
        L, nkv, hd = cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim
        self.m, self.n = m, 0
        self.k = torch.zeros(L, nkv, int(cap), hd, device=dev, dtype=dt)
        self.v = torch.zeros_like(self.k)

    def extend(self, feats: torch.Tensor, positions: torch.Tensor) -> None:
        a, b = self.n, self.n + int(feats.shape[0])
        kv = self.m.context_kv(self.m.project_context(feats.to(self.m.dtype)), positions)
        for i, (k, v) in enumerate(kv):
            self.k[i, :, a:b], self.v[i, :, a:b] = k, v
        self.n = b

    def kv(self, n: int) -> list:
        if n > self.n:
            raise ValueError(f"context rows {n} asked, {self.n} held")
        return [(self.k[i, :, :n], self.v[i, :, :n]) for i in range(self.k.shape[0])]


class DraftOnly:
    """One round's proposals off the module: `propose(ctx_kv, anchor, pos)` -> (tokens, confidences or None).

    `embed(ids [B] long) -> [B, H]` and `head(rows [B, H]) -> fp32 logits [B, vocab]` are the caller's (the
    checkpoint's own copies, `own_embed` / `own_head`, or the target's)."""

    def __init__(self, cfg: DSparkConfig, w: dict, embed, head, layout: str = "draft_only", markov: str = "seq"):
        if layout not in LAYOUTS or markov not in MARKOV:
            raise ValueError(f"layout one of {LAYOUTS}, markov one of {MARKOV}")
        if cfg.markov_head_type != "vanilla":
            raise ValueError(f"only the vanilla Markov head, not {cfg.markov_head_type!r}")
        self.cfg, self.w, self.embed, self.head = cfg, w, embed, head
        self.layout, self.markov = layout, markov
        self.m = DSparkModule(cfg, w)
        self.B = int(cfg.block_size)

    @property
    def proposals(self) -> int:
        return self.B if self.layout == "draft_only" else self.B - 1

    @torch.no_grad()
    def propose(self, ctx_kv, anchor: int, pos: int, parts: dict | None = None):
        """`parts`: when given, the wall ms of the block pass, the head and the rest (the Markov steps and the
        confidence) are added to it, each after a device sync (`parts["sync"]`): the split of a round's draft time."""
        cfg, m, dev = self.cfg, self.m, self.m.device
        clock = _Clock(parts)
        ids = torch.full((self.B,), int(cfg.mask_token_id), dtype=torch.long, device=dev)
        ids[0] = int(anchor)
        positions = torch.arange(int(pos), int(pos) + self.B, device=dev)
        pred = m.forward_block(self.embed(ids).to(m.dtype), positions, ctx_kv, None)
        rows = pred if self.layout == "draft_only" else pred[1:]
        clock("block")
        logits = self.head(rows).float()
        clock("head")
        use_markov = self.markov == "seq" and cfg.markov_rank > 0
        toks, lats, prev = [], [], int(anchor)
        for j in range(rows.shape[0]):
            lg = logits[j]
            lat = None
            if use_markov or (cfg.enable_confidence_head and cfg.confidence_head_with_markov):
                lat = m.markov_latent(torch.tensor([prev], device=dev))
            if use_markov:
                lg = lg + m.markov_bias(lat)[0].float()
            prev = int(lg.argmax())
            toks.append(prev)
            lats.append(lat)
        conf = None
        if cfg.enable_confidence_head:
            lat = torch.cat(lats) if cfg.confidence_head_with_markov else None
            conf = [float(x) for x in m.confidence(rows, lat).tolist()]
        clock("markov_conf")
        return toks, conf


class _Clock:
    def __init__(self, parts):
        import time
        self.parts, self.time = parts, time.perf_counter
        if parts is not None:
            parts["sync"]()
            self.t = self.time()

    def __call__(self, name: str) -> None:
        if self.parts is None:
            return
        self.parts["sync"]()
        t = self.time()
        self.parts[name] = self.parts.get(name, 0.0) + (t - self.t) * 1e3
        self.t = t


def own_embed(w: dict):
    t = w["embed_tokens.weight"]
    return lambda ids: F.embedding(ids, t)


def own_head(w: dict):
    t = w["lm_head.weight"]
    return lambda rows: F.linear(rows.to(t.dtype), t).float()


def load(snapshot: str, device: str):
    """(config, weights) of a checkpoint whose names cover the module (`coverage` ok), else a ValueError with the
    list."""
    cfg = read_config(snapshot)
    cov = coverage(cfg, header(snapshot))
    if not cov["ok"]:
        raise ValueError(f"the checkpoint does not fit the module: unmapped {cov['unmapped']}, shapes "
                         f"{cov['shape_mismatch']}, missing {cov['missing']}")
    return cfg, load_weights(resolve_checkpoint(snapshot), device)


def cut(conf, k_max: int, form: str, c: float) -> int:
    """Slots kept by a confidence cut: "none" all `k_max`; "first" up to the first slot below c; "prod" up to where the
    product of the slots so far falls below c."""
    if form == "none" or conf is None:
        return int(k_max)
    run = 1.0
    for j, p in enumerate(conf[:k_max]):
        run = run * p if form == "prod" else p
        if run < c:
            return j
    return int(k_max)


__all__ = ["Context", "DraftOnly", "LAYOUTS", "MARKOV", "ROLES", "config_dict", "coverage", "cut", "header", "load",
           "own_embed", "own_head", "read_config"]
