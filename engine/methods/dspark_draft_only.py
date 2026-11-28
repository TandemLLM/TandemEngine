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


__all__ = ["Context", "DFlareFuse", "DraftOnly", "LAYOUTS", "MARKOV", "NonCausalBlockDrafter",
           "RNNMarkovHead", "ROLES", "config_dict", "coverage", "cut", "header", "load",
           "own_embed", "own_head", "read_config"]


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dt = x.dtype
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * weight.float()).to(dt)


def _apply_rope(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    """Standard half-split RoPE `[N, H, D]`."""
    D = x.shape[-1]
    inv = 1.0 / (float(theta) ** (torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / D))
    angles = positions.float()[:, None] * inv[None, :]
    emb = torch.cat([angles, angles], dim=-1)
    cos = emb.cos().unsqueeze(1).float()
    sin = emb.sin().unsqueeze(1).float()
    xf = x.float()
    x1, x2 = xf.chunk(2, dim=-1)
    rot = torch.cat([-x2, x1], dim=-1)
    return (xf * cos + rot * sin).to(x.dtype)


class DFlareFuse:
    """Layer-wise learned weighted fusion across tapped target hidden states + RMSNorm."""

    def __init__(self, fuse_weight: torch.Tensor, layer_norms: list[torch.Tensor],
                 final_norm: torch.Tensor, eps: float = 1e-6):
        self.fuse_weight = fuse_weight
        self.fuse_alpha = torch.softmax(fuse_weight.float(), dim=-1)
        self.layer_norms = list(layer_norms)
        self.final_norm = final_norm
        self.eps = float(eps)

    def mix_norm(self, targets: torch.Tensor, stage_idx: int) -> torch.Tensor:
        """`targets`: [N, num_taps, H]. `stage_idx` in 0..L-1 for draft layers or -1 for final RNN norm."""
        alpha = self.fuse_alpha[stage_idx].to(targets.device, dtype=torch.float32)
        mixed = torch.einsum("k,nkh->nh", alpha, targets.float())
        w = self.final_norm if stage_idx == -1 else self.layer_norms[stage_idx]
        return _rms_norm(mixed.to(w.dtype), w.to(targets.device), eps=self.eps)


class NonCausalBlockDrafter:
    """Multi-layer non-causal block attention drafter with injected context KV and optional SWA."""

    def __init__(self, mtp_cfg: dict, weights: dict):
        self.cfg = dict(mtp_cfg)
        self.W = weights
        self.L = int(self.cfg["num_hidden_layers"])
        self.hq = int(self.cfg["num_attention_heads"])
        self.hk = int(self.cfg["num_key_value_heads"])
        self.D = int(self.cfg["head_dim"])
        self.eps = float(self.cfg.get("rms_norm_eps", 1e-6))
        self.theta = float(self.cfg.get("rope_theta", 1000000.0))
        self.local_ids = set(int(i) for i in self.cfg.get("local_layer_ids", ()))
        self.window = int(self.cfg.get("sliding_window_size", 1024))
        self.mask_embed = weights.get("mask_embed")

    def _w(self, layer_idx: int, suffix: str) -> torch.Tensor:
        return self.W[f"layers.{layer_idx}.{suffix}"]

    def _qkv_proj(self, layer_idx: int, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p = "self_attn."
        if f"layers.{layer_idx}.{p}qkv_proj.weight" in self.W:
            qkv = F.linear(x, self._w(layer_idx, p + "qkv_proj.weight"))
            q_sz, kv_sz = self.hq * self.D, self.hk * self.D
            return qkv.split([q_sz, kv_sz, kv_sz], dim=-1)
        q = F.linear(x, self._w(layer_idx, p + "q_proj.weight"))
        k = F.linear(x, self._w(layer_idx, p + "k_proj.weight"))
        v = F.linear(x, self._w(layer_idx, p + "v_proj.weight"))
        return q, k, v

    def project_ctx_kv(self, layer_idx: int, ctx_in: torch.Tensor,
                       positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project target context into `[hk, N, D]` K and V with optional k_norm_ctx & RoPE."""
        p = "self_attn."
        if f"layers.{layer_idx}.{p}kv_proj_ctx.weight" in self.W:
            kv = F.linear(ctx_in, self._w(layer_idx, p + "kv_proj_ctx.weight"))
            k_flat, v_flat = kv.chunk(2, dim=-1)
        else:
            k_flat = F.linear(ctx_in, self._w(layer_idx, p + "k_proj_ctx.weight"))
            v_flat = F.linear(ctx_in, self._w(layer_idx, p + "v_proj_ctx.weight"))
        k = k_flat.view(-1, self.hk, self.D)
        if f"layers.{layer_idx}.{p}k_norm_ctx.weight" in self.W:
            k = _rms_norm(k, self._w(layer_idx, p + "k_norm_ctx.weight"), self.eps)
        k = _apply_rope(k, positions, self.theta)
        v = v_flat.view(-1, self.hk, self.D)
        return k.transpose(0, 1).contiguous(), v.transpose(0, 1).contiguous()

    def _mlp(self, layer_idx: int, x: torch.Tensor) -> torch.Tensor:
        p = "mlp."
        if f"layers.{layer_idx}.{p}gate_up_proj.weight" in self.W:
            gu = F.linear(x, self._w(layer_idx, p + "gate_up_proj.weight"))
            gate, up = gu.chunk(2, dim=-1)
        else:
            gate = F.linear(x, self._w(layer_idx, p + "gate_proj.weight"))
            up = F.linear(x, self._w(layer_idx, p + "up_proj.weight"))
        return F.linear(F.silu(gate.float()).to(x.dtype) * up, self._w(layer_idx, p + "down_proj.weight"))

    def forward_block(self, block_emb: torch.Tensor, positions: torch.Tensor, kv_cache: list,
                      mask_embed_pos: int = 0, ctx_len: int | None = None,
                      k_bufs: list[torch.Tensor] | None = None,
                      v_bufs: list[torch.Tensor] | None = None) -> torch.Tensor:
        """Run all L non-causal draft layers on `[B, H]` block embeddings against `(k_ctx, v_ctx)` cache."""
        x = block_emb
        rep = self.hq // self.hk
        B = x.shape[0]
        use_bufs = (k_bufs is not None and v_bufs is not None and ctx_len is not None and len(k_bufs) == self.L)
        for i in range(self.L):
            h = _rms_norm(x, self._w(i, "input_layernorm.weight"), self.eps)
            q, k, v = self._qkv_proj(i, h)
            q = q.view(B, self.hq, self.D)
            k = k.view(B, self.hk, self.D)
            v = v.view(B, self.hk, self.D)
            if f"layers.{i}.self_attn.q_norm.weight" in self.W:
                q = _rms_norm(q, self._w(i, "self_attn.q_norm.weight"), self.eps)
            if f"layers.{i}.self_attn.k_norm.weight" in self.W:
                k = _rms_norm(k, self._w(i, "self_attn.k_norm.weight"), self.eps)
            q = _apply_rope(q, positions, self.theta)
            k = _apply_rope(k, positions, self.theta)
            k_blk, v_blk = k.transpose(0, 1), v.transpose(0, 1)

            if use_bufs and k_bufs[i].shape[1] >= int(ctx_len) + B:
                end_p = int(ctx_len) + B
                kb, vb = k_bufs[i], v_bufs[i]
                kb[:, ctx_len:end_p].copy_(k_blk)
                vb[:, ctx_len:end_p].copy_(v_blk)
                start_p = max(0, end_p - self.window) if i in self.local_ids else 0
                k_all, v_all = kb[:, start_p:end_p], vb[:, start_p:end_p]
            else:
                k_ctx, v_ctx = kv_cache[i]
                if k_ctx.numel():
                    if i in self.local_ids and k_ctx.shape[1] > max(0, self.window - B):
                        keep_ctx = max(0, self.window - B)
                        k_ctx = k_ctx[:, -keep_ctx:] if keep_ctx else k_ctx[:, :0]
                        v_ctx = v_ctx[:, -keep_ctx:] if keep_ctx else v_ctx[:, :0]
                    k_all = torch.cat([k_ctx, k_blk], dim=1)
                    v_all = torch.cat([v_ctx, v_blk], dim=1)
                else:
                    k_all, v_all = k_blk, v_blk

            q_sdpa = q.transpose(0, 1).unsqueeze(0)
            if q.is_cuda:
                attn_out = F.scaled_dot_product_attention(
                    q_sdpa, k_all.unsqueeze(0), v_all.unsqueeze(0),
                    scale=self.D ** -0.5, is_causal=False, enable_gqa=True,
                )[0].transpose(0, 1).contiguous().view(B, -1)
            else:
                attn_out = F.scaled_dot_product_attention(
                    q_sdpa,
                    k_all.repeat_interleave(rep, dim=0).unsqueeze(0),
                    v_all.repeat_interleave(rep, dim=0).unsqueeze(0),
                    scale=self.D ** -0.5,
                    is_causal=False,
                )[0].transpose(0, 1).contiguous().view(B, -1)
            x = x + F.linear(attn_out, self._w(i, "self_attn.o_proj.weight"))
            h2 = _rms_norm(x, self._w(i, "post_attention_layernorm.weight"), self.eps)
            x = x + self._mlp(i, h2)
        if "norm.weight" in self.W:
            x = _rms_norm(x, self.W["norm.weight"], self.eps)
        return x


class RNNMarkovHead:
    """Sequential RNN Markov drafter head (`rnn_hidden`) with pre-folded unembed and exact Cauchy-Schwarz pruning."""

    def __init__(self, markov_w1: torch.Tensor, rnn_proj_w: torch.Tensor, rnn_proj_b: torch.Tensor,
                 hidden_out_w: torch.Tensor, hidden_out_b: torch.Tensor, unembed_w: torch.Tensor,
                 softcap: float = 0.0, chunk_size: int = 4096):
        self.markov_w1 = markov_w1
        self.rnn_proj_w = rnn_proj_w
        self.rnn_proj_b = rnn_proj_b
        self.hidden_out_w = hidden_out_w
        self.hidden_out_b = hidden_out_b
        self.unembed_w = unembed_w
        self.softcap = float(softcap)
        self.rank = int(hidden_out_w.shape[1])

        # Exact load-time folding: W_fold = unembed @ hidden_out.weight, b_fold = unembed @ hidden_out.bias.
        V = int(unembed_w.shape[0])
        fold_w = unembed_w.new_empty((V, self.rank), dtype=torch.float32)
        fold_b = unembed_w.new_empty((V,), dtype=torch.float32)
        proj_d = hidden_out_w.double()
        bias_d = hidden_out_b.double()
        for a in range(0, V, chunk_size):
            b = min(a + chunk_size, V)
            u_slice = unembed_w[a:b].double()
            fold_w[a:b].copy_((u_slice @ proj_d).float())
            fold_b[a:b].copy_((u_slice @ bias_d).float())
        self.fold_w = fold_w
        self.fold_b = fold_b
        self.row_norm = torch.linalg.vector_norm(fold_w, dim=-1)
        self.rnn_proj_w32 = rnn_proj_w.float().contiguous()
        self.rnn_proj_b32 = rnn_proj_b.float().contiguous()

    def rnn_step(self, state: torch.Tensor, prev_token, hidden_j: torch.Tensor,
                 f_rnn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance RNN Markov state by 1 step: returns `(next_state, output_latent)`."""
        prev_emb = self.markov_w1[prev_token].float()
        inp = torch.cat([state.float(), prev_emb, hidden_j.float(), f_rnn.float()], dim=-1)
        g, c, o = F.linear(inp, self.rnn_proj_w32, self.rnn_proj_b32).chunk(3, dim=-1)
        z = torch.sigmoid(g)
        next_state = z * state.float() + (1.0 - z) * torch.tanh(c)
        latent = torch.tanh(o)
        return next_state, latent

    def step_logits_dense(self, base_logits: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        """Full exact vocab logits for step j (reference for verification & non-greedy sampling)."""
        delta = F.linear(latent.float(), self.fold_w, self.fold_b)
        logits = base_logits.float() + delta
        if self.softcap > 0:
            logits = torch.tanh(logits / self.softcap) * self.softcap
        return logits

    def _greedy_top1_tensors(self, base_logits: torch.Tensor, latent: torch.Tensor,
                             k_seed: int = 128) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s0 = base_logits.float() + self.fold_b
        u = latent.float()
        u_norm = torch.linalg.vector_norm(u)
        top_idx = torch.topk(s0, min(k_seed, s0.numel()), sorted=False).indices
        seed_vals = s0.index_select(0, top_idx) + torch.mv(self.fold_w.index_select(0, top_idx), u)
        best_pos = seed_vals.argmax()
        best_id = top_idx[best_pos]
        best_val = seed_vals[best_pos]

        if s0.is_cuda:
            from tools.k_nvfp4_moe import cs_prune_top1_fast
            seed_val = best_val
            best_id, best_val = cs_prune_top1_fast(s0, self.fold_w, self.row_norm, u, best_id, seed_val, u_norm)
            if self.softcap > 0:
                s_eff = torch.tanh(seed_vals / self.softcap) * self.softcap
                b_eff = torch.tanh(best_val / self.softcap) * self.softcap
            else:
                s_eff, b_eff = seed_vals, best_val
            lse = torch.logsumexp(s_eff, dim=-1)
            lse = torch.where(best_val > seed_val, torch.logaddexp(lse, b_eff), lse)
            best_prob = torch.exp(b_eff - lse).clamp(min=1e-6, max=1.0)
            return best_id, best_val, best_prob

        upper = s0 + self.row_norm * u_norm
        cand = torch.nonzero(upper >= (best_val - 1e-4), as_tuple=False).view(-1)
        cand_vals = None
        if cand.numel() > 0:
            cand_vals = s0.index_select(0, cand) + torch.mv(self.fold_w.index_select(0, cand), u)
            c_best_pos = cand_vals.argmax()
            c_best_val = cand_vals[c_best_pos]
            better = c_best_val > best_val
            best_val = torch.where(better, c_best_val, best_val)
            best_id = torch.where(better, cand[c_best_pos], best_id)
        logits_eff = s0.clone()
        logits_eff.index_copy_(0, top_idx, seed_vals)
        if cand_vals is not None:
            logits_eff.index_copy_(0, cand, cand_vals)
        if self.softcap > 0:
            logits_eff = torch.tanh(logits_eff / self.softcap) * self.softcap
            best_eff = torch.tanh(best_val / self.softcap) * self.softcap
        else:
            best_eff = best_val
        best_prob = torch.exp(best_eff - torch.logsumexp(logits_eff, dim=-1)).clamp(min=1e-6, max=1.0)
        return best_id, best_val, best_prob

    def greedy_top1_pruned(self, base_logits: torch.Tensor, latent: torch.Tensor, k_seed: int = 128) -> tuple[int, float]:
        """Exact greedy top-1 token using Cauchy-Schwarz upper-bound pruning over `fold_w`.

        Note: `tanh(x / c) * c` is strictly increasing in `x`, so argmax before softcap equals argmax after softcap.
        """
        best_id, best_val, _ = self._greedy_top1_tensors(base_logits, latent, k_seed=k_seed)
        return int(best_id.item()), float(best_val.item())

    def unroll_greedy(self, base_logits: torch.Tensor, hidden_rows: torch.Tensor,
                      anchor: int, f_rnn: torch.Tensor) -> tuple[list[int], list[float]]:
        """Unroll all draft steps j=0..B-1 greedily with per-block state reset and a single host readback."""
        state = torch.zeros(self.rank, dtype=torch.float32, device=f_rnn.device)
        prev = torch.tensor(int(anchor), dtype=torch.long, device=f_rnn.device)
        toks_t: list[torch.Tensor] = []
        probs_t: list[torch.Tensor] = []
        for j in range(hidden_rows.shape[0]):
            state, latent = self.rnn_step(state, prev, hidden_rows[j], f_rnn)
            prev, _, best_prob = self._greedy_top1_tensors(base_logits[j], latent)
            toks_t.append(prev)
            probs_t.append(best_prob)
        if not toks_t:
            return [], []
        toks = torch.stack(toks_t).tolist()
        probs = torch.stack(probs_t).tolist()
        return [int(t) for t in toks], [float(p) for p in probs]
