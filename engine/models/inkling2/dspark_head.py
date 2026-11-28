"""Native DSpark head wrapper for Inkling 2 (`MTPTreeDrafter` compatible)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from engine.methods.dspark_draft_only import DFlareFuse, NonCausalBlockDrafter, RNNMarkovHead
from engine.methods.ops.tap import TapSink


class Inkling2DSparkHead:
    """Draft head wrapping DFlare + NonCausalBlockDrafter + RNNMarkovHead for `MTPTreeDrafter`."""

    def __init__(self, cfg, mtp_W: dict, embed_w: torch.Tensor, unembed_w: torch.Tensor,
                 device: str | None = None, dtype: torch.dtype | None = None, srv=None,
                 embed_norm_w: torch.Tensor | None = None):
        self.cfg = cfg
        self.srv = srv
        self.mtp = dict(cfg.mtp_config)
        self.depth = int(self.mtp["block_size"]) - 1
        self.captures = 0
        self.stats = {"stale": 0}
        self.embed_w = embed_w
        self.embed_norm_w = embed_norm_w
        vu = int(cfg.unpadded_vocab_size)
        self.unembed_w = unembed_w[:vu].contiguous() if unembed_w.shape[0] > vu else unembed_w
        self.softcap = float(cfg.final_logit_softcapping)
        self.tap_keys = tuple(int(k) for k in self.mtp["target_layer_ids"])
        self.dflare = DFlareFuse(
            fuse_weight=mtp_W["fuse_weight"],
            layer_norms=[mtp_W[f"layers.{i}.dflare_norm.weight"] for i in range(int(self.mtp["num_hidden_layers"]))],
            final_norm=mtp_W["markov_head.dflare_norm.weight"],
            eps=float(self.mtp["rms_norm_eps"]),
        )
        self.drafter = NonCausalBlockDrafter(self.mtp, mtp_W)
        self.markov = RNNMarkovHead(
            markov_w1=mtp_W["markov_head.markov_w1.weight"],
            rnn_proj_w=mtp_W["markov_head.rnn_proj.weight"],
            rnn_proj_b=mtp_W["markov_head.rnn_proj.bias"],
            hidden_out_w=mtp_W["markov_head.hidden_out.weight"],
            hidden_out_b=mtp_W["markov_head.hidden_out.bias"],
            unembed_w=self.unembed_w,
            softcap=self.softcap,
        )
        self._mask_embed = self.drafter.mask_embed.to(device=self.embed_w.device, dtype=self.embed_w.dtype)
        self._num_layers = int(self.mtp["num_hidden_layers"])
        self._hk = int(self.mtp["num_key_value_heads"])
        self._hd = int(self.mtp["head_dim"])
        self._kv_cap = 0
        self._k_bufs: list[torch.Tensor] = []
        self._v_bufs: list[torch.Tensor] = []
        self.kv_cache = [(torch.empty(0), torch.empty(0)) for _ in range(self._num_layers)]
        self._pos = 0
        self.st = type("DSparkHeadState", (), {"length": 0})()
        self._last_tokens: list[list[int]] = []
        self._last_probs: list[list[float]] = []

    def _ensure_kv_cap(self, need: int, device: torch.device, dtype: torch.dtype) -> None:
        if need <= self._kv_cap and self._k_bufs:
            return
        new_cap = max(need + 256, max(1024, self._kv_cap * 2))
        new_k, new_v = [], []
        for i in range(self._num_layers):
            kb = torch.empty((self._hk, new_cap, self._hd), dtype=dtype, device=device)
            vb = torch.empty((self._hk, new_cap, self._hd), dtype=dtype, device=device)
            if self._pos > 0 and i < len(self._k_bufs):
                kb[:, :self._pos].copy_(self._k_bufs[i][:, :self._pos])
                vb[:, :self._pos].copy_(self._v_bufs[i][:, :self._pos])
            new_k.append(kb)
            new_v.append(vb)
        self._k_bufs, self._v_bufs = new_k, new_v
        self._kv_cap = new_cap
        self._refresh_views()

    def _refresh_views(self) -> None:
        self.kv_cache = [(kb[:, :self._pos], vb[:, :self._pos]) for kb, vb in zip(self._k_bufs, self._v_bufs)]

    def reset(self) -> None:
        self._pos = 0
        self.st.length = 0
        if self._k_bufs:
            self._refresh_views()
        else:
            self.kv_cache = [(torch.empty(0), torch.empty(0)) for _ in range(self._num_layers)]
        self._last_tokens = []
        self._last_probs = []
        taps = None if self.srv is None else getattr(self.srv.st, "taps", None)
        if taps is not None:
            taps.reset()

    def capture_all(self) -> None:
        pass

    def views(self) -> list:
        if not self._k_bufs:
            return []
        return [(kb, 1) for kb in self._k_bufs] + [(vb, 1) for vb in self._v_bufs]

    def resume(self, n: int) -> None:
        n = int(n)
        if n > self._pos:
            sink = None if self.srv is None else getattr(self.srv.st, "taps", None)
            if sink is not None:
                gap = n - self._pos
                targets = torch.stack([sink.rows[k][self._pos:n] for k in self.tap_keys], dim=1)
                self._prime_targets(targets)
                return
        self._pos = n
        self.st.length = n
        if self._k_bufs:
            self._refresh_views()

    def _targets_for(self, rows: torch.Tensor) -> torch.Tensor:
        N = int(rows.shape[0])
        H = int(self.cfg.hidden_size)
        K = len(self.tap_keys)
        if rows.numel() == N * K * H:
            return rows.view(N, K, H)
        sink = None if self.srv is None else getattr(self.srv.st, "taps", None)
        if sink is not None:
            return torch.stack([sink.rows[k][self._pos:self._pos + N] for k in self.tap_keys], dim=1)
        raise ValueError(f"DSpark expected {K} taps of width {H} (or active TapSink), got {tuple(rows.shape)}")

    def _prime_targets(self, targets: torch.Tensor) -> None:
        N = int(targets.shape[0])
        if N <= 0:
            return
        dev, dt = targets.device, targets.dtype
        self._ensure_kv_cap(self._pos + N, dev, dt)
        positions = torch.arange(self._pos, self._pos + N, device=dev)
        p0, p1 = self._pos, self._pos + N
        for i in range(self._num_layers):
            ctx_in = self.dflare.mix_norm(targets, i)
            k_i, v_i = self.drafter.project_ctx_kv(i, ctx_in, positions)
            self._k_bufs[i][:, p0:p1].copy_(k_i)
            self._v_bufs[i][:, p0:p1].copy_(v_i)
        self._pos = p1
        self.st.length = p1
        self._refresh_views()

    @torch.no_grad()
    def prime(self, rows: torch.Tensor, nexts: list[int]) -> None:
        N = int(rows.shape[0])
        if N <= 0:
            return
        self._prime_targets(self._targets_for(rows))

    @torch.no_grad()
    def launch(self, rows: torch.Tensor, nexts: list[int]) -> None:
        if not nexts:
            return
        anchor = int(nexts[-1])
        targets = self._targets_for(rows)
        last_taps = targets[-1:]
        self._prime_targets(last_taps if targets.shape[0] == 1 else targets)
        f_rnn = self.dflare.mix_norm(last_taps, -1)[0]
        anchor_pos = self._pos
        B = self.depth + 1
        block_emb = self._mask_embed.unsqueeze(0).expand(B, -1).clone()
        anchor_emb = self.embed_w[anchor]
        if self.embed_norm_w is not None:
            af = anchor_emb.float()
            anchor_emb = (af * torch.rsqrt(af.square().mean(-1, keepdim=True) + self.cfg.rms_norm_eps)
                          * self.embed_norm_w.float()).to(self.embed_w.dtype)
        block_emb[0] = anchor_emb
        positions = torch.arange(anchor_pos, anchor_pos + B, device=block_emb.device)
        pred = self.drafter.forward_block(block_emb, positions, self.kv_cache, mask_embed_pos=anchor_pos)
        draft_pred = pred[1:]
        base_logits = F.linear(draft_pred.to(self.unembed_w.dtype), self.unembed_w).float()
        toks, probs = self.markov.unroll_greedy(base_logits, draft_pred, anchor, f_rnn)
        self._last_tokens = [[t] for t in toks[:self.depth]]
        self._last_probs = [[p] for p in probs[:self.depth]]

    def read(self) -> tuple[list, list]:
        return self._last_tokens, self._last_probs


def _attach_taps(srv, cfg, device, dtype) -> None:
    tap_keys = tuple(int(k) for k in cfg.mtp_config["target_layer_ids"])
    if getattr(srv.st, "taps", None) is None:
        srv.st.taps = TapSink(tap_keys, cap=srv.max_len + 64, hidden=cfg.hidden_size, device=device, dtype=dtype)
    if getattr(srv, "_dspark_wrapped", False):
        return
    orig_commit = srv.commit_tree
    orig_reset = srv.reset

    def commit_with_taps(path: list) -> None:
        sink = getattr(srv.st, "taps", None)
        p_list = [int(x) for x in path]
        base = int(srv.st.length)
        if sink is not None and p_list and p_list != list(range(len(p_list))):
            src = torch.tensor([base + i for i in p_list], dtype=torch.long, device=next(iter(sink.rows.values())).device)
            n = len(p_list)
            for k in tap_keys:
                buf = sink.rows[k]
                buf[base:base + n].copy_(buf.index_select(0, src))
                sink.hi[k] = base + n
        orig_commit(p_list)

    def reset_with_taps() -> None:
        orig_reset()
        sink = getattr(srv.st, "taps", None)
        if sink is not None:
            sink.reset()
        for h in srv.heads.values():
            if hasattr(h, "reset"):
                h.reset()

    srv.commit_tree = commit_with_taps
    srv.reset = reset_with_taps
    srv._dspark_wrapped = True


def build_dspark_head(srv, cfg, loaded):
    W = loaded.W
    emb = W["embed_tokens.weight"]
    _attach_taps(srv, cfg, emb.device, emb.dtype)
    head = Inkling2DSparkHead(
        cfg, loaded.mtp_W, emb, W["lm_head.weight"],
        device=str(emb.device), dtype=emb.dtype, srv=srv,
        embed_norm_w=W.get("embed_tokens.embed_norm.weight"),
    )
    return "dspark", head
