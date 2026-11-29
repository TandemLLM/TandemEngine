"""Native DSpark head wrapper for Inkling 2 (`MTPTreeDrafter` compatible)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from engine.methods.dspark_draft_only import DFlareFuse, NonCausalBlockDrafter, RNNMarkovHead
from engine.methods.ops.tap import TapSink

_RING_TAP_CAP = 8448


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
        self._paged = False
        self._k_bufs: list[torch.Tensor] = []
        self._v_bufs: list[torch.Tensor] = []
        self.kv_cache = [(torch.empty(0), torch.empty(0)) for _ in range(self._num_layers)]
        self._pos = 0
        self._primed_to = 0
        self.st = type("DSparkHeadState", (), {"length": 0})()
        self._last_tokens: list[list[int]] = []
        self._last_probs: list[list[float]] = []

        pages = None if srv is None else getattr(srv.st, "pages", None)
        if pages is not None:
            from engine import kvpool as _kvp
            max_cap = int(srv.max_len)
            dev = torch.device(device or embed_w.device)
            dt = dtype or embed_w.dtype
            for i in range(self._num_layers):
                pk = _kvp.PagedBuffer((self._hk, max_cap, self._hd), 1, dt, dev,
                                      owner=pages.owner, name=f"dspark.k.{i}")
                pv = _kvp.PagedBuffer((self._hk, max_cap, self._hd), 1, dt, dev,
                                      owner=pages.owner, name=f"dspark.v.{i}")
                self._k_bufs.append(pages.add(pk).tensor)
                self._v_bufs.append(pages.add(pv).tensor)
            self._kv_cap = max_cap
            self._paged = True
            self._refresh_views()
        elif srv is not None and int(getattr(srv, "max_len", 0)) > 0:
            cap = min(int(srv.max_len), 8192)
            dev = torch.device(device or embed_w.device)
            dt = dtype or embed_w.dtype
            self._k_bufs = [torch.zeros((self._hk, cap, self._hd), dtype=dt, device=dev)
                            for _ in range(self._num_layers)]
            self._v_bufs = [torch.zeros((self._hk, cap, self._hd), dtype=dt, device=dev)
                            for _ in range(self._num_layers)]
            self._kv_cap = cap
            self._refresh_views()

    def _ensure_kv_cap(self, need: int, device: torch.device, dtype: torch.dtype) -> None:
        pages = None if self.srv is None else getattr(self.srv.st, "pages", None)
        if self._paged and pages is not None:
            pages.ensure(min(self._kv_cap, int(need)))
            return
        if need <= self._kv_cap and self._k_bufs:
            return
        new_cap = max(need + 256, max(1024, self._kv_cap * 2))
        if self.srv is not None and int(getattr(self.srv, "max_len", 0)) > 0:
            new_cap = min(max(need, new_cap), int(self.srv.max_len))
        new_k, new_v = [], []
        for i in range(self._num_layers):
            kb = torch.empty((self._hk, new_cap, self._hd), dtype=dtype, device=device)
            vb = torch.empty((self._hk, new_cap, self._hd), dtype=dtype, device=device)
            keep = max(self._pos, self._primed_to)
            if keep > 0 and i < len(self._k_bufs):
                kb[:, :keep].copy_(self._k_bufs[i][:, :keep])
                vb[:, :keep].copy_(self._v_bufs[i][:, :keep])
            new_k.append(kb)
            new_v.append(vb)
        self._k_bufs, self._v_bufs = new_k, new_v
        self._kv_cap = new_cap
        self._refresh_views()

    def _refresh_views(self) -> None:
        self.kv_cache = [(kb[:, :self._pos], vb[:, :self._pos]) for kb, vb in zip(self._k_bufs, self._v_bufs)]

    def reset(self) -> None:
        self._pos = 0
        self._primed_to = 0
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
        sink = None if self.srv is None else getattr(self.srv.st, "taps", None)
        if n > self._primed_to and sink is not None and all(sink.hi.get(k, 0) >= n for k in self.tap_keys):
            gap = n - self._primed_to
            if not getattr(sink, "ring", False) or gap <= sink.cap:
                self.prime_range(self._primed_to, n)
        self._pos = n
        self._primed_to = n
        self.st.length = n
        if self._k_bufs:
            self._refresh_views()

    def _prime_at(self, start: int, targets: torch.Tensor) -> None:
        N = int(targets.shape[0])
        if N <= 0:
            return
        dev, dt = targets.device, self.embed_w.dtype
        p0 = int(start)
        p1 = p0 + N
        self._ensure_kv_cap(p1 + 64, dev, dt)
        positions = torch.arange(p0, p1, device=dev)
        for i in range(self._num_layers):
            ctx_in = self.dflare.mix_norm(targets, i)
            k_i, v_i = self.drafter.project_ctx_kv(i, ctx_in, positions)
            self._k_bufs[i][:, p0:p1].copy_(k_i)
            self._v_bufs[i][:, p0:p1].copy_(v_i)
        if p1 > self._primed_to:
            self._primed_to = p1

    @torch.no_grad()
    def prime_range(self, a: int, b: int) -> None:
        """Project freshly written target taps `[a, b)` into DSpark KV cache (called eagerly on each chunk)."""
        a = max(int(a), self._primed_to)
        b = int(b)
        if b <= a:
            return
        sink = None if self.srv is None else getattr(self.srv.st, "taps", None)
        if sink is None:
            return
        targets = torch.stack([sink.get_range(k, a, b) for k in self.tap_keys], dim=1)
        self._prime_at(a, targets)

    @torch.no_grad()
    def prime(self, rows: torch.Tensor, nexts: list[int]) -> None:
        N = int(rows.shape[0])
        if N <= 0:
            return
        p0, p1 = self._pos, self._pos + N
        H, K = int(self.cfg.hidden_size), len(self.tap_keys)
        if p1 > self._primed_to:
            start = max(p0, self._primed_to)
            if rows.numel() == N * K * H:
                self._prime_at(start, rows.view(N, K, H)[start - p0:])
            else:
                self.prime_range(start, p1)
        self._pos = p1
        self.st.length = p1
        self._refresh_views()

    @torch.no_grad()
    def launch(self, rows: torch.Tensor, nexts: list[int]) -> None:
        if not nexts:
            return
        anchor = int(nexts[-1])
        N = int(rows.shape[0])
        p0, p1 = self._pos, self._pos + N
        H, K = int(self.cfg.hidden_size), len(self.tap_keys)
        sink = None if self.srv is None else getattr(self.srv.st, "taps", None)
        if rows.numel() == N * K * H:
            targets = rows.view(N, K, H)
            if p1 > self._primed_to:
                start = max(p0, self._primed_to)
                self._prime_at(start, targets[start - p0:])
            last_taps = targets[-1:]
        else:
            if p1 > self._primed_to:
                self.prime_range(max(p0, self._primed_to), p1)
            if sink is None:
                raise ValueError(f"DSpark expected {K} taps of width {H} (or active TapSink), got {tuple(rows.shape)}")
            last_taps = torch.stack([sink.get_range(k, p1 - 1, p1) for k in self.tap_keys], dim=1)
        self._pos = p1
        self.st.length = p1
        self._refresh_views()

        f_rnn = self.dflare.mix_norm(last_taps, -1)[0]
        anchor_pos = self._pos
        B = self.depth + 1
        self._ensure_kv_cap(anchor_pos + B + 64, last_taps.device, self.embed_w.dtype)
        block_emb = self._mask_embed.unsqueeze(0).expand(B, -1).clone()
        anchor_emb = self.embed_w[anchor]
        if self.embed_norm_w is not None:
            af = anchor_emb.float()
            anchor_emb = (af * torch.rsqrt(af.square().mean(-1, keepdim=True) + self.cfg.rms_norm_eps)
                          * self.embed_norm_w.float()).to(self.embed_w.dtype)
        block_emb[0] = anchor_emb
        positions = torch.arange(anchor_pos, anchor_pos + B, device=block_emb.device)
        pred = self.drafter.forward_block(
            block_emb, positions, self.kv_cache, mask_embed_pos=anchor_pos,
            ctx_len=anchor_pos, k_bufs=self._k_bufs, v_bufs=self._v_bufs,
        )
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
        cap = min(int(srv.max_len) + 64, _RING_TAP_CAP)
        srv.st.taps = TapSink(tap_keys, cap=cap, hidden=cfg.hidden_size, device=device, dtype=dtype, ring=True)
    if getattr(srv, "_dspark_wrapped", False):
        return
    orig_commit = srv.commit_tree
    orig_reset = srv.reset

    def commit_with_taps(path: list) -> None:
        sink = getattr(srv.st, "taps", None)
        p_list = [int(x) for x in path]
        base = int(srv.st.length)
        if sink is not None and p_list and p_list != list(range(len(p_list))):
            tdev = next(iter(sink.rows.values())).device
            n = len(p_list)
            if sink.ring:
                src = torch.tensor([(base + i) % sink.cap for i in p_list], dtype=torch.long, device=tdev)
                dst = torch.tensor([(base + j) % sink.cap for j in range(n)], dtype=torch.long, device=tdev)
                for k in tap_keys:
                    buf = sink.rows[k]
                    buf.index_copy_(0, dst, buf.index_select(0, src))
                    sink.hi[k] = base + n
            else:
                src = torch.tensor([base + i for i in p_list], dtype=torch.long, device=tdev)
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
    if getattr(srv.st, "taps", None) is not None:
        srv.st.taps.on_chunk = head.prime_range
    return "dspark", head
