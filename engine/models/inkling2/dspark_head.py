"""Native DSpark head wrapper for Inkling 2 (`MTPTreeDrafter` compatible)."""

from __future__ import annotations

import torch

from engine.methods.dspark_draft_only import DFlareFuse, NonCausalBlockDrafter, RNNMarkovHead


class Inkling2DSparkHead:
    """Draft head wrapping DFlare + NonCausalBlockDrafter + RNNMarkovHead for `MTPTreeDrafter`."""

    def __init__(self, cfg, mtp_W: dict, embed_w: torch.Tensor, unembed_w: torch.Tensor,
                 device: str = "cpu", dtype: torch.dtype = torch.bfloat16):
        self.cfg = cfg
        self.mtp = dict(cfg.mtp_config)
        self.depth = int(self.mtp["block_size"]) - 1
        self.captures = 0
        self.stats = {"stale": 0}
        self.embed_w = embed_w
        self.unembed_w = unembed_w
        self.softcap = float(cfg.final_logit_softcapping)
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
            unembed_w=unembed_w,
            softcap=self.softcap,
        )
        self.kv_cache = [(torch.empty(0), torch.empty(0)) for _ in range(int(self.mtp["num_hidden_layers"]))]
        self._pos = 0
        self.st = type("DSparkHeadState", (), {"length": 0})()
        self._last_tokens: list[int] = []
        self._last_probs: list[list[float]] = []

    def reset(self) -> None:
        self._pos = 0
        self.st.length = 0
        self.kv_cache = [(torch.empty(0), torch.empty(0)) for _ in self.kv_cache]
        self._last_tokens = []
        self._last_probs = []

    def capture_all(self) -> None:
        pass

    def views(self) -> list:
        return []

    def resume(self, n: int) -> None:
        n = int(n)
        if n < self._pos:
            self.kv_cache = [(k[:, :n].contiguous() if k.numel() else k,
                              v[:, :n].contiguous() if v.numel() else v) for k, v in self.kv_cache]
        self._pos = n
        self.st.length = n

    @torch.no_grad()
    def prime(self, rows: torch.Tensor, nexts: list[int]) -> None:
        # `rows`: [N, num_taps * H] -> project into draft KV context for rows[0..N-1]
        N = rows.shape[0]
        if N <= 0:
            return
        targets = rows.view(N, len(self.mtp["target_layer_ids"]), self.cfg.hidden_size)
        positions = torch.arange(self._pos, self._pos + N, device=rows.device)
        for i in range(len(self.kv_cache)):
            ctx_in = self.dflare.mix_norm(targets, i)
            k_i, v_i = self.drafter.project_ctx_kv(i, ctx_in, positions)
            k_old, v_old = self.kv_cache[i]
            self.kv_cache[i] = (torch.cat([k_old, k_i], dim=1) if k_old.numel() else k_i,
                                torch.cat([v_old, v_i], dim=1) if v_old.numel() else v_i)
        self._pos += N
        self.st.length = self._pos

    @torch.no_grad()
    def launch(self, rows: torch.Tensor, nexts: list[int]) -> None:
        if not nexts:
            return
        anchor = int(nexts[-1])
        N = rows.shape[0]
        if N > 1:
            self.prime(rows[:-1], nexts[:-1])
        last_taps = rows[-1:].view(1, len(self.mtp["target_layer_ids"]), self.cfg.hidden_size)
        f_rnn = self.dflare.mix_norm(last_taps, -1)[0]
        anchor_pos = self._pos
        B = self.depth + 1
        mask_embed = self.drafter.mask_embed.to(self.embed_w.dtype)
        block_emb = mask_embed.unsqueeze(0).expand(B, -1).clone()
        block_emb[0] = self.embed_w[anchor]
        positions = torch.arange(anchor_pos, anchor_pos + B, device=block_emb.device)
        pred = self.drafter.forward_block(block_emb, positions, self.kv_cache, mask_embed_pos=anchor_pos)
        base_logits = torch.matmul(pred.float(), self.unembed_w.float().t())
        toks, probs = self.markov.unroll_greedy(base_logits, pred, anchor, f_rnn)
        self._last_tokens = [[t] for t in toks[:self.depth]]
        self._last_probs = [[p] for p in probs[:self.depth]]

    def read(self) -> tuple[list, list]:
        return self._last_tokens, self._last_probs


def build_dspark_head(srv, cfg, loaded):
    W = loaded.W
    head = Inkling2DSparkHead(cfg, loaded.mtp_W, W["embed_tokens.weight"], W["lm_head.weight"])
    return "dspark", head
