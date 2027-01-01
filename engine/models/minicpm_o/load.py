"""Load a MiniCPM-o 5.5 EXL3 pack onto the GPU in the forms `MiniCPMOEngine` executes."""

from __future__ import annotations

import os
import time

import torch

from engine.models.flashnext.load import DROP_SHARD_CACHE, apply_tiles, drop_cache, load_banks
from engine.models.minicpm_o.pack import MiniCPMOPackIndex


class SplitGroup:
    """Sibling EXL3 projections with differing bit widths launched side-by-side."""

    def __init__(self, blocks: list, names: list[str]):
        self.blocks, self.names = blocks, names
        self.sizes = [b.N for b in blocks]
        self.N = sum(self.sizes)
        self.K = blocks[0].K

    def member(self, i: int):
        return self.blocks[i]

    def dequant(self):
        return torch.cat([b.dequant() for b in self.blocks], dim=0)

    def bf16_cached(self):
        return torch.cat([b.bf16_cached() for b in self.blocks], dim=0)


def group_exl3(blocks: list, names: list[str]):
    from tools.exl3_linear import EXL3Block
    if len({b.kb for b in blocks}) == 1:
        return EXL3Block.group(blocks, names)
    return SplitGroup(blocks, names)


def load(path: str, device: str = "cuda", log=print, layers=None):
    """Load MiniCPM-o 5.5 EXL3 LLM trunk: returns `(idx, W, banks, timing)`."""
    t0 = time.time()
    tiles = apply_tiles()
    idx = MiniCPMOPackIndex.open(path)
    idx.audit()
    c = idx.cfg
    W: dict = {}
    timing = {"index_s": round(time.time() - t0, 2), "tiles": tiles, "mtp": False,
              "head": "exl3" if idx.has_exl3_head else "bf16"}
    lay = range(c.num_hidden_layers) if layers is None else layers

    t1 = time.time()
    for n, t in idx.tensors.items():
        if n.startswith("mtp.") or t.kind == "expert" or n.endswith(".mul1"):
            continue
        li = int(n.split(".")[1]) if n.startswith("layers.") else None
        if li is not None and li not in lay:
            continue
        if t.kind == "exl3":
            if not n.endswith(".trellis"):
                continue
            base = n[:-len(".trellis")]
            if ".shared_expert." in base:
                continue
            W[base + ".weight"] = idx.exl3(base, device, out_fp32=(base == "lm_head"))
        else:
            W[n] = idx.read(n, device)

    # Ensure lm_head.weight is sliced to vocab_size; use FP16 when representable (10-bit mantissa vs
    # BF16's 7-bit; max abs ~0.29 -> ~5e-12 mean diff) to unlock `fn_kernels.gemv` at ~254 GB/s.
    if isinstance(W.get("lm_head.weight"), torch.Tensor):
        lh = W["lm_head.weight"]
        if lh.shape[0] > c.vocab_size:
            lh = lh[:c.vocab_size]
        if lh.dtype == torch.bfloat16 and float(lh.abs().max().item()) <= 65000.0:
            W["lm_head.weight"] = lh.to(torch.float16).contiguous()
        else:
            W["lm_head.weight"] = lh.to(torch.bfloat16).contiguous()

    timing["dense_s"] = round(time.time() - t1, 2)

    for li in lay:
        p = f"layers.{li}."
        if c.is_linear(li):
            a = p + "linear_attn."
            W[a + "qkvz"] = group_exl3([W[a + "in_proj_qkv.weight"], W[a + "in_proj_z.weight"]], ["qkv", "z"])
            W[a + "ab"] = torch.cat([W[a + "in_proj_a.weight"], W[a + "in_proj_b.weight"]]).to(torch.float16).contiguous()
        else:
            a = p + "self_attn."
            W[a + "qkv"] = group_exl3([W[a + f"{x}_proj.weight"] for x in ("q", "k", "v")], ["q", "k", "v"])
        W[p + "mlp.router"] = torch.cat([
            W[p + "mlp.gate.weight"], W[p + "mlp.shared_expert_gate.weight"],
        ]).to(torch.float16).contiguous()

    t1 = time.time()
    banks = {}
    for li in lay:
        banks[li] = load_banks(idx, li, device)
        if log and li % 10 == 9:
            log(f"[minicpmo-load] experts through layer {li}: {time.time() - t1:.1f} s")
    timing["experts_s"] = round(time.time() - t1, 2)

    if DROP_SHARD_CACHE:
        timing["shard_cache_dropped_gb"] = round(
            drop_cache([os.path.join(idx.path, f) for f in idx.files]) / 1e9, 1
        )
    timing["total_s"] = round(time.time() - t0, 2)
    if log:
        log(f"[minicpmo-load] {path}: {timing}")
    return idx, W, banks, timing
