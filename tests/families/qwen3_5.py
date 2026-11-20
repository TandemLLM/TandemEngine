"""The 27B's tiny model (engine/model.py): the refactor gate's fp32 model (tests/test_refactor_gate.py `config`,
`TinyWeights`) on the served class with its cold verbs (engine/models/qwen3_5/adapter.py). A lane is an engine
over the same weights (the 27B holds one sequence an engine); the joint pass is `engine.model.forward_tree_multi`.
The fused kernels and the chain delegate off, as the CPU tests of the joint pass run them
(tests/test_parallel_verify.py)."""

from __future__ import annotations

import os

for _k in ("NORM", "GDN", "HEAD", "ATTN", "GDNBLOCK", "GDNTREE", "GDNPRE"):
    os.environ.setdefault(f"QWEN38_FUSED_{_k}", "0")
os.environ.setdefault("QWEN38_TREE_CHAIN_DELEGATE", "0")

from families.base import Driver, one_ulp  # noqa: E402

NEEDS = "torch"
MAX_LEN = 256
PERTURB = "layers.0.input_layernorm.weight"


class Qwen35Driver(Driver):
    family = "qwen3_5"
    joint_kind = "joint"

    def __init__(self, cfg, w):
        self.cfg, self.w = cfg, w

    def lane(self):
        import torch
        from engine.models.qwen3_5.adapter import Qwen38Engine
        eng = Qwen38Engine(self.cfg, self.w, max_len=MAX_LEN, device="cpu")
        eng.kv.k = eng.kv.k.to(torch.float32)
        eng.kv.v = eng.kv.v.to(torch.float32)
        eng.state.conv = eng.state.conv.to(torch.float32)
        return eng

    def prefill(self, eng, tokens):
        import torch
        return eng.forward(torch.tensor(tokens), start=0, last_only=True).reshape(-1).float().clone()

    def decode(self, eng, token):
        import torch
        return eng.forward(torch.tensor([int(token)]), start=eng.kv.length, last_only=True).reshape(-1).float().clone()

    def verify(self, eng, tokens, parents):
        import torch
        return eng.forward_tree(torch.tensor(tokens), list(parents), start=eng.kv.length).float().clone()

    def commit(self, eng, path):
        eng.commit_tree(list(path))

    def block(self, eng, tokens):
        import torch
        return eng.forward_block(torch.tensor(tokens), start=eng.kv.length).float().clone()

    def rollback(self, eng, keep):
        eng.rollback_to(int(keep))

    def joint(self, items):
        import torch
        from engine.model import forward_tree_multi
        outs = forward_tree_multi([(eng, torch.tensor(t), list(p), eng.kv.length) for eng, t, p in items])
        return [o.float().clone() for o in outs]

    def state(self, eng):
        from families.base import layout
        cs = eng.cache_state()
        return layout(cs.sections(), cs.views(), eng.kv.length)

    def length(self, eng):
        return eng.kv.length


def build(perturb: bool = False) -> Driver:
    from tests.test_refactor_gate import TinyWeights, config
    cfg = config("bf16")
    w = TinyWeights(cfg, "bf16", seed=7)
    if perturb:
        one_ulp(w.t[PERTURB])
    return Qwen35Driver(cfg, w)
