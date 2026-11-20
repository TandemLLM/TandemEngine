"""LFM2.5's tiny model on its board engine: tests/test_lfm2_moe_engine.py's `tiny()` (BF16 weights, BF16
experts), on the CPU under TRITON_INTERPRET=1. The joint pass is `verify_multi`; the cache state is
`Lfm2CacheState`'s."""

from __future__ import annotations

from families.base import BoardDriver, one_ulp

NEEDS = "triton"
#: a weight the row pass reads at every call (the first layer's norm, `_rows`)
PERTURB = "layers.0.operator_norm.weight"


def build(perturb: bool = False) -> BoardDriver:
    from engine.models.lfm2_moe.serving import Lfm2CacheState
    from tests.test_lfm2_moe_engine import tiny
    cfg, eng, _ = tiny()
    if perturb:
        one_ulp(eng.W[PERTURB])
    return BoardDriver("lfm2_moe", eng, Lfm2CacheState, 128)
