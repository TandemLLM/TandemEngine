"""Flint's tiny model on its board engine: tests/test_flint.py's `_tiny_engine()` (BF16 weights, BF16 experts,
sliding layers on a ring), on the CPU under TRITON_INTERPRET=1. The joint pass is `verify_multi`; the cache
state is `FlintCacheState`'s."""

from __future__ import annotations

from families.base import BoardDriver, one_ulp

NEEDS = "triton"
#: a weight the row pass reads at every call (the first layer's norm, `_rows`)
PERTURB = "layers.0.input_layernorm.weight"


def build(perturb: bool = False) -> BoardDriver:
    from engine.models.flint.serving import FlintCacheState
    from tests.test_flint import _tiny_engine
    cfg, _, eng = _tiny_engine()
    if perturb:
        one_ulp(eng.W[PERTURB])
    return BoardDriver("flint", eng, FlintCacheState, 512)
