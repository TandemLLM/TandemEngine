"""NemotronH's tiny model on its board engine: tests/test_nemotron_h_engine.py's `tiny("tiny")` (Mamba, attention
and MoE layers, BF16), on the CPU under TRITON_INTERPRET=1. The joint pass is `verify_multi`; the cache state is
`NemotronHCacheState`'s."""

from __future__ import annotations

from families.base import BoardDriver, one_ulp

NEEDS = "triton"
#: a weight the row pass reads at every call (the first layer's norm, `_rows`)
PERTURB = "layers.0.norm.weight"


def build(perturb: bool = False) -> BoardDriver:
    from engine.models.nemotron_h.serving import NemotronHCacheState
    from tests.test_nemotron_h_engine import tiny
    cfg, eng, _ = tiny("tiny")
    if perturb:
        one_ulp(eng.W[PERTURB])
    return BoardDriver("nemotron_h", eng, NemotronHCacheState, 256)
