"""Config, registry & weight-deduplication tests for `inkling2` (`inkling2_loop` and `inkling2`)."""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import torch  # noqa: E402

from engine.methods.serving.build import weights_bytes  # noqa: E402
from engine.models import REGISTRY, architecture  # noqa: E402
from engine.models.inkling2 import describe as D  # noqa: E402
from engine.models.inkling2.config import config_from_dict  # noqa: E402
from families.inkling2 import build_tiny, tiny_dict  # noqa: E402


def test_registry_and_config_both_modes():
    assert "inkling2" in REGISTRY
    for loop in (True, False):
        d = tiny_dict(loop=loop)
        arch = architecture(d)
        assert arch.name == "inkling2"
        cfg = config_from_dict(d)
        visits = cfg.visit_schedule()
        if loop:
            assert cfg.num_layer_visits == 8 and len(visits) == 8
            assert [v.phys_layer for v in visits] == [0, 1, 2, 1, 2, 1, 2, 3]
            assert [v.pass_idx for v in visits] == [0, 0, 0, 1, 1, 2, 2, 0]
            assert visits[1].save_prelude and not visits[1].pass_reset
            assert visits[3].pass_reset and visits[3].msg_slot == 0
            assert visits[5].pass_reset and visits[5].msg_slot == 0
            assert not visits[6].pass_reset and visits[6].msg_slot == 1
        else:
            assert cfg.num_layer_visits == 4 and len(visits) == 4
            assert [v.phys_layer for v in visits] == [0, 1, 2, 3]
            assert all(not v.save_prelude and not v.pass_reset for v in visits)


def test_weight_deduplication_across_loop_visits():
    cfg, loaded, raw = build_tiny(loop=True, dtype=torch.bfloat16)
    model = D.describe(cfg, loaded, device="cpu", max_len=128, dtype=torch.bfloat16)
    raw_bytes = sum(t.untyped_storage().nbytes() for t in raw.values())
    counted = weights_bytes(model)
    assert counted == raw_bytes, f"weight duplication detected: model={counted} != raw={raw_bytes}"


if __name__ == "__main__":
    test_registry_and_config_both_modes()
    test_weight_deduplication_across_loop_visits()
    print("test_inkling2_config: all passed")
