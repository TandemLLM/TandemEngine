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


def test_model_card_and_tokenizer_contract():
    from engine.models.inkling2.tokenizer import Inkling2Tokenizer
    from server.model_card import card

    c = card({
        "pack": "inkling2-mini-nvfp4",
        "max_len": 262144,
        "max_output": 32768,
        "vision": True,
        "effort_caps": {"low": 1024, "medium": 8192, "high": 16384, "xhigh": 0},
    })
    assert c["model"] == "inkling-2-mini"
    assert c["capabilities"]["thinking"] is True
    assert c["capabilities"]["tools"] is True
    assert c["capabilities"]["vision"] is True
    assert c["capabilities"]["structured"] is True
    assert c["capabilities"]["parallel_tool_calls"] is True
    assert c["capabilities"]["effort_levels"] == ["off", "low", "medium", "high", "xhigh"]

    seen = {}

    class _DummyTok:
        def __len__(self):
            return 200058

        def apply_chat_template(self, messages, *args, **kwargs):
            seen["messages"] = messages
            seen["kwargs"] = kwargs
            return "rendered"

    tok = Inkling2Tokenizer(_DummyTok())
    assert len(tok) == 200058
    msgs = [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "w", "arguments": '{"city": "Berlin"}'}}]},
    ]
    tok.apply_chat_template(msgs, enable_thinking=False, tokenize=False, add_generation_prompt=True)
    assert seen["kwargs"].get("reasoning_effort") == "none"
    assert "enable_thinking" not in seen["kwargs"]
    assert seen["messages"][1]["tool_calls"][0]["function"]["arguments"] == {"city": "Berlin"}
    assert isinstance(msgs[1]["tool_calls"][0]["function"]["arguments"], str)


def test_vocab_alignment_and_grammar_penalty_contract():
    from engine import grammar
    from engine.penalty import PenaltySpec, PenaltyState

    d = tiny_dict(loop=True, vocab=128, unpadded_vocab=120)
    cfg = config_from_dict(d)
    assert cfg.vocab_size == cfg.unpadded_vocab_size == 120
    assert cfg.padded_vocab_size == 128

    cfg_b, loaded_b, _ = build_tiny(loop=True, dtype=torch.float32)
    model = D.describe(cfg_b, loaded_b, device="cpu", max_len=128, dtype=torch.float32)
    assert model.vocab == cfg_b.vocab_size == 120

    class _ByteTok:
        all_special_ids = [0, 1]
        eos_token_id = 1
        unk_token_id = None
        added_tokens_decoder = {0: "<bos>", 1: "<eos>"}

        def __init__(self):
            self._pieces = ["<bos>", "<eos>"] + [chr(32 + i) if i < 95 else f"t{i}" for i in range(2, 120)]

        def __len__(self):
            return len(self._pieces)

        def convert_ids_to_tokens(self, ids):
            return [self._pieces[i] for i in ids]

        def convert_tokens_to_ids(self, tok):
            return self._pieces.index(tok) if tok in self._pieces else None

        def decode(self, ids, skip_special_tokens=False):
            return "".join("" if (skip_special_tokens and i in (0, 1)) else self._pieces[i] for i in ids)

    btok = _ByteTok()
    v = grammar.Vocab.from_tokenizer(btok, cfg_b.vocab_size)
    g = grammar.Grammar(r'\{"a":1\}', v)
    cons = grammar.Constraint(g, frozenset([1]), "cpu")
    pen = PenaltyState(PenaltySpec(rep=1.05), cfg_b.vocab_size, "cpu")
    pen.seed([2, 3])
    row = torch.zeros(cfg_b.vocab_size, dtype=torch.float32)
    pen.apply_single(row)
    cons.apply_single(row)
    assert torch.isfinite(row[btok.convert_tokens_to_ids("{")])
    assert torch.isinf(row[btok.convert_tokens_to_ids("x")])


if __name__ == "__main__":
    test_registry_and_config_both_modes()
    test_weight_deduplication_across_loop_visits()
    test_model_card_and_tokenizer_contract()
    test_vocab_alignment_and_grammar_penalty_contract()
    print("test_inkling2_config: all passed")
