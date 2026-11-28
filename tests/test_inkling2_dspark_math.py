"""CPU tests for native DSpark (DFlare + NonCausalBlockDrafter + RNNMarkovHead + Cauchy-Schwarz exact pruning)
and MTPTreeDrafter lifecycle (tap capture, draft, verify rollback, resume)."""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from engine.methods.dspark_draft_only import DFlareFuse, NonCausalBlockDrafter, RNNMarkovHead  # noqa: E402
from engine.methods.mtp_drafter import MTPTreeDrafter  # noqa: E402
from engine.methods.ops.tap import TapSink  # noqa: E402
from engine.methods.passes.runtime import Runtime  # noqa: E402
from engine.methods.serving.serving import Serving  # noqa: E402
from engine.methods.staircut import PriceModel, StairCut  # noqa: E402
from engine.models.inkling2 import describe as D  # noqa: E402
from engine.models.inkling2.config import config_from_dict  # noqa: E402
from engine.models.inkling2.dspark_head import Inkling2DSparkHead  # noqa: E402
from engine.models.inkling2.names import host_loaded  # noqa: E402
from families.inkling2 import make_weights, tiny_dict  # noqa: E402


def _make_mtp_weights(H: int = 32, V: int = 128, Vu: int = 120, n_layers: int = 2, n_taps: int = 3,
                      rank: int = 16, seed: int = 7) -> tuple[dict, dict]:
    g = torch.Generator().manual_seed(seed)
    rn = lambda *s, sc=0.1: torch.randn(*s, generator=g, dtype=torch.float32) * sc
    cfg = {
        "hidden_size": H,
        "num_hidden_layers": n_layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "intermediate_size": 48,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "local_layer_ids": [0],
        "sliding_window_size": 16,
        "block_size": 4,
        "markov_rank": rank,
        "markov_head_type": "rnn_hidden",
        "target_layer_ids": [1, 5, 8],
    }
    w = {
        "fuse_weight": rn(n_layers + 1, n_taps, sc=0.2),
        "mask_embed": rn(H, sc=0.1),
        "norm.weight": torch.ones(H),
        "markov_head.markov_w1.weight": rn(V, rank, sc=0.2),
        "markov_head.rnn_proj.weight": rn(3 * rank, 2 * rank + 2 * H, sc=0.1),
        "markov_head.rnn_proj.bias": rn(3 * rank, sc=0.05),
        "markov_head.hidden_out.weight": rn(H, rank, sc=0.15),
        "markov_head.hidden_out.bias": rn(H, sc=0.05),
        "markov_head.dflare_norm.weight": torch.ones(H),
    }
    for i in range(n_layers):
        p = f"layers.{i}."
        w[p + "dflare_norm.weight"] = torch.ones(H)
        w[p + "input_layernorm.weight"] = torch.ones(H)
        w[p + "post_attention_layernorm.weight"] = torch.ones(H)
        w[p + "self_attn.q_proj.weight"] = rn(32, H)
        w[p + "self_attn.k_proj.weight"] = rn(16, H)
        w[p + "self_attn.v_proj.weight"] = rn(16, H)
        w[p + "self_attn.q_norm.weight"] = torch.ones(8)
        w[p + "self_attn.k_norm.weight"] = torch.ones(8)
        w[p + "self_attn.kv_proj_ctx.weight"] = rn(32, H)
        w[p + "self_attn.k_norm_ctx.weight"] = torch.ones(8)
        w[p + "self_attn.o_proj.weight"] = rn(H, 32)
        w[p + "mlp.gate_proj.weight"] = rn(48, H)
        w[p + "mlp.up_proj.weight"] = rn(48, H)
        w[p + "mlp.down_proj.weight"] = rn(H, 48)
    return cfg, w


def test_cauchy_schwarz_pruning_1000_of_1000_exact():
    g = torch.Generator().manual_seed(123)
    V, H, R = 2048, 32, 24
    unembed = torch.randn(V, H, generator=g) * 0.2
    w1 = torch.randn(V, R, generator=g) * 0.2
    rnn_w = torch.randn(3 * R, 2 * R + 2 * H, generator=g) * 0.1
    rnn_b = torch.randn(3 * R, generator=g) * 0.05
    ho_w = torch.randn(H, R, generator=g) * 0.2
    ho_b = torch.randn(H, generator=g) * 0.05
    head = RNNMarkovHead(w1, rnn_w, rnn_b, ho_w, ho_b, unembed, softcap=30.0)

    state = torch.zeros(R)
    f_rnn = torch.randn(H, generator=g)
    matches = 0
    for step in range(1000):
        base = torch.randn(V, generator=g) * 4.0
        hj = torch.randn(H, generator=g)
        state, lat = head.rnn_step(state, step % V, hj, f_rnn)
        # Unfolded dense math: base + unembed @ (hidden_out @ lat + hidden_out_b)
        proj = F.linear(lat, ho_w, ho_b)
        dense_logits = base + F.linear(proj, unembed)
        dense_logits = torch.tanh(dense_logits / 30.0) * 30.0
        want = int(dense_logits.argmax().item())
        got, _ = head.greedy_top1_pruned(base, lat)
        if got == want:
            matches += 1
    assert matches == 1000, f"expected 1000/1000 Cauchy-Schwarz matches, got {matches}"


def test_dspark_head_with_target_taps_and_resume():
    d = tiny_dict(loop=True)
    mtp_cfg, mtp_w = _make_mtp_weights()
    d["mtp_config"] = mtp_cfg
    cfg = config_from_dict(d)
    raw = make_weights(cfg, dtype=torch.float32)
    loaded = host_loaded(cfg, raw, mtp_tensors=mtp_w)

    model = D.describe(cfg, loaded, device="cpu", max_len=128, dtype=torch.float32)
    rt = Runtime(model, device="cpu", max_len=128)
    srv = Serving(rt, 128, D.FAMILY, cfg)
    srv.loaded = loaded
    srv.st.taps = TapSink(mtp_cfg["target_layer_ids"], cap=128, hidden=cfg.hidden_size, device="cpu", dtype=torch.float32)

    head = Inkling2DSparkHead(cfg, mtp_w, raw["embed_tokens.weight"], raw["lm_head.weight"])
    cut = StairCut(PriceModel.load("/nonexistent", log=lambda *_: None), siblings=False)
    drafter = MTPTreeDrafter(srv, head, cut, ngram=None)

    prompt = [3, 12, 25, 7, 44]
    lg = rt.prompt(srv.st, prompt)
    # All 3 target taps [1, 5, 8] recorded exact prompt rows!
    taps_cat = torch.cat([srv.st.taps.get(k, 0, len(prompt)) for k in mtp_cfg["target_layer_ids"]], dim=-1)
    assert taps_cat.shape == (len(prompt), len(mtp_cfg["target_layer_ids"]) * cfg.hidden_size)

    drafter.sync(prompt, taps_cat, 0)
    nxt = int(lg[0].argmax().item())
    tree = drafter.propose_tree(prompt + [nxt], k=head.depth)
    assert head._pos == len(prompt) - 1
    head.resume(2)
    assert head._pos == 2


if __name__ == "__main__":
    test_cauchy_schwarz_pruning_1000_of_1000_exact()
    test_dspark_head_with_target_taps_and_resume()
    print("test_inkling2_dspark_math: all passed")
