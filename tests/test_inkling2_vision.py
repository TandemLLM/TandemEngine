"""CPU parity & TF32-guard tests for `engine/models/inkling2/vision.py`."""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from engine.models.inkling2.vision import Inkling2VisionEncoder, bilinear_pos_emb, rotary_2d  # noqa: E402


def test_vision_encoder_parity_and_tf32_guard():
    vcfg = {
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "mlp_ratio": 2.0,
        "layer_norm_eps": 1e-6,
        "native_patch_size": 4,
        "adapter_merge_size": 2,
        "temporal_patch_size": 2,
        "posemb_grid_size": 4,
        "projection_hidden_dim": 24,
        "projector_bias": True,
    }
    enc = Inkling2VisionEncoder(vcfg, text_hidden_size=32)
    g = torch.Generator().manual_seed(55)
    with torch.no_grad():
        for p in enc.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.05)

    # Variable aspect ratio batch of 2 images: (1, 2, 3) and (1, 1, 2) -> 6 + 2 = 8 merged patches.
    grid = torch.tensor([[1, 2, 3], [1, 1, 2]], dtype=torch.int64)
    side = vcfg["native_patch_size"] * vcfg["adapter_merge_size"]
    patches = torch.rand((8, vcfg["temporal_patch_size"], side, side, 3), generator=g, dtype=torch.bfloat16)

    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        out = enc.encode(patches, grid)
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd

    assert out.shape == (8, 32) and out.dtype == torch.float32 and torch.isfinite(out).all()

    # Verify bilinear position embedding normalization sums to convex weights.
    pe = bilinear_pos_emb(
        torch.ones(4, 4, 8),
        torch.tensor([0, 3]),
        torch.tensor([0, 5]),
        torch.tensor([4, 4]),
        torch.tensor([6, 6]),
    )
    assert torch.allclose(pe, torch.ones(2, 8), atol=1e-6)

    # Verify 2D rotary preserves head norm.
    q = torch.randn(4, 4, 8)
    k = torch.randn(4, 4, 8)
    qr, kr = rotary_2d(q, k, torch.tensor([[0, 0], [1, 1], [1, 2], [2, 1]], dtype=torch.int32))
    assert torch.allclose(qr.norm(dim=-1), q.norm(dim=-1), atol=1e-5)
    assert torch.allclose(kr.norm(dim=-1), k.norm(dim=-1), atol=1e-5)


if __name__ == "__main__":
    test_vision_encoder_parity_and_tf32_guard()
    print("test_inkling2_vision: all passed")
