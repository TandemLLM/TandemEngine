"""GPU regression tests for SM121a chunk attention OOB bounds (00:02:52 Xid 13) and
multi-lane descriptor cache pinning under CUDA graph capture (18:36:43 Xid 13).

Requires an SM12x CUDA GPU (DGX Spark GB10). Skipped cleanly on CPU-only hosts.
Run on Spark (when :8000 is idle or within a hold):
    python tests/gpu/test_sm121_rel_sink_chunk_bounds_gpu.py
"""

from __future__ import annotations

import gc
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import torch  # noqa: E402


def _require_sm12x():
    from scriptmode import Skip
    from tools.k_sm121_mma import is_sm12x_cuda
    if not is_sm12x_cuda():
        raise Skip("requires SM12x CUDA GPU (DGX Spark GB10)")


def test_rel_sink_attn_chunk_sm121_hazardous_tail_lengths_global_and_swa():
    """Cold prefill lengths where the final 64-row CTA has OOB rows (`mr >= M`):
    specifically M=1025..1030 on global layers (exact 00:02:52 crash) and M=257..966 on SWA.
    Synchronizes after every call so any illegal shared-memory load fails immediately."""
    _require_sm12x()
    from tools.k_rel_sink_attn import rel_sink_attn_reference
    from tools.k_sm121_mma import rel_sink_attn_chunk_sm121_cuda

    dev = torch.device("cuda")
    torch.manual_seed(42)
    Hq, Hk, D, D_rel, rel_ext = 24, 8, 128, 16, 1024
    rp = (torch.randn(Hq, D_rel, rel_ext, device=dev, dtype=torch.bfloat16) * 0.05).contiguous()

    # Exact hazardous tail lengths across both SWA (window=1024) and global (window=0).
    lengths = (1, 17, 63, 64, 65, 129, 257, 321, 385, 513, 641, 769, 961, 966, 1024, 1025, 1030, 1089)
    for window in (0, 1024):
        for M in lengths:
            q = (torch.randn(M, Hq, D, device=dev, dtype=torch.bfloat16) * 0.2).contiguous()
            k = (torch.randn(Hk, M, D, device=dev, dtype=torch.bfloat16) * 0.2).contiguous()
            v = (torch.randn(Hk, M, D, device=dev, dtype=torch.bfloat16) * 0.2).contiguous()
            rh = (torch.randn(M, Hq, D_rel, device=dev, dtype=torch.bfloat16) * 0.2).contiguous()
            sinks = (torch.randn(M, Hq, device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
            pos = torch.arange(M, device=dev, dtype=torch.int64)
            gate = torch.randn(M, Hq * D, device=dev, dtype=torch.bfloat16) * 0.2

            out = rel_sink_attn_chunk_sm121_cuda(
                q, k, v, rh, rp, sinks, pos,
                kv_start=0, window=window, rel_extent=rel_ext, gate=gate,
            )
            torch.cuda.synchronize()
            assert out.shape == (M, Hq * D) and torch.isfinite(out).all(), (window, M)

            # Spot-check numerical parity against reference on key boundary lengths.
            if M in (1, 65, 257, 1025, 1030):
                dist = pos[:, None] - pos[None, :]
                mask_vis = (dist >= 0) if window == 0 else ((dist >= 0) & (dist < window))
                ref = rel_sink_attn_reference(
                    q, k, v, rh, rp, sinks, pos, pos, rel_ext, mask_vis=mask_vis,
                )
                ref_gated = (ref.float() * torch.sigmoid(gate.float())).to(torch.bfloat16)
                diff = (out.float() - ref_gated.float()).abs().max().item()
                assert diff < 0.05, f"window={window} M={M} max_diff={diff}"

    # Multi-chunk prefill with non-zero kv_start and non-multiple-of-64 query tail.
    for window in (0, 1024):
        kv_start, M = 256, 65
        kv_len = 512 + M
        q = (torch.randn(M, Hq, D, device=dev, dtype=torch.bfloat16) * 0.2).contiguous()
        k = (torch.randn(Hk, kv_len, D, device=dev, dtype=torch.bfloat16) * 0.2).contiguous()
        v = (torch.randn(Hk, kv_len, D, device=dev, dtype=torch.bfloat16) * 0.2).contiguous()
        rh = (torch.randn(M, Hq, D_rel, device=dev, dtype=torch.bfloat16) * 0.2).contiguous()
        sinks = (torch.randn(M, Hq, device=dev, dtype=torch.bfloat16) * 0.1).contiguous()
        q_pos = torch.arange(kv_start + 512, kv_start + 512 + M, device=dev, dtype=torch.int64)
        kv_pos = torch.arange(kv_start, kv_start + kv_len, device=dev, dtype=torch.int64)
        gate = torch.randn(M, Hq * D, device=dev, dtype=torch.bfloat16) * 0.2
        out = rel_sink_attn_chunk_sm121_cuda(
            q, k, v, rh, rp, sinks, q_pos,
            kv_start=kv_start, window=window, rel_extent=rel_ext, gate=gate,
        )
        torch.cuda.synchronize()
        dist = q_pos[:, None] - kv_pos[None, :]
        mask_vis = (dist >= 0) if window == 0 else ((dist >= 0) & (dist < window))
        ref = rel_sink_attn_reference(q, k, v, rh, rp, sinks, q_pos, kv_pos, rel_ext, mask_vis=mask_vis)
        ref_gated = (ref.float() * torch.sigmoid(gate.float())).to(torch.bfloat16)
        diff = (out.float() - ref_gated.float()).abs().max().item()
        assert torch.isfinite(out).all() and diff < 0.05, f"offset window={window} max_diff={diff}"


def test_captured_multi_desc_survives_cache_churn_and_allocator_reuse():
    """Capture a real CUDA graph that reads a descriptor from `_get_multi_desc`, churn >200
    entries through the eager cache, allocate/overwrite freed GPU blocks, and replay."""
    _require_sm12x()
    from engine.models.inkling2 import describe as D

    dev = torch.device("cuda")
    owner = type("Owner", (), {})()
    out = torch.zeros(4, dtype=torch.int64, device=dev)

    def builder(val: int):
        def _b():
            return {"vals": torch.full((4,), val, dtype=torch.int64, device=dev)}
        return _b

    # Eager warmup on key 0, then CUDA graph capture on key 0.
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        d0 = D._get_multi_desc(owner, "_c", "_p", (0,), dev, builder(12345), max_eager=16)
        out.copy_(d0["vals"])
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        d_cap = D._get_multi_desc(owner, "_c", "_p", (0,), dev, builder(12345), max_eager=16)
        out.copy_(d_cap["vals"])
    torch.cuda.synchronize()

    # Churn 200 distinct eager keys and overwrite reclaimed blocks.
    for k in range(1, 201):
        D._get_multi_desc(owner, "_c", "_p", (k,), dev, builder(k), max_eager=16)
    gc.collect()
    poison = [torch.full((4,), -999999, dtype=torch.int64, device=dev) for _ in range(64)]
    del poison
    torch.cuda.synchronize()

    out.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert out.tolist() == [12345, 12345, 12345, 12345], f"replayed corrupted descriptor: {out.tolist()}"
    g.reset()


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
