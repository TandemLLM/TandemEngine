"""PhaseAttn-style packed KV for the NoPE sparse MQA op (`tools/phase_kv.py`).

CPU-only: the codec's numerics, and the op end to end on the tiny hybrid model of
`test_shared_wide_gdp_dsa_ops.py` (prompt, decode, tree verify + commit) against the FP8 build.
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine.methods.ops.attn_sparse_mqa import AttnSparseMQA  # noqa: E402
from tools.phase_kv import (  # noqa: E402
    KEY_SHRINKAGE,
    PHASE_FORMATS,
    PhaseCodec,
    gaussian_codebook,
    pack6,
    randomized_hadamard,
    row_bytes,
    unpack6,
)
import test_shared_wide_gdp_dsa_ops as T  # noqa: E402

FORMATS = sorted(PHASE_FORMATS)


def test_hadamard_is_orthogonal():
    rh = randomized_hadamard(256)
    assert torch.allclose(rh @ rh.T, torch.eye(256), atol=1e-5)


def test_pack6_roundtrip():
    idx = torch.randint(0, 64, (7, 64), dtype=torch.int64)
    packed = pack6(idx)
    assert packed.shape == (7, 48) and packed.dtype == torch.uint8
    assert torch.equal(unpack6(packed, 64), idx)


@pytest.mark.parametrize("fmt", FORMATS)
def test_codec_keeps_the_carrier_and_beats_plain_quantization(fmt):
    torch.manual_seed(0)
    n, d = 4096, 256
    codec = PhaseCodec(fmt, d)
    mu = torch.randn(d) * 2.0
    sig = torch.rand(d) * 0.5 + 0.05
    k = mu + torch.randn(n, d) * sig
    v = torch.randn(n, d) * 0.3 + 0.7
    codec.fit(k[:2048], v[:2048])
    pk, pr = codec.encode_k(k)
    assert pk.shape == (n, row_bytes(fmt, d)) and pk.dtype == torch.uint8
    assert pr.shape == (n, 1) and pr.dtype == torch.float16
    k2 = codec.decode_k(pk, pr, torch.float32)
    # error against the varying part (the carrier is stored exactly and is not what is quantized)
    rel = float((k2 - k).norm() / (k - k.mean(0)).norm())
    levels = 4 if fmt == "phase2" else 3
    lo, hi = k.min(0).values, k.max(0).values
    step = (hi - lo) / (levels - 1)
    naive = torch.round((k - lo) / step).clamp(0, levels - 1) * step + lo
    rel_naive = float((naive - k).norm() / (k - k.mean(0)).norm())
    # a 4-D Gaussian codebook at 2 / 1.5 bits per element: theory gives sqrt(2^-2R) = 0.25 / 0.35,
    # the per-token scale and the water-filling weights cost a little more
    assert rel < (0.5 if fmt == "phase2" else 0.62)
    assert rel < rel_naive * 0.8
    assert float((k2.mean(0) - k.mean(0)).norm() / k.mean(0).norm()) < 0.01   # the carrier survives
    pv, vr = codec.encode_v(v)
    v2 = codec.decode_v(pv, vr, torch.float32)
    assert float((v2 - v).norm() / (v - v.mean(0)).norm()) < (0.5 if fmt == "phase2" else 0.62)


def test_codec_requires_a_gauge_and_decode_rows_matches_decode():
    codec = PhaseCodec("phase2", 256)
    with pytest.raises((TypeError, AttributeError)):
        codec.encode_k(torch.randn(4, 256))
    torch.manual_seed(1)
    k = torch.randn(64, 256) * 0.4 + 1.0
    v = torch.randn(64, 256) * 0.4
    codec.fit(k, v)
    pk, pr = codec.encode_k(k)
    rows = torch.tensor([3, 40, 7, 63])
    part = codec.decode_rows("k", pk, pr, rows, torch.float32)
    assert torch.equal(part, codec.decode_k(pk.index_select(0, rows), pr.index_select(0, rows), torch.float32))


def test_unknown_format_is_rejected():
    with pytest.raises(ValueError):
        AttnSparseMQA(layer=0, qkv=None, out=None, indexer=None, kv_format="q4")
    with pytest.raises(ValueError):          # not a power of two
        AttnSparseMQA(layer=0, qkv=None, out=None, indexer=None, head_dim=192, kv_format="phase2")
    with pytest.raises(ValueError):          # 6-bit codes pack four at a time
        AttnSparseMQA(layer=0, qkv=None, out=None, indexer=None, head_dim=8, kv_format="phase15")
    # NaN rows are refused, not packed
    c = PhaseCodec("phase2", 256)
    c.fit(torch.randn(8, 256), torch.randn(8, 256))
    bad = torch.randn(4, 256)
    bad[1, 3] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        c.encode_k(bad)


def test_the_gauge_travels_with_the_state():
    """The gauge is a section of the state so rows restored into another state (prefix cache,
    disk cache, spill, a side slot) decode identically to the original."""
    model = T._build_tiny_hybrid_model("cpu", smqa_kv="phase2")
    rt = T.Runtime(model, device="cpu", max_len=64)
    src = rt.new_state(64)
    prompt = [3, 17, 5, 42, 11, 29, 8, 63, 2, 19, 71, 4]
    rt.prompt(src, prompt, head="last")
    op = next(o for o in model.sites[1].mixer.__dict__.values() if isinstance(o, AttnSparseMQA)) \
        if hasattr(model.sites[1], "mixer") else None
    assert src["smqa.gauge.1"].shape == (4, 256)
    assert float(src["smqa.gauge.1"][1].abs().sum()) > 0            # fitted

    dst = rt.new_state(64)
    dst.restore(src.clone())
    for (name, t_src, axis), (_, t_dst, _) in zip(src.views(), dst.views()):
        t_dst[: int(src.length)].copy_(t_src[: int(src.length)])
    dst.length = src.length
    assert torch.equal(dst["smqa.gauge.1"], src["smqa.gauge.1"])

    a = rt.decode(10, src)["logits"][0].clone()
    b = rt.decode(10, dst)["logits"][0].clone()
    assert float((a.float() - b.float()).abs().max()) < 0.02


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA and Triton")
def test_fused_decode_matches_the_pytorch_path(fmt):
    """The fused Triton kernel that unpacks the selected rows, against the PyTorch decode, on CUDA."""
    from tools.k_phase_mqa import phase_decode_rows
    torch.manual_seed(5)
    dev = torch.device("cuda")
    d, rows = 256, 300
    codec = PhaseCodec(fmt, d, device=dev)
    k = torch.randn(rows, d, device=dev) * 0.4 + 1.0
    v = torch.randn(rows, d, device=dev) * 0.4
    codec.fit(k, v)
    pk, pr = codec.encode_k(k)
    pv, vr = codec.encode_v(v)
    sel = torch.arange(rows, device=dev)
    for packed, rms, want, which in ((pk, pr, codec.decode_k(pk, pr, torch.float32), "k"),
                                     (pv, vr, codec.decode_v(pv, vr, torch.float32), "v")):
        got = phase_decode_rows(packed, rms, sel, d, codec, which=which)
        assert got is not None and got.dtype == torch.bfloat16
        assert float((got.float() - want).abs().max()) < 0.02
    # a subset, in another order, padded rows at the end of the last tile
    sub = torch.tensor([299, 0, 17, 250, 3], device=dev)
    got = phase_decode_rows(pk, pr, sub, d, codec)
    assert torch.equal(got, phase_decode_rows(pk, pr, sel, d, codec)[sub])


@pytest.mark.parametrize("d,topk,n", [(128, 2048, 20000), (64, 256, 6000), (256, 512, 12000)])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA and Triton")
def test_packed_indexer_keys_select_what_the_reference_selects(d, topk, n):
    """The indexer's scoring kernels with packed keys (chunk and row regimes) against a PyTorch
    reference on the decoded keys: same top-k up to boundary swaps. Three geometries, because the
    packed tile is built from its four component tiles (never an interleaved dot operand)."""
    import torch.nn.functional as F
    from tools.k_dsa import dsa_select_chunk, dsa_select_rows
    torch.manual_seed(3)
    dev = torch.device("cuda")
    q, h = 32, 4
    start = n - q
    keys = F.layer_norm(torch.randn(n, d, device=dev), (d,)) * 1.2 + 0.3
    qf = torch.randn(q, h, d, device=dev) * 0.5
    w_eff = torch.rand(q, h, device=dev) + 0.2
    q_u8 = (qf / qf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) * 100).clamp(-448, 448)
    q_u8 = q_u8.to(torch.float8_e4m3fn).view(torch.uint8)
    qf8 = q_u8.view(torch.float8_e4m3fn).float()
    causal = torch.arange(n, device=dev)[None, :] <= (start + torch.arange(q, device=dev))[:, None]
    codec = PhaseCodec("phase3", d, device=dev)
    codec.fit(keys[:4096])
    pk, pr = codec.encode_k(keys)
    kd = codec.decode_k(pk, pr, torch.float32)

    def ref(kf):
        s = torch.einsum("qhn,qh->qn", F.relu(torch.einsum("qhd,nd->qhn", qf8, kf)), w_eff)
        return s.masked_fill(~causal, float("-inf"))

    def agree(a, b):
        return sum(len(set(a[i][a[i] >= 0].tolist()) & set(b[i][b[i] >= 0].tolist())) / topk for i in range(a.shape[0])) / a.shape[0]

    got = dsa_select_chunk(q_u8, w_eff, pk, pr, start, topk, phase=(pk, pr, codec))
    want = torch.topk(ref(kd), topk, dim=-1).indices.to(torch.int32)
    # a prompt chunk decodes its keys once into FP8 rows and scans those, so the scan differs from
    # a reference on the decoded keys by the FP8 step (boundary swaps); the rows are the same
    assert agree(got, want) > 0.95
    lt = n - 2
    ctl = torch.tensor([[lt + 2, lt], [lt + 2, lt]], device=dev, dtype=torch.int32)
    anc = torch.tensor([[lt, lt + 1], [lt, lt + 1]], device=dev, dtype=torch.int32)
    got = dsa_select_rows(q_u8[:2], w_eff[:2], pk, pr, ctl, anc, topk, k_bucket=n, phase=(pk, pr, codec))
    for r in (0, 1):
        a = anc[r].to(torch.long)
        sa = torch.einsum("hn,h->n", F.relu(torch.einsum("hd,nd->hn", qf8[r], kd[a])), w_eff[r])
        w = torch.topk(torch.cat([ref(kd)[r, :lt], sa]), topk).indices
        w = torch.where(w < lt, w, a[(w - lt).clamp(0, 1)]).to(torch.int32)
        assert len(set(got[r][got[r] >= 0].tolist()) & set(w.tolist())) / topk > 0.99


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA and Triton")
def test_fused_attention_matches_and_is_row_invariant(fmt):
    """The split-row decode-inside-attention kernel: the same answer as decode-then-attend (up to
    the kernel's rounding), and bit-identical for a row whatever the batch it is computed in (the
    engine's self-check requires a verify block to reproduce its decode rows)."""
    from tools.k_phase_mqa import phase_decode_rows, phase_mqa_fwd
    from tools.k_sparse_mqa import sparse_mqa_fwd
    torch.manual_seed(7)
    dev = torch.device("cuda")
    d, rows, h, topk = 256, 6000, 16, 128
    codec = PhaseCodec(fmt, d, device=dev)
    k = torch.randn(rows, d, device=dev) * 0.4 + 1.0
    v = torch.randn(rows, d, device=dev) * 0.4
    codec.fit(k, v)
    pk, pr = codec.encode_k(k)
    pv, vr = codec.encode_v(v)
    q = (torch.randn(32, h, d, device=dev) * 0.5).to(torch.bfloat16)
    idx = torch.randint(0, rows, (32, topk), device=dev, dtype=torch.int32)
    idx[:, -4:] = -1
    got = phase_mqa_fwd(q[:8], pk, pr, pv, vr, idx[:8], codec, d ** -0.5)
    assert got is not None and got.shape == (8, h, d)
    flat = idx[:8].reshape(-1).to(torch.long).clamp_min(0)
    pos = torch.arange(8 * topk, dtype=torch.int32, device=dev).reshape(8, topk)
    want = sparse_mqa_fwd(q[:8], phase_decode_rows(pk, pr, flat, d, codec),
                          phase_decode_rows(pv, vr, flat, d, codec, which="v"),
                          torch.where(idx[:8] >= 0, pos, torch.full_like(pos, -1)), scaling=d ** -0.5, fp8=False)
    assert float((got.float() - want.float()).abs().max()) < 0.01
    for m in (1, 2, 25, 32):
        batch = phase_mqa_fwd(q[:m], pk, pr, pv, vr, idx[:m], codec, d ** -0.5)
        assert torch.equal(batch[0], got[0]), f"row 0 differs at batch size {m}"


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA and Triton")
def test_fused_attention_answers_zero_for_a_row_with_nothing_selected(fmt):
    """A query row whose selected indices are all -1 has no keys to attend to: the fused kernel
    answers 0, as the reference kernel does, and never NaN (the merge of empty slices)."""
    from tools.k_phase_mqa import phase_mqa_fwd
    torch.manual_seed(11)
    dev = torch.device("cuda")
    d, rows, h, topk = 256, 4096, 16, 64
    codec = PhaseCodec(fmt, d, device=dev)
    k = torch.randn(rows, d, device=dev) * 0.4 + 1.0
    v = torch.randn(rows, d, device=dev) * 0.4
    codec.fit(k, v)
    pk, pr = codec.encode_k(k)
    pv, vr = codec.encode_v(v)
    q = (torch.randn(3, h, d, device=dev) * 0.5).to(torch.bfloat16)
    idx = torch.randint(0, rows, (3, topk), device=dev, dtype=torch.int32)
    idx[1] = -1                                    # the middle row selects nothing
    got = phase_mqa_fwd(q, pk, pr, pv, vr, idx, codec, d ** -0.5)
    assert got is not None and got.shape == (3, h, d)
    assert torch.isfinite(got.float()).all()
    assert int(got[1].float().abs().sum()) == 0
    assert int(got[0].float().abs().sum()) > 0 and int(got[2].float().abs().sum()) > 0


def test_phase_attend_gathers_exactly_the_selected_rows():
    """The index remapping of the phase paths, checked against the reference kernel on exact rows:
    a codec that returns the rows themselves must give the BF16 answer."""
    torch.manual_seed(3)
    rows, d, h, m, topk = 64, 256, 16, 5, 8
    kc = torch.randn(rows, d)
    vc = torch.randn(rows, d)
    q = torch.randn(m, h, d)
    idx = torch.full((m, topk), -1, dtype=torch.int32)
    for i in range(m):
        idx[i, :6] = torch.randint(0, rows, (6,), dtype=torch.int32)
    op = AttnSparseMQA(layer=0, qkv=None, out=None, indexer=None, heads=h, head_dim=d, kv_format="phase2")

    class Exact:
        def decode_rows(self, which, packed, rms, sel, out_dtype=torch.bfloat16, chunk=32768):
            return (kc if which == "k" else vc).index_select(0, sel).to(out_dtype)

    st = {op.k_name: kc, op.kr_name: None, op.v_name: vc, op.vr_name: None}
    from tools.k_sparse_mqa import sparse_mqa_reference
    ref = sparse_mqa_reference(q, kc.to(torch.bfloat16), vc.to(torch.bfloat16), idx, scaling=op.scaling, fp8=False)
    got_rows = op._phase_attend_rows(Exact(), q, st, idx, op.scaling)
    got_chunk = op._phase_attend_chunk(Exact(), q, st, idx, kc[-m:], vc[-m:], rows - m, op.scaling)
    assert torch.allclose(got_rows.float(), ref.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(got_chunk.float(), ref.float(), atol=2e-2, rtol=2e-2)


def test_a_restore_into_a_used_state_reloads_the_gauge():
    """A codec cached for a state re-reads the gauge on every call, so restoring another state
    in place (prefix cache on a used lane, spill restore) decodes under the restored gauge."""
    model = T._build_tiny_hybrid_model("cpu", smqa_kv="phase2")
    rt = T.Runtime(model, device="cpu", max_len=64)
    a, b = rt.new_state(64), rt.new_state(64)
    rt.prompt(a, [3, 17, 5, 42, 11, 29, 8, 63, 2, 19, 71, 4], head="last")      # gauge A
    rt.prompt(b, [7, 9, 13, 21, 34, 55, 89, 12, 6, 44, 23, 1], head="last")     # gauge B
    assert not torch.equal(a["smqa.gauge.1"], b["smqa.gauge.1"])
    # restore B into A in place: every section and every view, A's codec stays cached
    for (name, t_b), (_, t_a) in zip(b.sections().items(), a.sections().items()):
        t_a.copy_(t_b)
    for (_, t_b, ax), (_, t_a, _) in zip(b.views(), a.views()):
        t_a[: int(b.length)].copy_(t_b[: int(b.length)])
    a.length = b.length
    x = rt.decode(10, a)["logits"][0].clone()
    y = rt.decode(10, b)["logits"][0].clone()
    assert float((x.float() - y.float()).abs().max()) < 0.02


def _run(fmt):
    model = T._build_tiny_hybrid_model("cpu", smqa_kv=fmt)
    rt = T.Runtime(model, device="cpu", max_len=64)
    st = rt.new_state(64)
    prompt = [3, 17, 5, 42, 11, 29, 8, 63, 2, 19, 71, 4]
    p_logits = rt.prompt(st, prompt, head="last").clone()
    d1 = rt.decode(10, st)["logits"][0].clone()
    st.length += 1
    rb = rt.verify([20, 30, 40, 50, 60], [-1, 0, 1, 0, 3], st)
    v_logits = rb["logits"][0].clone()
    rt.commit(st, [0, 3, 4])
    st.length += 3
    d2 = rt.decode(77, st)["logits"][0].clone()
    views = {name: (tuple(t.shape), t.dtype) for (name, t, _axis) in st.views()}
    return p_logits, d1, v_logits, d2, views, st


@pytest.mark.parametrize("fmt", FORMATS)
def test_op_phase_kv_matches_fp8_within_quantization_noise(fmt):
    """End to end on the tiny hybrid model. Its weights are random, so there is no redundancy to
    absorb a 2-bit KV: the logits move by a few tenths (cosine about 0.97) where FP8 moves them by
    0.04. The real model's numbers are in the measurement report, not in this test."""
    ref = _run(None)
    got = _run(fmt)
    for a, b, what in zip(ref[:4], got[:4], ("prompt", "decode", "verify", "decode-after-commit")):
        cos = float(torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0))
        assert cos > 0.90, (fmt, what, cos)
    # the first prefill reads its own rows exactly, as the reference does
    assert float((ref[0].float() - got[0].float()).abs().max()) < 0.06
    views = got[4]
    assert views["smqa.k.1"] == ((64, row_bytes(fmt, 256)), torch.uint8)
    assert views["smqa.kr.1"] == ((64, 1), torch.float16)
    assert "smqa.ks.1" not in views
    st = got[5]
    # the packed rows are really filled and the gauge is fitted
    assert int(st["smqa.k.1"][:12].sum()) > 0


def test_nemochonk_kv_settings_wiring(monkeypatch):
    """NEMOCHONK_SMQA_KV and NEMOCHONK_DSA_KV resolve through engine/settings.py in describe.py."""
    from engine.models.nemochonk import describe as D
    for var in ("TANDEM_ENGINE_NEMOCHONK_SMQA_KV", "QWEN38_NEMOCHONK_SMQA_KV",
                "TANDEM_ENGINE_NEMOCHONK_DSA_KV", "QWEN38_NEMOCHONK_DSA_KV"):
        monkeypatch.delenv(var, raising=False)
    assert D._smqa_kv_format() is None
    assert D._dsa_kv_format() is None
    monkeypatch.setenv("TANDEM_ENGINE_NEMOCHONK_SMQA_KV", "phase2")
    monkeypatch.setenv("TANDEM_ENGINE_NEMOCHONK_DSA_KV", "phase3")
    assert D._smqa_kv_format() == "phase2"
    assert D._dsa_kv_format() == "phase3"


def test_short_and_unfitted_gauge_stay_finite():
    """Single-token blocks stay neutral, short blocks shrink cleanly, and decoding an unfitted
    zero-gauge state falls back to unit scale without NaNs or zero-collapsed rows."""
    torch.manual_seed(13)
    d = 256
    c1 = PhaseCodec("phase2", d)
    k1 = torch.randn(1, d) * 3.0 + 2.0
    v1 = torch.randn(1, d) * 2.0 - 1.0
    c1.fit(k1, v1)
    assert torch.equal(c1.mu_k, torch.zeros(d))
    assert torch.equal(c1.w_k, torch.ones(d))
    assert torch.equal(c1.mu_v, torch.zeros(d))

    c8 = PhaseCodec("phase2", d)
    c8.fit(torch.randn(8, d) * 0.5 + 1.0, torch.randn(8, d) * 0.5)
    assert torch.isfinite(c8.w_k).all() and float(c8.w_k.min()) >= 0.25 and float(c8.w_k.max()) <= 4.0

    # Decode directly on an unfitted zero-gauge state (no prior chunk prefill)
    model = T._build_tiny_hybrid_model("cpu", smqa_kv="phase2", dsa_kv="phase3")
    rt = T.Runtime(model, device="cpu", max_len=32)
    st = rt.new_state(32)
    out = rt.decode(7, st)["logits"][0]
    assert torch.isfinite(out.float()).all()
    assert int(st["smqa.k.1"][0].abs().sum()) > 0


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA and Triton")
def test_cuda_encode_matches_pytorch_and_is_row_invariant(fmt):
    """Fused Triton row encode matches the PyTorch reference closely and produces bit-identical
    packed bytes and scales for row 0 across any batch size M."""
    from tools.k_phase_mqa import phase_encode_rows
    torch.manual_seed(19)
    dev = torch.device("cuda")
    d = 128 if fmt == "phase3" else 256
    codec = PhaseCodec(fmt, d, device=dev)
    k = torch.randn(128, d, device=dev) * 0.5 + 0.8
    v = torch.randn(128, d, device=dev) * 0.5 - 0.3
    codec.fit(k, v)
    x = torch.randn(32, d, device=dev, dtype=torch.bfloat16) * 0.5 + 0.8
    pk_ref, pr_ref = codec._quantize(((x.float() - codec.mu_k) * codec.w_k) @ codec.rh, check=True)
    pk_tr, pr_tr = phase_encode_rows(x, codec, which="k", check=True)
    assert pk_tr is not None
    # Reconstructed vectors match closely (rare boundary ties may pick an adjacent centroid)
    dk_ref = codec.decode_k(pk_ref, pr_ref, torch.float32)
    dk_tr = codec.decode_k(pk_tr, pr_tr, torch.float32)
    assert float((dk_ref - dk_tr).norm() / dk_ref.norm()) < 1e-3
    assert float((pr_ref.float() - pr_tr.float()).abs().max()) <= 1e-2
    # Strict row-invariance across batch sizes
    for m in (1, 2, 5, 17, 32):
        p_m, r_m = codec.encode_k(x[:m], check=False)
        assert torch.equal(p_m[0], pk_tr[0]), f"{fmt}: packed row 0 differs at M={m}"
        assert torch.equal(r_m[0], pr_tr[0]), f"{fmt}: rms row 0 differs at M={m}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA and Triton")
def test_cuda_phase_index_queries_and_dsa_rows_are_row_invariant():
    """Packed DSA indexer query transform and row selection are bit-identical for row 0 at any M."""
    import torch.nn.functional as F
    from tools.k_dsa import dsa_select_rows, quantize_fp8_ue8m0_rows
    from tools.k_phase_mqa import phase_index_queries
    torch.manual_seed(23)
    dev = torch.device("cuda")
    d, h, n, topk = 128, 4, 4096, 256
    keys = F.layer_norm(torch.randn(n, d, device=dev), (d,))
    codec = PhaseCodec("phase3", d, device=dev)
    codec.fit(keys[:2048])
    pk, pr = codec.encode_k(keys)
    q = torch.randn(16, h, d, device=dev) * 0.5
    q_u8, _ = quantize_fp8_ue8m0_rows(q.reshape(-1, d))
    q_u8 = q_u8.reshape(16, h, d)
    w_eff = torch.rand(16, h, device=dev) + 0.1

    qt1, b1 = phase_index_queries(q_u8[:1], codec)
    for m in (2, 5, 16):
        qtm, bm = phase_index_queries(q_u8[:m], codec)
        assert torch.equal(qtm[0], qt1[0]), f"phase_index_queries qt[0] differs at M={m}"
        assert torch.equal(bm[0], b1[0]), f"phase_index_queries bias[0] differs at M={m}"

    lt = n - 2
    ctl = torch.tensor([[lt + 2, lt]] * 16, device=dev, dtype=torch.int32)
    anc = torch.tensor([[lt, lt + 1]] * 16, device=dev, dtype=torch.int32)
    ref0 = dsa_select_rows(q_u8[:1], w_eff[:1], pk, pr, ctl[:1], anc[:1], topk, k_bucket=n, phase=(pk, pr, codec))[0]
    for m in (2, 5, 16):
        got = dsa_select_rows(q_u8[:m], w_eff[:m], pk, pr, ctl[:m], anc[:m], topk, k_bucket=n, phase=(pk, pr, codec))
        assert torch.equal(got[0], ref0), f"dsa_select_rows row 0 differs at M={m}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA and Triton")
def test_cuda_quant_fp8_rows_kernel_matches_reference():
    """Triton UE8M0 FP8 row quantizer matches the PyTorch reference bit-identically, including zeros."""
    from tools.k_dsa import quantize_fp8_ue8m0_rows, ue8m0_ceil_scale
    torch.manual_seed(29)
    dev = torch.device("cuda")
    x = torch.randn(37, 128, device=dev, dtype=torch.bfloat16) * 3.0
    x[0].zero_()
    x[1] = 1e-12
    q_tr, s_tr = quantize_fp8_ue8m0_rows(x)
    xf = x.float()
    s_ref = ue8m0_ceil_scale(xf.abs().amax(dim=-1))
    inv = torch.where(s_ref == 0.0, torch.zeros_like(s_ref), 1.0 / s_ref)
    q_ref = (xf * inv.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
    assert torch.equal(s_tr, s_ref)
    assert torch.equal(q_tr, q_ref)
    # Empty batch guard
    qe, se = quantize_fp8_ue8m0_rows(x[:0])
    assert qe.shape == (0, 128) and se.shape == (0,)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA and Triton")
def test_cuda_decode_tile_clamps_zero_weight_and_graphs_capture():
    """_decode_tile clamps zero weights (never NaN), and packed SMQA + DSA decode captures in a CUDA graph."""
    from tools.k_phase_mqa import phase_decode_rows
    dev = torch.device("cuda")
    codec = PhaseCodec("phase2", 256, device=dev)
    codec.mu_k = torch.zeros(256, device=dev)
    codec.w_k = torch.zeros(256, device=dev)
    pk = torch.zeros((4, codec.n_bytes), dtype=torch.uint8, device=dev)
    pr = torch.ones((4, 1), dtype=torch.float16, device=dev)
    out = phase_decode_rows(pk, pr, torch.arange(4, device=dev), 256, codec, which="k")
    assert out is not None and torch.isfinite(out.float()).all()

    # End-to-end CUDA decode + verify + CUDA graph replay on tiny hybrid model with phase2 + phase3
    model = T._build_tiny_hybrid_model("cuda", smqa_kv="phase2", dsa_kv="phase3")
    rt = T.Runtime(model, device="cuda", max_len=64)
    st = rt.new_state(64)
    rt.prompt(st, [3, 17, 5, 42, 11, 29, 8, 63, 2, 19, 71, 4], head="last")
    # Verify row-0 bit-exact match between decode and verify on identical states
    st2 = rt.new_state(64)
    st2.restore(st.clone())
    for (_, ts, _), (_, td, _) in zip(st.views(), st2.views()):
        td[: int(st.length)].copy_(ts[: int(st.length)])
    st2.length = st.length
    d_logits = rt.decode(10, st)["logits"][0].clone()
    v_logits = rt.verify([10, 20, 30, 40], [-1, 0, 1, 0], st2)["logits"][0].clone()
    assert torch.isfinite(d_logits.float()).all()
    assert torch.equal(d_logits, v_logits), "verify row 0 must match decode bit-identically with phase2+phase3"

    # Multi-lane verify_multi matches single-lane verify bit-identically
    st_a = rt.new_state(64)
    st_b = rt.new_state(64)
    rt.prompt(st_a, [3, 17, 5, 42, 11, 29, 8, 63, 2, 19, 71, 4], head="last")
    rt.prompt(st_b, [7, 9, 13, 21, 34, 55, 89, 12, 6, 44, 23, 1], head="last")
    lone_a = rt.verify([10, 20, 30], [-1, 0, 1], st_a)["logits"].clone()
    lone_b = rt.verify([15, 25, 35], [-1, 0, 1], st_b)["logits"].clone()
    joint_a, joint_b = rt.verify_multi([([10, 20, 30], [-1, 0, 1], st_a), ([15, 25, 35], [-1, 0, 1], st_b)])
    assert torch.equal(joint_a["logits"], lone_a)
    assert torch.equal(joint_b["logits"], lone_b)

    # CUDA graph capture and replay of packed decode and verify (zero host sync)
    from engine.methods.passes.graphs import GraphCache
    from engine.models.graph_set import GraphSet
    gc = GraphCache(GraphSet(), backend=rt.backend)
    st_g = rt.new_state(64)
    st_e = rt.new_state(64)
    rt.prompt(st_g, [3, 17, 5, 42, 11, 29, 8, 63, 2, 19, 71, 4], head="last")
    rt.prompt(st_e, [3, 17, 5, 42, 11, 29, 8, 63, 2, 19, 71, 4], head="last")
    for tok in (10, 22):
        g_d = rt.decode(tok, st_g, graphs=gc)["logits"][0].clone()
        st_g.length += 1
        e_d = rt.decode(tok, st_e)["logits"][0].clone()
        st_e.length += 1
        assert torch.equal(g_d, e_d), f"CUDA-graphed phase2+phase3 decode differs on tok {tok}"
    g_v = rt.verify([30, 40, 50], [-1, 0, 1], st_g, graphs=gc)["logits"].clone()
    e_v = rt.verify([30, 40, 50], [-1, 0, 1], st_e)["logits"].clone()
    assert torch.equal(g_v, e_v), "CUDA-graphed phase2+phase3 verify must match eager bit-identically"
    assert gc.captures >= 2



def test_pack_unpack_empty_rows():
    """pack6/unpack6/pack12/unpack12 handle 0-row tensors cleanly on CPU."""
    from tools.phase_kv import pack12, unpack12
    z6 = torch.empty((0, 64), dtype=torch.int64)
    p6 = pack6(z6)
    assert p6.shape == (0, 48) and unpack6(p6, 64).shape == (0, 64)
    z12 = torch.empty((0, 32), dtype=torch.int64)
    p12 = pack12(z12)
    assert p12.shape == (0, 48) and unpack12(p12, 32).shape == (0, 32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA and Triton")
def test_cuda_cold_warmups0_graph_capture_and_inplace_gauge_restore_and_strided_w():
    """Cold warmups=0 CUDA graph capture succeeds without H2D copies, in-place gauge restore
    between replayed graphs matches eager bit-identically, and non-contiguous w_eff works."""
    import torch.nn.functional as F
    from engine.methods.passes.graphs import GraphCache
    from engine.models.graph_set import GraphSet
    from tools.k_dsa import dsa_select_rows, quantize_fp8_ue8m0_rows

    # 1. Cold warmups=0 graph capture on a brand-new model (no prior eager calls!)
    model_cold = T._build_tiny_hybrid_model("cuda", smqa_kv="phase2", dsa_kv="phase3")
    rt_cold = T.Runtime(model_cold, device="cuda", max_len=64)
    gc_cold = GraphCache(GraphSet(), warmups=0, backend=rt_cold.backend)
    st_cold = rt_cold.new_state(64)
    out_cold = rt_cold.decode(7, st_cold, graphs=gc_cold)["logits"][0].clone()
    assert torch.isfinite(out_cold.float()).all()

    # 2. In-place state+gauge restore into a lane with an already-captured CUDA graph
    model = T._build_tiny_hybrid_model("cuda", smqa_kv="phase15", dsa_kv="phase3")
    rt = T.Runtime(model, device="cuda", max_len=64)
    gc = GraphCache(GraphSet(), backend=rt.backend)
    st_a, st_b = rt.new_state(64), rt.new_state(64)
    rt.prompt(st_a, [3, 17, 5, 42, 11, 29, 8, 63, 2, 19, 71, 4], head="last")
    rt.prompt(st_b, [7, 9, 13, 21, 34, 55, 89, 12, 6, 44, 23, 1], head="last")
    assert not torch.equal(st_a["smqa.gauge.1"], st_b["smqa.gauge.1"])
    _ = rt.decode(10, st_a, graphs=gc)
    caps_before = gc.captures
    st_a.restore(st_b.clone())
    for (_, ts, _), (_, td, _) in zip(st_b.views(), st_a.views()):
        td[: int(st_b.length)].copy_(ts[: int(st_b.length)])
    st_a.length = st_b.length
    got_g = rt.decode(10, st_a, graphs=gc)["logits"][0].clone()
    assert gc.captures == caps_before
    want_e = rt.decode(10, st_b)["logits"][0].clone()
    assert torch.equal(got_g, want_e), "replayed graph must use the in-place restored gauge"

    # 3. Non-contiguous w_eff in dsa_select_rows(..., phase=...)
    torch.manual_seed(31)
    dev = torch.device("cuda")
    d, h, n, topk = 128, 4, 2048, 128
    keys = F.layer_norm(torch.randn(n, d, device=dev), (d,))
    codec = PhaseCodec("phase3", d, device=dev)
    codec.fit(keys[:1024])
    pk, pr = codec.encode_k(keys)
    q = torch.randn(4, h, d, device=dev) * 0.5
    q_u8, _ = quantize_fp8_ue8m0_rows(q.reshape(-1, d))
    q_u8 = q_u8.reshape(4, h, d)
    w_pad = torch.rand(4, h * 2, device=dev) + 0.1
    w_strided = w_pad[:, :h]
    w_contig = w_strided.contiguous()
    lt = n - 2
    ctl = torch.tensor([[lt + 2, lt]] * 4, device=dev, dtype=torch.int32)
    anc = torch.tensor([[lt, lt + 1]] * 4, device=dev, dtype=torch.int32)
    r1 = dsa_select_rows(q_u8, w_contig, pk, pr, ctl, anc, topk, k_bucket=n, phase=(pk, pr, codec))
    r2 = dsa_select_rows(q_u8, w_strided, pk, pr, ctl, anc, topk, k_bucket=n, phase=(pk, pr, codec))
    assert torch.equal(r1, r2), "non-contiguous w_eff must not corrupt bias indexing"

def test_key_gain_undoes_the_codebook_shrinkage():
    """A format's key gain is 1 / (1 - NMSE) of its 4-D codebook: the factor by which the logits on
    packed keys come out too small (Monte Carlo on a unit Gaussian, a fresh sample)."""
    torch.manual_seed(1)
    for fmt in FORMATS:
        codec = PhaseCodec(fmt, 256)
        x = torch.randn(20000, codec.block_dim)
        xh = codec.cb[torch.cdist(x, codec.cb).argmin(1)]
        shrink = float((xh * x).sum(1).mean() / (x * x).sum(1).mean())
        assert abs(codec.key_gain * shrink - 1.0) < 0.01, fmt
        assert codec.key_gain > 1.0


def test_the_key_gain_knob_parses_and_refuses_garbage():
    codec = PhaseCodec("phase2", 256)
    off = AttnSparseMQA(layer=0, qkv=None, out=None, indexer=None, kv_format="phase2")
    assert off._key_gain(codec) == 1.0
    auto = AttnSparseMQA(layer=0, qkv=None, out=None, indexer=None, kv_format="phase2", kv_gain="auto")
    assert auto._key_gain(codec) == pytest.approx(1.1099, abs=1e-4)
    fixed = AttnSparseMQA(layer=0, qkv=None, out=None, indexer=None, kv_format="phase2", kv_gain="1.25")
    assert fixed._key_gain(codec) == 1.25
    for bad in ("fast", "nan", "inf", "-inf", "0", "-1", "1e300"):
        with pytest.raises(ValueError, match="NEMOCHONK_SMQA_KV_GAIN"):
            AttnSparseMQA(layer=0, qkv=None, out=None, indexer=None, kv_format="phase2", kv_gain=bad)
    plain = AttnSparseMQA(layer=0, qkv=None, out=None, indexer=None, kv_format="fp8", kv_gain="auto")
    assert plain.kv_gain is None                    # nothing to correct without a packed format


def test_nemochonk_kv_gain_settings_wiring(monkeypatch):
    """NEMOCHONK_SMQA_KV_GAIN resolves through engine/settings.py in describe.py; unset it follows
    the layer's own format (auto for 2 bits and 1.5 bits, off for the others)."""
    from engine.models.nemochonk import describe as D
    for var in ("TANDEM_ENGINE_NEMOCHONK_SMQA_KV_GAIN", "QWEN38_NEMOCHONK_SMQA_KV_GAIN",
                "TANDEM_ENGINE_NEMOCHONK_SMQA_KV", "QWEN38_NEMOCHONK_SMQA_KV"):
        monkeypatch.delenv(var, raising=False)
    assert D._smqa_kv_gain() is None and D._smqa_kv_gain(27) is None
    monkeypatch.setenv("TANDEM_ENGINE_NEMOCHONK_SMQA_KV", "phase2")
    assert D._smqa_kv_gain() == "auto" and D._smqa_kv_gain(27) == "auto"
    monkeypatch.setenv("TANDEM_ENGINE_NEMOCHONK_SMQA_KV", "phase15")
    assert D._smqa_kv_gain() == "auto" and D._smqa_kv_gain(27) == "auto"
    monkeypatch.setenv("TANDEM_ENGINE_NEMOCHONK_SMQA_KV", "phase3")
    assert D._smqa_kv_gain() is None
    monkeypatch.setenv("TANDEM_ENGINE_NEMOCHONK_SMQA_KV", "phase15,phase2@22,27,32")
    assert D._smqa_kv_gain() == "auto"                                   # the base
    assert D._smqa_kv_gain(3) == "auto" and D._smqa_kv_gain(22) == "auto"   # each layer's own format
    monkeypatch.setenv("TANDEM_ENGINE_NEMOCHONK_SMQA_KV", "phase15,phase3@22")
    assert D._smqa_kv_gain(3) == "auto" and D._smqa_kv_gain(22) is None
    monkeypatch.setenv("TANDEM_ENGINE_NEMOCHONK_SMQA_KV", "phase2")
    monkeypatch.setenv("TANDEM_ENGINE_NEMOCHONK_SMQA_KV_GAIN", " OFF ")
    assert D._smqa_kv_gain() == "off" and D._smqa_kv_gain(27) == "off"
    monkeypatch.setenv("TANDEM_ENGINE_NEMOCHONK_SMQA_KV_GAIN", "auto")
    assert D._smqa_kv_gain() == "auto" and D._smqa_kv_gain(27) == "auto"


def test_the_kv_format_can_name_layers(monkeypatch):
    """NEMOCHONK_SMQA_KV may name a format per sparse layer: `phase15@3,7` leaves the rest at fp8,
    `phase15,phase2@22,27,32` is a mix (1.5 bits everywhere, 2 bits on three layers). A value that
    is none of these shapes fails instead of quietly meaning something else."""
    from engine.models.nemochonk import describe as D
    sparse = (3, 7, 12, 17, 22, 27, 32, 36)
    for var in ("TANDEM_ENGINE_NEMOCHONK_SMQA_KV", "QWEN38_NEMOCHONK_SMQA_KV"):
        monkeypatch.delenv(var, raising=False)
    assert D._smqa_kv_format() is None and D._smqa_kv_format(3) is None
    monkeypatch.setenv("TANDEM_ENGINE_NEMOCHONK_SMQA_KV", "phase2")
    assert D._smqa_kv_format() == "phase2"
    assert [D._smqa_kv_format(layer) for layer in sparse] == ["phase2"] * 8
    monkeypatch.setenv("TANDEM_ENGINE_NEMOCHONK_SMQA_KV", " PHASE15 ")
    assert [D._smqa_kv_format(layer) for layer in sparse] == ["phase15"] * 8
    monkeypatch.setenv("TANDEM_ENGINE_NEMOCHONK_SMQA_KV", "phase15@3,7")
    assert D._smqa_kv_format(3) == "phase15" and D._smqa_kv_format(7) == "phase15"
    assert D._smqa_kv_format(22) is None and D._smqa_kv_format() is None
    monkeypatch.setenv("TANDEM_ENGINE_NEMOCHONK_SMQA_KV", "phase15,phase2@22,27,32")
    assert D._smqa_kv_format() == "phase15"
    assert [D._smqa_kv_format(layer) for layer in sparse] == \
        ["phase15", "phase15", "phase15", "phase15", "phase2", "phase2", "phase2", "phase15"]
    monkeypatch.setenv("TANDEM_ENGINE_NEMOCHONK_SMQA_KV", "phase15 @ 3, 7 ,3")
    assert D._smqa_kv_format(3) == "phase15" and D._smqa_kv_format(22) is None   # spaces fold, repeats merge
    monkeypatch.setenv("TANDEM_ENGINE_NEMOCHONK_SMQA_KV", "phase15,phase2@22")
    D._smqa_kv_check(sparse)                              # a layer the model has
    for bad in ("phase15,phase2", "phase15,", ",phase2", "@3", "phase15@", "phase15@x,,y", "phase15@²",
                "bogus", "phase15,bogus@22", "phase15@3 7"):
        monkeypatch.setenv("TANDEM_ENGINE_NEMOCHONK_SMQA_KV", bad)
        with pytest.raises(ValueError, match="NEMOCHONK_SMQA_KV"):
            D._smqa_kv_format(3)
    monkeypatch.setenv("TANDEM_ENGINE_NEMOCHONK_SMQA_KV", "phase15@4")
    with pytest.raises(ValueError, match="not a sparse MQA layer"):
        D._smqa_kv_check(sparse)


def test_the_model_gives_its_sparse_layers_their_own_format_and_gain(monkeypatch):
    """describe() wires the per-layer format and gain into every sparse MQA op (the tiny family has
    one such layer, block 2) and refuses a layer the model does not have."""
    from families.nemochonk import build

    def sparse_ops():
        drv = build()
        return [s.op for s in drv.rt.model.sites if isinstance(s.op, AttnSparseMQA)]

    monkeypatch.setenv("TANDEM_ENGINE_NEMOCHONK_SMQA_KV", "fp8")
    ops = sparse_ops()
    assert len(ops) == 1 and ops[0].layer == 2 and ops[0].kv_format == "fp8" and ops[0].kv_gain is None
    monkeypatch.setenv("TANDEM_ENGINE_NEMOCHONK_SMQA_KV", "phase15")
    ops = sparse_ops()
    assert ops[0].kv_format == "phase15" and ops[0].kv_gain == "auto"
    monkeypatch.setenv("TANDEM_ENGINE_NEMOCHONK_SMQA_KV", "phase2@2")
    ops = sparse_ops()
    assert ops[0].kv_format == "phase2" and ops[0].kv_gain == "auto"
    monkeypatch.setenv("TANDEM_ENGINE_NEMOCHONK_SMQA_KV", "phase15,phase3@2")
    ops = sparse_ops()
    assert ops[0].kv_format == "phase3" and ops[0].kv_gain is None
    monkeypatch.setenv("TANDEM_ENGINE_NEMOCHONK_SMQA_KV", "phase15@0")       # block 0 is a GDP layer
    with pytest.raises(ValueError, match="not a sparse MQA layer"):
        build()


def test_the_gain_scales_the_packed_deviation_and_not_the_chunks_own():
    """A prefill chunk reads earlier rows from the packed cache and its own rows exactly. The
    codebook shrinks the deviation from the gauge's mean and the decoder adds the mean back
    unscaled, so only the packed rows' deviation may be gained; scaling a whole packed row would
    lift it by (g - 1) q.mu over the chunk's own exact rows. A decode step reads packed rows only,
    where that offset is one constant per query."""
    torch.manual_seed(5)
    rows, d, h, m, topk = 64, 256, 16, 5, 8
    kc = torch.randn(rows, d)
    vc = torch.randn(rows, d)
    q = torch.randn(m, h, d)
    idx = torch.full((m, topk), -1, dtype=torch.int32)
    for i in range(m):
        idx[i, :6] = torch.randint(0, rows, (6,), dtype=torch.int32)
    op = AttnSparseMQA(layer=0, qkv=None, out=None, indexer=None, heads=h, head_dim=d,
                       kv_format="phase2", kv_gain="auto")
    g = 1.0 / KEY_SHRINKAGE["vq4d_256"]

    class Exact:
        key_gain = g
        mu_k = torch.randn(d) * 3.0

        def decode_rows(self, which, packed, rms, sel, out_dtype=torch.bfloat16, chunk=32768):
            return (kc if which == "k" else vc).index_select(0, sel).to(out_dtype)

    st = {op.k_name: kc, op.kr_name: None, op.v_name: vc, op.vr_name: None}
    from tools.k_sparse_mqa import sparse_mqa_reference
    want_rows = sparse_mqa_reference(q, (kc * g).to(torch.bfloat16), vc.to(torch.bfloat16), idx,
                                     scaling=op.scaling, fp8=False)
    got_rows = op._phase_attend_rows(Exact(), q, st, idx, op.scaling)
    assert torch.allclose(got_rows.float(), want_rows.float(), atol=2e-2, rtol=2e-2)
    mu = Exact.mu_k
    k_mixed = torch.cat([mu + (kc[:-m] - mu) * g, kc[-m:]]).to(torch.bfloat16)
    want_chunk = sparse_mqa_reference(q, k_mixed, vc.to(torch.bfloat16), idx, scaling=op.scaling, fp8=False)
    got_chunk = op._phase_attend_chunk(Exact(), q, st, idx, kc[-m:], vc[-m:], rows - m, op.scaling)
    assert torch.allclose(got_chunk.float(), want_chunk.float(), atol=2e-2, rtol=2e-2)
    whole = sparse_mqa_reference(q, torch.cat([kc[:-m] * g, kc[-m:]]).to(torch.bfloat16),
                                 vc.to(torch.bfloat16), idx, scaling=op.scaling, fp8=False)
    assert not torch.allclose(got_chunk.float(), whole.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA and Triton")
def test_the_fused_decode_path_agrees_with_the_fallback_under_the_gain(monkeypatch):
    """With a gain the split-row decode-inside-attention kernel and the decode-then-attend path
    answer the same."""
    import engine.methods.ops.attn_sparse_mqa as M
    torch.manual_seed(11)
    dev = torch.device("cuda")
    d, rows, h, topk = 256, 2000, 16, 64
    codec = PhaseCodec("phase2", d, device=dev)
    k = torch.randn(rows, d, device=dev) * 0.4 + 1.0
    v = torch.randn(rows, d, device=dev) * 0.4
    codec.fit(k, v)
    pk, pr = codec.encode_k(k)
    pv, vr = codec.encode_v(v)
    q = (torch.randn(8, h, d, device=dev) * 0.5).to(torch.bfloat16)
    idx = torch.randint(0, rows, (8, topk), device=dev, dtype=torch.int32)
    op = AttnSparseMQA(layer=0, qkv=None, out=None, indexer=None, heads=h, head_dim=d,
                       kv_format="phase2", kv_gain="auto")
    st = {op.k_name: pk, op.kr_name: pr, op.v_name: pv, op.vr_name: vr}
    fused = op._phase_attend_rows(codec, q, st, idx, op.scaling)
    monkeypatch.setattr(M, "phase_mqa_fwd", lambda *a, **k: None)
    fallback = op._phase_attend_rows(codec, q, st, idx, op.scaling)
    assert torch.allclose(fused.float(), fallback.float(), atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    from scriptmode import run_pytest
    run_pytest(__file__)
