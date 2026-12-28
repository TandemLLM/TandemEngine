"""Host-side FITQ 2.0 manifest/codec tests against Morrowmake's official conformance vectors."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from engine.models.qwen4_moe import fitq_loader as F

_FIX = Path(__file__).parent / "fixtures" / "fitq2_vectors"
_EXPECTED = json.loads((_FIX / "EXPECTED.json").read_text(encoding="utf-8"))


def _f32(vals):
    return np.asarray(vals, dtype=np.float32)


def _same_bits(a, b) -> bool:
    a, b = _f32(a), _f32(b)
    return a.shape == b.shape and bool(np.all((a.view("<u4") == b.view("<u4")) | (np.isnan(a) & np.isnan(b))))


def _rowwise_ok(a, ref) -> bool:
    a = np.asarray(a, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    if a.shape != r.shape or a.ndim == 0:
        return False
    a, r = a.reshape(-1, a.shape[-1]), r.reshape(-1, r.shape[-1])
    if not (np.isfinite(a).all() and np.isfinite(r).all()):
        return False
    d = np.abs(a - r).max(axis=1, initial=0.0)
    m = np.abs(r).max(axis=1, initial=0.0)
    if m.size and (d[m == 0] > 0).any():
        return False
    nz = m > 0
    return bool(not nz.any() or (d[nz] / (2.0 ** -22 * m[nz])).max() <= 1.0)


def test_fitq2_codec_matches_official_single_vectors():
    base = str(_FIX / "single")
    pack = F.Fitq2Pack(base)
    try:
        assert pack.version == 2
        want = _EXPECTED["files"]["single"]["tensors"]
        assert set(want) == set(pack.records)
        checked = 0
        for name in sorted(want):
            e = want[name]
            rec = pack.records[name]
            kind = rec["kind"]
            if kind == "signs":
                bits = pack.sign_bits(name)
                assert bits[:16].tolist() == e["first16_neg"], name
                sv = pack.sign_vector(name, int(e["n"]), "cpu")
                assert sv is not None and sv.shape == (int(e["n"]),), name
                checked += 1
            elif kind == "exact":
                t = F.decode_exact(pack, name, "cpu")
                assert list(t.shape) == e["shape"], name
                raw = t.cpu().contiguous().view(torch.uint8).numpy().tobytes()
                assert hashlib.sha256(raw).hexdigest() == e["raw_sha256"], name
                checked += 1
            elif kind in ("packed", "plain8"):
                got = F.decode_matrix_group(pack, [(name, rec)], "cpu", torch.float32)[0].numpy()
                shape = tuple(int(x) for x in rec["shape"])
                assert got.shape == shape, name
                assert _rowwise_ok(got, np.frombuffer(base64.b64decode(e["orig_f32_b64"]), dtype="<f4").reshape(shape)), name
                checked += 1
            elif kind == "int8row":
                rows, d = [int(x) for x in rec["shape"]]
                u8 = torch.from_numpy(pack.part_numpy(name, "u8", "u1", count=rows * d).reshape(rows, d).copy())
                sc = torch.from_numpy(pack.part_numpy(name, "scale", "<f2", count=rows).copy())
                table = F.FitqInt8RowTable(u8, sc)
                got = table.fetch_device(torch.arange(rows), torch.float32).reshape(rows, d).numpy()
                assert _same_bits(got.reshape(-1)[:16], e["first16"]), name
                checked += 1
            # packedrow table fixtures are decoded by the converter on the serving host;
            # Tandem's FITQ2 path is validated on packed/plain8/exact/int8row.
        assert checked >= 20
    finally:
        pack.close()


def test_fitq2_sharded_vectors_match_single_layout():
    single = F.Fitq2Pack(str(_FIX / "single"))
    sharded = F.Fitq2Pack(str(_FIX / "sharded"))
    try:
        for name, rec in single.records.items():
            if rec["kind"] not in ("packed", "plain8"):
                continue
            a = F.decode_matrix_group(single, [(name, rec)], "cpu", torch.float32)[0]
            b = F.decode_matrix_group(sharded, [(name, sharded.records[name])], "cpu", torch.float32)[0]
            assert torch.equal(a, b), name
    finally:
        single.close()
        sharded.close()


def test_fitq2_exact_bf16_ple_table_and_mtp_expert_parsing(tmp_path):
    from safetensors.torch import save_file
    from engine.models.qwen4_moe.ple import ShardedSafetensorsNGramTable

    s0 = torch.randn(4, 8, dtype=torch.bfloat16)
    s1 = torch.randn(4, 8, dtype=torch.bfloat16)
    shard_name = "model-00001-of-00001.safetensors"
    k0 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    k1 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight"
    save_file({k0: s0, k1: s1}, str(tmp_path / shard_name))
    manifest = {
        "format": "FITQ",
        "version": 2,
        "tile_order": "input_major",
        "meta": {"shards": [{"file": shard_name}]},
        "tensors": {
            k0: {"kind": "exact", "dtype": "BF16", "shape": [4, 8], "shard": 0, "parts": {"data": k0}},
            k1: {"kind": "exact", "dtype": "BF16", "shape": [4, 8], "shard": 0, "parts": {"data": k1}},
        },
    }
    (tmp_path / "fitq_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    pack = F.Fitq2Pack(str(tmp_path))
    try:
        tbl = F._load_ple_table(pack, 1, "cpu")
        try:
            assert isinstance(tbl, ShardedSafetensorsNGramTable)
            got = tbl.fetch(torch.tensor([[0, 5], [3, 7]], dtype=torch.long), "cpu", torch.bfloat16)
            expected = torch.cat([s0, s1], dim=0)[torch.tensor([[0, 5], [3, 7]])].flatten(-2)
            assert torch.equal(got, expected)
        finally:
            tbl.close()
    finally:
        pack.close()

    assert F._expert_part_for_prefix("mtp.layers.0.mlp.experts.17.gate_up", "mtp.layers.0.mlp.experts.") == (17, "gate_up")
    assert F._expert_part_for_prefix("mtp.layers.0.mlp.experts.3.down.weight", "mtp.layers.0.mlp.experts.") == (3, "down")
    assert F._expert_part_for_prefix("mtp.fc_hidden.weight", "mtp.layers.0.mlp.experts.") is None


def test_pr195_review_guards():
    import tempfile
    from safetensors.torch import save_file
    from engine.models.qwen4_moe import describe as D
    from engine.models.qwen4_moe import mtp_head as M
    import inspect

    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        # 1. Shard path traversal / absolute path / escaping symlink must be refused.
        outside = tmp_path.parent / f"{tmp_path.name}_escape.safetensors"
        save_file({"x": torch.zeros(2, dtype=torch.bfloat16)}, str(outside))
        try:
            for bad in ("../" + outside.name, str(outside)):
                man = {
                    "format": "FITQ",
                    "version": 2,
                    "tile_order": "input_major",
                    "meta": {"shards": [{"file": bad}]},
                    "tensors": {"x": {"kind": "exact", "dtype": "BF16", "shape": [2], "shard": 0, "parts": {"data": "x"}}},
                }
                (tmp_path / "fitq_manifest.json").write_text(json.dumps(man), encoding="utf-8")
                try:
                    F.Fitq2Pack(str(tmp_path))
                except F.FitqFormatError as e:
                    assert "escapes model folder" in str(e), str(e)
                else:
                    raise AssertionError(f"expected refusal for {bad!r}")

            # 2. _vision_hook returns no-ops on FITQ folders without touching vision_config.
            man = {
                "format": "FITQ",
                "version": 2,
                "tile_order": "input_major",
                "meta": {"shards": [{"file": "model.safetensors"}]},
                "tensors": {
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": {
                        "kind": "exact", "dtype": "BF16", "shape": [2, 4], "shard": 0, "parts": {"data": "p"},
                    },
                },
            }
            (tmp_path / "fitq_manifest.json").write_text(json.dumps(man), encoding="utf-8")
            tower_of, config_of = D._vision_hook(str(tmp_path), None, "cpu")
            assert tower_of(object()) is None and config_of(str(tmp_path)) is None

            # 3. Host-mapped exact PLE manifest disables CUDA graphs before self_check.
            assert D._fitq_has_host_ple(str(tmp_path)) is True
            man["tensors"]["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"]["kind"] = "int8row"
            (tmp_path / "fitq_manifest.json").write_text(json.dumps(man), encoding="utf-8")
            assert D._fitq_has_host_ple(str(tmp_path)) is False
        finally:
            if outside.exists():
                outside.unlink()

    # 4. MTP MXFP8 branch uses tools.k_sm121_mma.mxfp8_moe_sm121_decode (never nonexistent tools.k_mxfp8_moe).
    src = inspect.getsource(M.Qwen4MTPHead._moe_step)
    assert "k_mxfp8_moe" not in src
    assert "tools.k_sm121_mma" in src and "mxfp8_moe_sm121_decode" in src
    # 5. FITQ 1.0 exact PLE table honors target device instead of hard-coding "cpu".
    ple_src = inspect.getsource(F._load_ple_table)
    assert 'decode_exact(pack, n, "cpu")' not in ple_src
    assert "decode_exact(pack, n, device)" in ple_src


if __name__ == "__main__":
    import scriptmode
    scriptmode.run(globals())
