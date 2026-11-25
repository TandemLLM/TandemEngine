"""ENG-605 round 4 D2: LingSante's own splits of tools/fn_kernels.dense (ops/lingsante-dense-splits.json), family data
applied by its loader (engine/models/lingsante/names.py `apply_splits`, LFM2.5's function as Flint takes it).
tools/fn_kernels.py is not edited and its rule stays every other shape's split.

  1  the table: every entry a split the kernel takes ((K / 16) % (8 S) == 0, warps 4 or 8) for one of the model's
     projection shapes (tile_n = N padded to 128, K); in the fingerprint (describe.TABLES)
                                                                          test_the_table_is_the_familys
  2  no other family moves: a shape another family's table also names holds the same split in both
                                                                          test_no_other_familys_split_moves
  3  the loader applies it on a CUDA device only (the shared loader stood in), and says how many
                                                                          test_the_loader_applies_it_on_a_device

CPU, no Triton. Run: python tests/test_lingsante_splits.py
"""

from __future__ import annotations

import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from engine.models.lingsante import describe as D  # noqa: E402
from engine.models.lingsante import names as N  # noqa: E402
from engine.models.lingsante.config import config_from_dict  # noqa: E402

TABLE = os.path.join(ROOT, "ops", "lingsante-dense-splits.json")


def _entries(path):
    return {k: (int(v["S"]), int(v["warps"])) for k, v in json.load(open(path)).items() if not k.startswith("_")}


def _cfg():
    with open(os.path.join(ROOT, "tests", "data", "lingsante-3.1-air-vl.config.json")) as f:
        return config_from_dict(json.load(f))


# ------------------------------------------------------------------ 1
def test_the_table_is_the_familys():
    assert N.DENSE_SPLITS == TABLE and os.path.isfile(TABLE)
    assert "ops/lingsante-dense-splits.json" in D.TABLES and set(D.TABLES) <= set(D.manifest().data)
    shapes = {(-(-n // 128) * 128, k) for _, n, k in N.projections(_cfg(), experts=False)}
    got = _entries(TABLE)
    assert got, "an empty table"
    for key, (S, w) in got.items():
        n, k, kb = (int(x) for x in key.split("x"))
        assert (n, k) in shapes, f"{key}: not one of the model's projection shapes"
        assert 2 <= kb <= 8 and S in (1, 2, 4, 8) and w in (4, 8) and (k // 16) % (8 * S) == 0, (key, S, w)
    return f"{len(got)} entries, each a split the kernel takes for one of the model's shapes; in the fingerprint"


# ------------------------------------------------------------------ 2
def test_no_other_familys_split_moves():
    ours, shared = _entries(TABLE), []
    for path in sorted(glob.glob(os.path.join(ROOT, "ops", "*-dense-splits.json"))):
        if os.path.abspath(path) == TABLE:
            continue
        theirs = _entries(path)
        for key in set(ours) & set(theirs):
            assert ours[key] == theirs[key], f"{key}: {os.path.basename(path)} holds {theirs[key]}, ours {ours[key]}"
            shared.append(f"{key} ({os.path.basename(path)})")
    return f"shapes another table names, each the same split: {shared or 'none'}"


# ------------------------------------------------------------------ 3
def test_the_loader_applies_it_on_a_device(monkeypatch):
    from tools import fn_kernels as FK
    seen = []

    def fake(path, layout, device="cuda", log=print):
        seen.append(dict(FK.DENSE_SPLIT))
        return "cfg", "loaded", {"dense_splits": "kernel default"}
    monkeypatch.setattr(N.loader, "load", fake)
    held = dict(FK.DENSE_SPLIT)
    try:
        FK.DENSE_SPLIT.clear()
        _, _, timing = N.load("/nonexistent", device="cpu", log=None)
        assert FK.DENSE_SPLIT == {} and timing["dense_splits"] == "kernel default"
        _, _, timing = N.load("/nonexistent", device="cuda", log=None)
        want = {tuple(int(x) for x in k.split("x")): v for k, v in _entries(TABLE).items()}
        assert FK.DENSE_SPLIT == want and seen[-1] == want, "applied before the weights load"
        assert timing["dense_splits"] == len(want)
    finally:
        FK.DENSE_SPLIT.clear()
        FK.DENSE_SPLIT.update(held)
    return f"cpu: none; cuda: {len(want)} entries before the load"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
