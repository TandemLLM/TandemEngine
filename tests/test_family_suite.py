"""ENG-492 (R77, R1): the family suite's own rules (tests/families/), without running a model.

  1  P1's comparison is strict: equal records pass; a key on one side only fails, on either side; a digest
     that differs fails; a family on one side only, a family that did not run, another host each fail
  2  `one_ulp` moves exactly one element by exactly one unit in the last place (bf16, fp16, fp32)
  3  `layout` keeps sections whole and narrows each view to the length on its own axis
  4  the job's tree before is the revision's or the directory's files with this suite's files put in
  5  every registered family has its module, with what it needs on a CPU and a `build`; the per-family
     test files (tests/test_family_<name>.py) exist for each

Run: python tests/test_family_suite.py
"""

from __future__ import annotations

import copy
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from families import base, p1  # noqa: E402

REC = {"host": "aarch64-linux", "torch": "2.13.0", "families": {
    "a": {"joint": "joint", "digests": {"prefill": "11", "tree": "22"}},
    "b": {"joint": "lone", "digests": {"prefill": "33"}}}, "failed": {}}


def test_equal_records_pass():
    assert p1.compare(REC, copy.deepcopy(REC)) == []


def test_a_missing_key_fails_on_either_side():
    for side in ("before", "after"):
        other = copy.deepcopy(REC)
        del other["families"]["a"]["digests"]["tree"]
        bad = p1.compare(REC, other) if side == "after" else p1.compare(other, REC)
        assert bad == [f"a: key tree only on the tree {'before' if side == 'after' else 'after'}"], bad
    return "a key on one side only is a failure, never a skip"


def test_a_moved_digest_and_a_lane_mode_fail():
    other = copy.deepcopy(REC)
    other["families"]["b"]["digests"]["prefill"] = "34"
    other["families"]["a"]["joint"] = "lone"
    assert p1.compare(REC, other) == ["a: lanes ran joint before and lone after", "b: prefill moved"]


def test_a_family_on_one_side_a_failed_family_and_another_host_fail():
    other = copy.deepcopy(REC)
    del other["families"]["b"]
    other["failed"]["b"] = "exit 1: Traceback\nRuntimeError: no kernel"
    other["torch"] = "2.14.0"
    bad = p1.compare(REC, other)
    assert len(bad) == 3 and bad[0].startswith("recorded on other hosts"), bad
    assert bad[1] == "b: did not run on the tree after: RuntimeError: no kernel", bad
    assert bad[2] == "b: recorded only on the tree before", bad


def test_one_ulp_is_one_unit_in_the_last_place():
    import torch
    for dt, step in ((torch.bfloat16, 2 ** -7), (torch.float16, 2 ** -10), (torch.float32, 2 ** -23)):
        t = torch.tensor([1.5, -2.0, 3.0], dtype=dt)
        was = t.clone()
        base.one_ulp(t)
        assert torch.equal(t[1:], was[1:]), dt
        assert float(t[0]) - float(was[0]) == step, (dt, float(t[0]), float(was[0]))
    try:
        base.one_ulp(torch.zeros(4, 4).t())
    except ValueError:
        pass
    else:
        raise AssertionError("a transposed view was taken")


def test_layout_narrows_views_on_their_axis():
    import torch
    s = torch.zeros(2, 3)
    k = torch.arange(2 * 10 * 4).view(2, 10, 4)
    lat = torch.arange(10 * 3).view(10, 3)
    out = base.layout({"conv.0": s}, [("k.1", k, 1), ("lat.2", lat, 0)], 6)
    assert list(out) == ["s.conv.0", "v.k.1", "v.lat.2"]
    assert out["s.conv.0"] is s and out["v.k.1"].shape == (2, 6, 4) and out["v.lat.2"].shape == (6, 3)


def test_the_tree_before_carries_this_suite(tmp_path):
    src = tmp_path / "old"
    (src / "tests" / "families").mkdir(parents=True)
    (src / "tests" / "families" / "stale.py").write_text("OLD = 1\n")
    (src / "engine").mkdir()
    (src / "engine" / "x.py").write_text("X = 1\n")
    (src / ".git").mkdir()
    work = tempfile.mkdtemp(dir=str(tmp_path))
    tree = p1._tree_before(str(src), ROOT, work)
    assert open(os.path.join(tree, "engine", "x.py")).read() == "X = 1\n"
    assert not os.path.exists(os.path.join(tree, ".git"))
    assert not os.path.exists(os.path.join(tree, "tests", "families", "stale.py"))
    for f in ("p1.py", "script.py", "base.py", "cases.py"):
        with open(os.path.join(tree, "tests", "families", f)) as a, open(os.path.join(HERE, "families", f)) as b:
            assert a.read() == b.read(), f


def test_every_family_has_its_module_and_its_test_file():
    import importlib.util
    for name, needs in base.FAMILIES.items():
        path = os.path.join(HERE, "families", f"{name}.py")
        spec = importlib.util.spec_from_file_location(f"_family_{name}", path)
        src = open(path).read()
        assert f'NEEDS = "{needs}"' in src and "\ndef build(perturb: bool = False)" in src, name
        assert "PERTURB = " in src, name
        assert spec is not None
        assert os.path.isfile(os.path.join(HERE, f"test_family_{name}.py")), name
        assert needs in ("torch", "triton", "host"), (name, needs)
    assert base.cpu_env("triton") == {"TRITON_INTERPRET": "1"} and base.cpu_env("torch") == {}
    return f"{len(base.FAMILIES)} families: {sorted(base.FAMILIES)}"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
