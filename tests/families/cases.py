"""The suite's checks of one family (ENG-492, R77, R1), for its top-level test file (tests/test_family_<name>.py,
which the CPU suite runs in a process of its own):

    the script runs and holds its rows; two runs on fresh lanes give the same digests (what makes P1 on two
    trees a test); one ulp on one stored weight the row pass reads moves digests (P1 sees the smallest change)
"""

from __future__ import annotations

import unittest
from families import base, script


def have_triton() -> bool:
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


def check(name: str) -> str:
    mod = base.family(name)
    if mod.NEEDS == "triton" and not have_triton():
        raise unittest.SkipTest(f"{name} runs its Triton kernels in the interpreter, and Triton is not installed")
    d = mod.build()
    a = script.digests(d)
    b = script.digests(d)
    moved = sorted(k for k in a if a[k] != b.get(k))
    assert set(a) == set(b) and not moved, f"{name}: two runs differ in {moved[:8]}"
    c = script.digests(mod.build(perturb=True))
    moved = sorted(k for k in a if a[k] != c.get(k))
    assert moved, f"{name}: one ulp of {mod.PERTURB} moved no digest"
    return f"{len(a)} digests, two runs equal ({d.joint_kind} lanes); one ulp of {mod.PERTURB} moves {len(moved)}"
