"""ENG-605 round 4 (ruling R4-Cpp-2): LingSante's `serve` refuses a description whose KDA block records are bound by
reference (`commit_graph` off) when a row-buffer key can hold more than one verify pass: with a context class (MLA
"split") or with the joint pass. The check runs at load, on the built description (describe.py `served`,
`check_served`), before the runtime; `describe` and `Parts` keep taking every form (the device tests need them).

  1  the record's own form (its MLA, COMMIT_GRAPH and JOINT, whatever the defaults are: today "rows", off, off) builds
     through `served`, and so does each form with the commit's fixed records
                                                                          test_served_forms_build
  2  MLA "split" with the commit off is refused; the joint pass with the commit off is refused; both, refused
                                                                          test_by_reference_refused
  3  `serve` builds from `served()`: with the record's description in the refused form, `serve` raises before the
     runtime                                                              test_serve_takes_the_guard
  4  `describe` takes the refused pair (the description alone is not served)
                                                                          test_describe_takes_every_form

CPU, no Triton. Run: python tests/test_lingsante_serve_guard.py
"""

from __future__ import annotations

import dataclasses
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from engine.methods.passes.runtime import Runtime  # noqa: E402
from engine.methods.serving import build as B  # noqa: E402
from engine.models.lingsante import describe as D  # noqa: E402
from families import lingsante as FL  # noqa: E402

ML = 256


def _family(mla: str, cg: bool, joint: bool):
    def desc(L, max_len):
        return D.describe(FL.config(), L, "cpu", max_len, mla=mla, commit_graph=cg)
    caps = dataclasses.replace(D.CAPS, joint_verify=joint, joint_plain=joint)
    return FL.family(describe=desc, caps=caps)


def _build(fam):
    return B.build(D.served(fam), "/nonexistent", ML, check=False, log=None)


def _refused(fam) -> str:
    try:
        _build(fam)
    except ValueError as e:
        assert "bound by reference" in str(e), e
        return str(e)
    raise AssertionError("served: not refused")


def test_served_forms_build():
    def own(L, max_len):                    # the record's form: describe's defaults, as FAMILY.describe builds it
        return D.describe(FL.config(), L, "cpu", max_len)
    srv, _ = B.build(D.served(FL.family(describe=own)), "/nonexistent", ML, check=False, log=None)
    assert bool(srv.fn.classed) == (D.MLA == "split") and srv.fn.commit_graph == D.COMMIT_GRAPH
    out = [f"the record's form (MLA {D.MLA}, COMMIT_GRAPH {D.COMMIT_GRAPH}, JOINT {D.JOINT})"]
    for mla, joint in (("rows", False), ("split", False), ("rows", True), ("split", True)):
        srv, _ = _build(_family(mla, True, joint))
        assert srv.fn.commit_graph and bool(srv.fn.classed) == (mla == "split")
        out.append(f"{mla}{' + joint' if joint else ''} with fixed records")
    return "built: " + "; ".join(out)


def test_by_reference_refused():
    got = {}
    for mla, joint in (("split", False), ("rows", True), ("split", True)):
        msg = _refused(_family(mla, False, joint))
        assert ("context class" in msg) == (mla == "split") and ("joint pass" in msg) == joint, msg
        got[f"{mla}{' + joint' if joint else ''}"] = "refused"
    return f"commit_graph off: {got}"


def test_serve_takes_the_guard():
    real_family, real_serve = D.FAMILY, B.serve
    seen = {}

    def fake_serve(a, ctx, family):
        seen["family"] = family
        return B.build(family, "/nonexistent", ML, check=False, log=None)
    try:
        D.FAMILY = _family("split", False, False)
        B.serve = fake_serve
        try:
            D.serve(None, None)
        except ValueError as e:
            assert "bound by reference" in str(e), e
        else:
            raise AssertionError("serve built a split description with records by reference")
        D.FAMILY = _family("split", True, False)
        srv, _ = D.serve(None, None)
        assert srv.fn.commit_graph and srv.fn.classed
    finally:
        D.FAMILY, B.serve = real_family, real_serve
    assert seen["family"].describe is not D.FAMILY.describe
    return "serve: the refused form raises at load; split with fixed records builds"


def test_describe_takes_every_form():
    for mla, cg in (("split", False), ("split", True), ("rows", False)):
        rt = Runtime(D.describe(FL.config(), FL.loaded(), "cpu", ML, mla=mla, commit_graph=cg), "cpu", ML)
        assert rt.commit_graph == cg
    return "describe: split and rows, commit_graph off and on"


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
