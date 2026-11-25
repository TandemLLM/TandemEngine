"""ENG-607 round 4 D4b: LingSante's joint pass on the generic object (engine/methods/serving/serving.py `JointServing`
over `Runtime.verify_multi`), on the tiny model (tests/families/lingsante.py) and its host kernel group, whatever the
knob (describe.py JOINT; window E's device proof moves it, ling3-serve/round4/D4b/device-todo.txt).

  1  the knob: the record's joint_verify and joint_plain are JOINT and the record builds what the knob says
     (`JointServing` or `Serving`); the joint arm named (both on): the build takes it, `JointServing` with the joint
     verbs, its side slots too, the self-check passes, its row cap the widest block; the off arm named (both off):
     `Serving`, lanes take turns, no joint verb                           test_the_knob
  2  joint equals lone, today's description (MLA "rows", SHARED "dense", STORED "gemv") and window C's flip (MLA
     "split", SHARED "bank", STORED "tile"; on a host STORED changes no kernel and D2's table is the device's): at 2,
     4 and 8 lanes, tests/test_serving_generic.py's `joint_rounds` (plain steps as one-row blocks, chains with a prefix
     kept, trees with a moved path, rounds with every lane plain, rounds of two groups whose commits wait for the
     second pass), half the lanes after an image (`pos_delta` 3): every logit, pick, final row and the state (parked
     rows walked in on both sides) equal each lane's lone run to the bit
                                                                          test_joint_equals_lone_before_and_after_the_flip
  3  the two flips apart (MLA "split" with SHARED "dense", MLA "rows" with SHARED "bank") at 4 lanes
                                                                          test_joint_equals_lone_one_flip_at_a_time

CPU, no Triton. Run: python tests/test_lingsante_joint.py
"""

from __future__ import annotations

import dataclasses
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from engine.methods.passes.runtime import Runtime  # noqa: E402
from engine.methods.serving import build as B  # noqa: E402
from engine.methods.serving import protocol  # noqa: E402
from engine.methods.serving.serving import JointServing, Serving, serving_class  # noqa: E402
from engine.models.lingsante import describe as D  # noqa: E402
from families import lingsante as FL  # noqa: E402
import test_serving_generic as G  # noqa: E402

ML = 256
#: today's description and window C's flip (design B1: D3 MLA, D6 SHARED, P2 STORED)
BEFORE = {"mla": "rows", "shared": "dense", "stored": "gemv"}
AFTER = {"mla": "split", "shared": "bank", "stored": "tile"}
PROMPTS = [G.PROMPT, G.PROMPT2, G.PROMPT[:9], G.PROMPT2[3:], G.PROMPT[4:17], G.PROMPT2[:6], G.PROMPT[1:],
           G.PROMPT2[2:12]]
_RT: dict = {}


def joint_caps():
    return dataclasses.replace(D.CAPS, joint_verify=True, joint_plain=True)


def _rt(form: dict) -> Runtime:
    key = tuple(sorted(form.items()))
    if key not in _RT:
        _RT[key] = Runtime(D.describe(FL.config(), FL.loaded(), "cpu", ML, **form), "cpu", ML)
    return _RT[key]


def _run(form: dict, n: int) -> dict:
    rt = _rt(form)
    fam = FL.family(caps=joint_caps())
    s0 = serving_class(fam)(rt, ML, fam, FL.config())
    lanes = [s0] + [s0.side_slot(ML)[0] for _ in range(n - 1)]
    assert all(type(s) is JointServing for s in lanes)
    lone = FL.family(caps=dataclasses.replace(D.CAPS, joint_verify=False, joint_plain=False))  # off, named
    return G.joint_rounds(lanes, lambda: Serving(rt, ML, lone, FL.config()), PROMPTS[:n], rounds=6,
                          deltas=[0, 3] * (n // 2))


# ------------------------------------------------------------------ 1
def test_the_knob():
    assert D.JOINT is False                     # the one line the flip commit moves
    assert D.CAPS.joint_verify is D.JOINT and D.CAPS.joint_plain is D.JOINT and D.FAMILY.caps is D.CAPS
    want = JointServing if D.JOINT else Serving             # the record builds what the knob says
    assert serving_class(D.FAMILY) is want
    rec, _ = B.build(FL.family(), "/nonexistent", ML, check=False, log=None)
    assert type(rec) is want and not protocol.check(rec)
    off = FL.family(caps=dataclasses.replace(D.CAPS, joint_verify=False, joint_plain=False))
    assert serving_class(off) is Serving                    # off, named: lanes take turns
    srv, _ = B.build(off, "/nonexistent", ML, check=False, log=None)
    assert type(srv) is Serving and not protocol.check(srv)
    assert not any(hasattr(srv, v) for v in protocol.JOINT), "lanes take turns: no joint verb"
    flip = FL.family(caps=joint_caps())
    js, info = B.build(flip, "/nonexistent", ML, log=None)
    assert type(js) is JointServing and not protocol.check(js) and info["self_check"]["ok"], info["self_check"]
    assert type(js.side_slot(64)[0]) is JointServing
    assert js.joint_policy() == {"max_rows": D.BLOCK_ROWS}
    return f"JOINT {D.JOINT}; flipped: JointServing, self-check {len(info['self_check']['cases'])} cases ok, " \
           f"row cap {D.BLOCK_ROWS}"


# ------------------------------------------------------------------ 2, 3
def test_joint_equals_lone_before_and_after_the_flip():
    out = []
    for name, form in (("before", BEFORE), ("after", AFTER)):
        got = [_run(form, n) for n in (2, 4, 8)]
        assert [g["all_plain_rounds"] for g in got] == [2, 2, 2], got
        out.append(f"{name}: " + ", ".join(f"{g['lanes']} lanes {g['rows']} rows" for g in got))
    return "; ".join(out)


def test_joint_equals_lone_one_flip_at_a_time():
    out = []
    for form in ({"mla": "split", "shared": "dense"}, {"mla": "rows", "shared": "bank"}):
        g = _run(form, 4)
        out.append(f"{form['mla']}/{form['shared']}: {g['rows']} rows")
    return "; ".join(out)


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
