"""P1, the fixed script every family runs (ENG-492, R1; design D46).

On one lane: a prompt, three decode steps, a chain block of five rows and a rollback to three of them,
a decode step, a tree of nine rows and the commit of a moved path, a decode step, the cache state. Then
a second lane with a shorter prompt, and a block on each lane in one pass and each lane's commit of a path
(where the family has no joint pass here, each lane verifies and commits in turn), a decode step on each,
both lanes' cache states. Every token is in [4, 60): the smallest tiny vocabulary is 64 and ids below 4 are special
in some families.

`run(driver)` returns name -> tensor; `digests(driver)` name -> sha256 of the bytes (tests/byte_pins.py
`digest`, shape included).
"""

from __future__ import annotations

PROMPT = [5, 9, 31, 17, 22, 13, 40, 41, 12, 7, 53, 24, 30, 48]
DECODE = (11, 50, 7)
BLOCK = [7, 11, 23, 5, 31]
KEEP = 3
TREE = ([41, 13, 52, 29, 55, 17, 48, 33, 21], [-1, 0, 1, 2, 1, 4, 0, 6, 6])
PATH = [0, 1, 4, 5]
LANE_PROMPT = PROMPT[:9]
LANES = (([19, 23, 44, 8], [-1, 0, 1, 1]), ([5, 6, 47], [-1, 0, 1]))
LANE_PATHS = ([0, 1, 3], [0, 1])


def run(d) -> dict:
    import torch
    out: dict = {}
    with torch.no_grad():
        a = d.lane()
        out["prefill"] = d.prefill(a, PROMPT)
        for i, t in enumerate(DECODE):
            out[f"decode.{i}"] = d.decode(a, t)
        out["block"] = d.block(a, BLOCK)
        d.rollback(a, KEEP)
        out["after_rollback"] = d.decode(a, 19)
        out["tree"] = d.verify(a, *TREE)
        d.commit(a, PATH)
        out["after_commit"] = d.decode(a, 23)
        out.update({f"state.a.{k}": v for k, v in d.state(a).items()})
        b = d.lane()
        out["lanes.prefill"] = d.prefill(b, LANE_PROMPT)
        items = [(a, *LANES[0]), (b, *LANES[1])]
        joint = d.joint(items)
        for j, (lane, toks, par) in enumerate(items):
            # a lone lane verifies and commits in turn: an engine may keep its last block on itself, not the lane
            out[f"lanes.{j}.block"] = joint[j] if joint is not None else d.verify(lane, toks, par)
            if joint is None:
                d.commit(lane, LANE_PATHS[j])
        if joint is not None:
            for j, (lane, _, _) in enumerate(items):
                d.commit(lane, LANE_PATHS[j])
        for j, lane in enumerate((a, b)):
            out[f"lanes.{j}.decode"] = d.decode(lane, 9)
            out.update({f"state.lane{j}.{k}": v for k, v in d.state(lane).items()})
        out["lengths"] = torch.tensor([d.length(a), d.length(b)])
        if joint is None and d.joint_kind == "joint":
            raise AssertionError(f"{d.family}: the driver says joint and gave no joint pass")
    want = len(PROMPT) + len(DECODE) + KEEP + 1 + len(PATH) + 1 + len(LANE_PATHS[0]) + 1
    got = int(out["lengths"][0])
    if got != want:
        raise AssertionError(f"{d.family}: lane a holds {got} rows after the script, the script keeps {want}")
    return out


def digests(d) -> dict:
    from byte_pins import digest
    return {k: digest(v) for k, v in run(d).items()}
