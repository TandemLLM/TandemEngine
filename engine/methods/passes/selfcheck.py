"""The load-time self-check, once for every description (ENG-504, R29d; design D41): a recorded plain decode replayed
as blocks, bit for bit. Any difference leaves speculation off.

    self_check(rt, prompt, steps=None, widths=None, feed=None, log=print, graphs=None) -> dict

The prompt is fed (`feed(rt, tokens, state) -> last logits`; by default the runtime's prompt pass, `"decode"`: one
decode step a token), then
`steps` greedy tokens decoded one at a time (by default the widest block the runtime admits, `block_rows`), each
row's logits kept. `widths`: the chains' widths, by default every width from 2 to the widest. From the state as the prompt left it (its
sections put back in place, its length moved back; the rows past the length are written again by every block):

    chains   the decoded tokens as one chain block of each width: row i is decode step i's row
    tree     a block in DFS pre-order with a side leaf before the chain's branch: the path's rows (each at a cache row
             one past its position) are the steps'
    lanes    two lanes' chains in one joint pass (a second state fed the same prompt): each lane's rows are the steps'
    image    a fresh state given the sequence's image (its sections, its views' rows below the length): its chain's
             rows are the steps'

`graphs` (a GraphCache): handed to every decode step and lone verify, so the check replays the graphs serving runs
(the joint pass takes none). Returns {"ok", "rows", "first_diff": None or (case, width, row), "cases"}.
"""

from __future__ import annotations

import torch


def _chain(n: int) -> list[int]:
    return list(range(-1, n - 1))


def _first_diff(got, want, rows) -> int | None:
    return next((i for i, r in enumerate(rows) if not torch.equal(got[r], want[i])), None)


@torch.no_grad()
def self_check(rt, prompt: list, steps: int | None = None, widths=None, feed=None, log=print, graphs=None) -> dict:
    B = rt.model.block_rows
    steps = B if steps is None else int(steps)
    widths = range(2, B + 1) if widths is None else widths
    cap = min(rt.max_len, len(prompt) + steps + 96)

    def fed():
        st = rt.new_state(cap)
        if feed is None:
            return st, rt.prompt(st, list(prompt))
        if feed != "decode":
            return st, feed(rt, list(prompt), st)
        lg = None
        for t in prompt:
            lg = rt.decode(int(t), st, graphs=graphs)["logits"][0].clone()
            st.length += 1
        return st, lg
    st, lg = fed()
    L, snap = st.length, st.clone()
    toks, rows = [int(lg.view(-1).argmax())], []
    for _ in range(min(steps, B)):
        out = rt.decode(toks[-1], st, graphs=graphs)["logits"][0].clone()
        st.length += 1
        rows.append(out)
        toks.append(int(out.argmax()))
    M = len(rows)

    def back(s=st):
        s.restore(snap)
        s.length = L
    cases, diff = [], None

    def note(case, w, d):
        nonlocal diff
        cases.append((case, w))
        if d is not None and diff is None:
            diff = (case, w, d)
    for w in (w for w in widths if w <= M):
        back()
        got = rt.verify(toks[:w], _chain(w), st, graphs=graphs)["logits"]
        note("chain", w, _first_diff(got, rows, range(w)))
    if M >= 4:
        back()
        side = (toks[1] + 1) % rt.model.vocab
        got = rt.verify([toks[0], side, toks[1], toks[2], toks[3]], [-1, 0, 0, 2, 3], st, graphs=graphs)["logits"]
        note("tree", 5, _first_diff(got, rows, [0, 2, 3, 4]))
    w1, w2 = min(M, B // 2), min(M, B - B // 2)
    if w1 and w2:
        back()
        other, _ = fed()
        rbs = rt.verify_multi([(toks[:w1], _chain(w1), st), (toks[:w2], _chain(w2), other)])
        note("lanes", w1, _first_diff(rbs[0]["logits"], rows, range(w1)))
        note("lanes", w2, _first_diff(rbs[1]["logits"], rows, range(w2)))
    back()
    img = rt.new_state(cap)
    for (name, t), (_, u) in zip(st.sections().items(), img.sections().items()):
        u.copy_(t)
    for (_, t, ax), (_, u, _) in zip(st.views(), img.views()):
        u.narrow(ax, 0, L).copy_(t.narrow(ax, 0, L))
    img.length = L
    w = min(M, max(widths))
    got = rt.verify(toks[:w], _chain(w), img, graphs=graphs)["logits"]
    note("image", w, _first_diff(got, rows, range(w)))
    back()
    res = {"ok": diff is None, "rows": M, "first_diff": diff, "cases": cases}
    if log:
        log(f"[selfcheck] {'PASS' if res['ok'] else 'FAIL: speculation stays off'}: rows {M}, "
            f"{len(cases)} cases, first difference {diff}")
    return res
