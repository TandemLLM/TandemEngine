"""Drivers for the suite's script over the generic runtime (ENG-504): a family's description run by
engine/methods/passes/runtime.py, held to its engine by P1.

    RuntimeDriver(family, rt, cap, feed=None)   the script's verbs on the runtime: a lane is a generic state; the
                                                prompt through the runtime's prompt pass (R30), or `feed(rt, tokens,
                                                state)`
    RowsPrompt(driver)                          any driver with its prompt fed as decode steps: the row pass alone,
                                                for comparing two row passes before the prompt pass exists
"""

from __future__ import annotations

from families.base import Driver, layout


class RuntimeDriver(Driver):
    joint_kind = "joint"

    def __init__(self, family: str, rt, cap: int, feed=None):
        self.family, self.rt, self.cap, self.feed = family, rt, cap, feed

    def lane(self):
        return self.rt.new_state(self.cap)

    def prefill(self, st, tokens):
        lg = self.rt.prompt(st, list(tokens)) if self.feed is None else self.feed(self.rt, list(tokens), st)
        return lg.reshape(-1).float().clone()

    def decode(self, st, token):
        lg = self.rt.decode(int(token), st)["logits"][0].clone()
        st.length += 1
        return lg

    def verify(self, st, tokens, parents):
        M = len(tokens)
        return self.rt.verify(list(tokens), list(parents), st)["logits"][:M].clone()

    def commit(self, st, path):
        self.rt.commit(st, list(path))

    def joint(self, items):
        rbs = self.rt.verify_multi([(list(t), list(p), st) for st, t, p in items])
        return [rb["logits"][:len(t)].clone() for rb, (_, t, _) in zip(rbs, items)]

    def state(self, st):
        return layout(st.sections(), st.views(), st.length)

    def length(self, st):
        return st.length


class RowsPrompt(Driver):
    """`d` with its prompt fed one decode step a token (the last step's logits are the prompt's)."""

    def __init__(self, d):
        self.d = d
        self.family, self.joint_kind = d.family, d.joint_kind

    def prefill(self, lane, tokens):
        lg = None
        for t in tokens:
            lg = self.d.decode(lane, t)
        return lg

    def __getattr__(self, name):
        return getattr(self.d, name)

    def lane(self):
        return self.d.lane()

    def decode(self, lane, token):
        return self.d.decode(lane, token)

    def verify(self, lane, tokens, parents):
        return self.d.verify(lane, tokens, parents)

    def commit(self, lane, path):
        return self.d.commit(lane, path)

    def block(self, lane, tokens):
        return self.d.block(lane, tokens)

    def rollback(self, lane, keep):
        return self.d.rollback(lane, keep)

    def joint(self, items):
        return self.d.joint(items)

    def state(self, lane):
        return self.d.state(lane)

    def length(self, lane):
        return self.d.length(lane)
