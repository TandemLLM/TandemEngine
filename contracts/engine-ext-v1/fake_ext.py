"""The smallest engine-ext-v1 extension (ENG-429, QA ENG-430): every hook, no behaviour of its own.

Written against 3.4 (first 1.0); its prompt takes `info` (a default) and its supervisor has
`check_answer`, so it fits the interface's signatures; since 3.2 it may answer SET_CONSTRAINT at
SP4 and hears what became of it (`constraint_outcomes`); since 3.3 its supervisor names the counts
`host.args` `close_counts` gives (`close_counts`, empty without); since 3.4 its supervisor answers
`sp1_needed` (`host.args` `sp1_needed`, true by default).

A host's tests load it (QSE_EXT=fake_ext with this folder on the path, or the module object) and
drive requests through it. `host.args` steers it, so one module covers the failure cases:

    fail: a hook or supervisor method name that raises (open per request; `start` is closed)
    bad:  a hook that returns a value of the wrong shape
    act:  {method: kind}: the supervisor acts once at that method (CONTINUE_HIDDEN at at_finish, ...)
    constraint: since 3.2, a list of SET_CONSTRAINT constraints ({kind, value, scope, strict}) the
          supervisor answers at at_request (after the `act` of at_request, if any)
    constraint_field: since 3.2, the request body's field that holds those constraints for one
          request (in place of `constraint`; tools/set_constraint_check.py sends them so)
    close_counts: since 3.3, the reasoning counts its supervisor names in `close_counts`
    sp1_needed: since 3.4, the bool its supervisor's `sp1_needed` answers (true by default)
    route: a prefix it claims (an engine path is refused at start)
    raw:  plan returns None (the request is served as a headless engine would)
    refuse: plan raises the host's Refusal

Standard library only; imports neither tree.
"""

from __future__ import annotations

EXT_API = "3.4"
NAME = "fake-ext"
VERSION = "0"


class _Supervisor:
    def __init__(self, ext, constraints=None):
        self.ext = ext
        self.acted: set = set()
        self.constraints = constraints if constraints is not None else ext.args.get("constraint")
        # since 3.3: the counts at which at_block may close for the count alone
        self.close_counts = tuple(ext.args.get("close_counts") or ())

    def _step(self, name: str):
        self.ext.calls.append(f"supervisor.{name}")
        if self.ext.args.get("fail") == name:
            raise RuntimeError(f"{name} failed on purpose")
        kind = (self.ext.args.get("act") or {}).get(name)
        if kind and name not in self.acted:
            self.acted.add(name)
            return {"kind": kind, "task": "T0", "text": None, "ids": [7], "visible": [],
                    "budget": None, "detail": {}}
        return None

    def at_request(self, event):
        act = self._step("at_request")
        sets = [{"kind": "SET_CONSTRAINT", "task": "T0", "text": None, "ids": [], "visible": [],
                 "budget": None, "detail": {}, "constraint": c}
                for c in (self.constraints or [])]
        return ([act] if act else []) + sets

    def constraint_outcomes(self, outcomes):
        """Since 3.2 (optional): what became of the SET_CONSTRAINT acts."""
        self.ext.calls.append("supervisor.constraint_outcomes")
        self.ext.outcomes.append(list(outcomes))

    def sp1_needed(self, reasoning_tokens, stall, share) -> bool:
        """Since 3.4 (optional): whether SP1 needs at_block after this reasoning block."""
        if self.ext.args.get("fail") == "sp1_needed":
            raise RuntimeError("sp1_needed failed on purpose")
        val = self.ext.args.get("sp1_needed")
        return True if val is None else bool(val)

    def at_block(self, event, room):
        return self._step("at_block")

    def at_tool_call(self, event):
        return self._step("at_tool_call")

    def check_answer(self, items, final):
        return self._step("check_answer")

    def at_finish(self, event, room):
        return self._step("at_finish")

    def done(self, outcome, detail):
        self._step("done")


class FakeExt:
    def __init__(self, host):
        self.host = host
        self.args = dict(getattr(host, "args", {}) or {})
        self.calls: list[str] = []
        self.outcomes: list = []
        self.routes = [{"method": "GET", "prefix": self.args.get("route", "/v1/fake/"),
                        "handler": lambda request: (200, {}, b"{}")}]
        self.models = [{"id": "TandemLLM", "object": "model", "owned_by": NAME}]
        self.knobs = []

    def _hook(self, name: str, value):
        self.calls.append(name)
        if self.args.get("fail") == name:
            raise RuntimeError(f"{name} failed on purpose")
        if self.args.get("bad") == name:
            return object()
        return value

    def health(self):
        return self._hook("health", {"fake": True})

    def plan(self, request):
        if self.args.get("refuse"):
            from_host = getattr(self.host, "Refusal", None)
            if from_host is not None:
                raise from_host(400, "invalid_request_error", "refused on purpose")
        if self.args.get("raw"):
            return self._hook("plan", None)
        plan = {"active": True, "body": None}
        field = self.args.get("constraint_field")
        if field:
            plan["constraint"] = (request.get("body") or {}).get(field) or []
        return self._hook("plan", plan)

    def prompt(self, plan, ids, info=None):
        return self._hook("prompt", list(ids))

    def supervisor(self, plan, event):
        own = plan.get("constraint") if isinstance(plan, dict) else None
        return self._hook("supervisor", _Supervisor(self, own))

    def extras(self, plan, point, info):
        return self._hook("extras", [])

    def follow_ups(self, plan, outcome):
        return self._hook("follow_ups", [])

    def finish(self, plan, row):
        return self._hook("finish", None)

    def stop(self):
        self._hook("stop", None)


def start(host):
    if (getattr(host, "args", None) or {}).get("fail") == "start":
        raise RuntimeError("start failed on purpose")
    return FakeExt(host)
