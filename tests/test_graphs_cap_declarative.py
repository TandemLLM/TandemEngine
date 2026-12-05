"""The graphs' cap on a declarative family (engine/methods: `Serving` slots with no `idle_captures`) and the
runtime's joint graph cache as a graph holder (server/app.py `graphs_once`, `_graphs_cap_now`, `_par_end`,
`_graph_holders`, `_drop_slot_graphs`). CPU only: fake graphs and allocator pools, the real `GraphSet` and
`GraphCache`.

THE INCIDENT: a server whose slots never idled at once (a request always waiting or running) and whose family keeps
no idle captures grew its graphs' pools far past the 8 GiB cap: `graphs_once` returned before the cap ("off" for a
family without idle captures, "busy" while anything ran), so the cap never ran. The runtime's joint graph cache was
no holder at all: no cap or reclaim counted or dropped it, and a side slot's drop reset it with no GPU turn while the
round runner could be replaying it.

  * `graphs_once` enforces the cap first, with requests running and waiting and on a family without idle captures,
    down to its low water, the least recently used idle slot first, never a slot that served recently;
  * a request's end (`_par_end`) enforces it too;
  * the joint cache is a holder ("joint"): in /health's memory.graphs, dropped by the cap and the reclaim only while
    no round may replay it (no live round runner task, no slot in a phase) and under the GPU turn (taken, or held by
    the asking request's own thread, `_turn_mine`); its `on_drop` hooks run with the drop.

Run: python tests/test_graphs_cap_declarative.py
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import threading
import time
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from engine import capture_lock  # noqa: E402
from engine.methods.passes.graphs import GraphCache  # noqa: E402
from engine.models.graph_set import GraphSet  # noqa: E402
from server import app, slots as slots_mod  # noqa: E402

GiB = 1 << 30


def _host_streams(fn):
    """The test with capture_lock's streams made on the host (no CUDA); the free list and counts as they were
    after."""
    import functools

    @functools.wraps(fn)
    def run(*a, **kw):
        real, free, leases = capture_lock._new_stream, list(capture_lock._FREE), dict(capture_lock.LEASES)
        capture_lock._new_stream = lambda: types.SimpleNamespace()
        capture_lock._FREE.clear()
        try:
            return fn(*a, **kw)
        finally:
            capture_lock._new_stream = real
            capture_lock._FREE[:] = free
            capture_lock.LEASES.update(leases)
    return run


class _Alloc:
    """The allocator's private pools by id: a reset graph's pool goes back at the next `empty`."""

    def __init__(self, base: float = 0.0):
        self.pools = {("load", 0): int(base * GiB)} if base else {}
        self.freeable, self.freed = set(), 0

    def total(self) -> int:
        return sum(self.pools.values())

    def empty(self) -> None:
        for p in sorted(self.freeable):
            self.freed += self.pools.pop(p, 0)
        self.freeable = set()


class _Mem:
    """The memory policy as the cap reads it: the graphs' pools from the allocator's walk, taken again only after a
    capture or a reset (`capture_lock.GEN`), as the real one."""

    on, ws_floor, peak = True, 0, 1 << 60

    def __init__(self, alloc: _Alloc):
        self.alloc, self._gen, self._walk = alloc, None, None

    def memory(self):
        return 0, 0

    def pools(self):
        gen = capture_lock.GEN["captures"]
        if self._walk is None or gen != self._gen:
            self._gen = gen
            self._walk = {"graphs_reserved": self.alloc.total(), "graphs_pools": max(1, len(self.alloc.pools))}
        return self._walk

    def empty(self, why):
        self.alloc.empty()
        return 0


class _Graph:
    """A CUDAGraph in pool `pid`: a reset hands its pool to the next `empty`."""

    def __init__(self, alloc: _Alloc, pid):
        self.alloc, self.pid, self.resets = alloc, pid, 0

    def pool(self):
        return self.pid

    def reset(self):
        self.resets += 1
        self.alloc.freeable.add(self.pid)


class _Runtime:
    """The shared runtime of a declarative family's slots: its joint graph cache (`_joint_gc`), a real `GraphCache`
    over a real `GraphSet`, holding `gib` of graphs."""

    def __init__(self, alloc: _Alloc, gib: float, t_used: float, n: int = 2):
        gc = GraphCache(GraphSet(), warmups=0)
        gc.graph_set.stream()
        gc.graph_set.t_used = t_used
        for k in range(n):
            pid = ("joint", k)
            alloc.pools[pid] = int(gib * GiB / n)
            gc.graphs[("gk", k)] = _Graph(alloc, pid)
        self.hooks = []
        if hasattr(gc, "add_on_drop"):
            gc.add_on_drop(lambda: self.hooks.append("on_drop"))
        self._joint_gc = gc


class _Serving:
    """A declarative slot (`Serving`): a graph set, its graphs in `alloc`, NO `idle_captures`; `fn` the shared
    runtime. Its drop resets its own graphs only (the joint cache is the server's to drop)."""

    def __init__(self, alloc: _Alloc, idx: int, gib: float, t_used: float, fn, n: int = 4):
        self.alloc, self.idx, self.fn = alloc, idx, fn
        self.graph_set = GraphSet()
        self.graph_set.stream()
        self.graph_set.t_used = t_used
        self.graphs = {}
        for k in range(n):
            pid = ("slot", idx, k)
            alloc.pools[pid] = int(gib * GiB / n)
            self.graphs[k] = _Graph(alloc, pid)
        self.kv = types.SimpleNamespace(length=1000)

    def graph_count(self):
        return len(self.graphs)

    def graph_pools(self):
        return {g.pool() for g in self.graphs.values()}

    def drop_graphs(self):
        n = self.graph_set.drop(list(self.graphs.values()))
        self.graphs = {}
        return n


@contextlib.contextmanager
def _server(engines: dict, alloc: _Alloc, cap_gib: float = 2.0, busy: bool = True, turn=None):
    """STATE with slot 0's engine and side slots 1.. (`engines` index -> engine), the pools read from `alloc`, a
    `cap_gib` cap, `busy`: a request running and one waiting the whole time."""
    from engine import kvpool
    slots = [types.SimpleNamespace(index=i, lock=threading.Lock(), phase="", values={"engine": e, "drafter": None},
                                   pending_rows=None)
             for i, e in sorted(engines.items())]
    real = (app._pools_bytes, kvpool.POOL, app._round_runner.RUNNER, app.LOCK.turn, app.GRAPH_POOL_GIB,
            app.RECLAIM_GRAPHS, dict(app.INFLIGHT))
    keep = {k: dict.get(app.STATE, k) for k in ("engine", "drafter", "pool", "mem", "last_end_mono", "mem_load",
                                                "draining", "graphs_cap_said")}
    released = []
    try:
        app._pools_bytes = lambda pids: sum(alloc.pools.get(p, 0) for p in pids)
        kvpool.POOL = None
        app._round_runner.RUNNER = None
        app.LOCK.turn = turn
        app.GRAPH_POOL_GIB, app.RECLAIM_GRAPHS = cap_gib, True
        app.STATE["engine"], app.STATE["drafter"] = engines.get(0), None
        app.STATE["pool"] = types.SimpleNamespace(
            side=lambda: slots[1:], slots=slots, admission=None, burst=None, turn=turn,
            release_side=lambda s: released.append(s.index))
        app.STATE["mem"] = _Mem(alloc)
        app.STATE["last_end_mono"] = time.monotonic() - 5.0
        app.STATE["mem_load"] = {"pools": {"graphs": {"reserved": alloc.pools.get(("load", 0), 0)}}}
        app.STATE.pop("draining", None)
        app.STATE.pop("graphs_cap_said", None)
        if busy:
            with app.QUEUE:
                app.INFLIGHT["running"], app.INFLIGHT["waiting"] = 1, 1
        yield {s.index: s for s in slots}, released
    finally:
        with app.QUEUE:
            app.INFLIGHT.clear()
            app.INFLIGHT.update(real[6])
        (app._pools_bytes, kvpool.POOL, app._round_runner.RUNNER, app.LOCK.turn, app.GRAPH_POOL_GIB,
         app.RECLAIM_GRAPHS) = real[:6]
        for k, v in keep.items():
            if v is None:
                app.STATE.pop(k, None)
            else:
                app.STATE[k] = v


def _quiet(fn, *a):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        r = fn(*a)
    return r, out.getvalue().splitlines()


def _growth() -> int:
    return app._graphs_growth()[0]


@_host_streams
def test_the_cap_runs_while_requests_run_and_wait_on_a_family_without_idle_captures():
    """Growth 4.5 GiB over a 2 GiB cap (load's 1 GiB not counted), every slot `Serving`-style (no `idle_captures`),
    a request running and one waiting: `graphs_once` still drops idle sets, the least recently used first, until the
    growth is at the low water (1.5 GiB), and returns as before ("off": nothing to capture). Slot 0 served 30 s ago
    and keeps its set; the joint cache, used most recently of the idle ones, is not needed."""
    now = time.monotonic()
    alloc = _Alloc(base=1.0)
    rt = _Runtime(alloc, 0.5, now - 400)
    e = {0: _Serving(alloc, 0, 1.0, now - 30, rt), 1: _Serving(alloc, 1, 1.0, now - 3000, rt),
         2: _Serving(alloc, 2, 1.0, now - 2000, rt), 3: _Serving(alloc, 3, 1.0, now - 1000, rt)}
    with _server(e, alloc):
        assert all(getattr(x, "idle_captures", None) is None for x in e.values())
        assert _growth() == int(4.5 * GiB), _growth()
        got, lines = _quiet(app.graphs_once)
        assert got == "off", got
        drops = [ln for ln in lines if "dropped" in ln]
        assert drops == ["[graphs] dropped slot1: 4 graphs, 1.00 GiB back (why=cap)",
                         "[graphs] dropped slot2: 4 graphs, 1.00 GiB back (why=cap)",
                         "[graphs] dropped slot3: 4 graphs, 1.00 GiB back (why=cap)"], lines
        assert _growth() == int(1.5 * GiB) <= int(app.GRAPH_LOW_WATER * 2.0 * GiB)
        assert not e[0].graph_set.dropped and e[0].graph_count() == 4, "slot 0 served 30 s ago"
        assert rt._joint_gc.graphs and not rt.hooks, "at the low water: the joint cache stays"
        got, lines = _quiet(app.graphs_once)
        assert got == "off" and not [ln for ln in lines if "dropped" in ln], "under the cap: nothing more"
        assert not app.LOCK.locked()
    return "4.5 GiB growth, busy, no idle captures: slots 1, 2, 3 dropped (LRU) to 1.5 GiB; slot 0 and the joint kept"


@_host_streams
def test_a_requests_end_enforces_the_cap():
    """`_par_end` gives the side slot back, then runs the cap: a server that never idles keeps it."""
    now = time.monotonic()
    alloc = _Alloc()
    rt = _Runtime(alloc, 0.25, now - 100)
    e = {0: _Serving(alloc, 0, 2.0, now - 5000, rt), 1: _Serving(alloc, 1, 1.0, now - 10, rt)}
    with _server(e, alloc) as (slots, released):
        assert app._graphs_over_cap() > 0
        slots[1].phase = "decode"
        _, lines = _quiet(app._par_end, app.STATE["pool"], slots[1], "chatcmpl-end")
        assert released == [1] and slots[1].phase == ""
        assert [ln for ln in lines if "dropped" in ln] == ["[graphs] dropped slot0: 4 graphs, 2.00 GiB back (why=cap)"]
        assert app._graphs_over_cap() <= 0 and not e[1].graph_set.dropped
        assert slots_mod.current() is None
    return "the end of a slot-1 request dropped idle slot 0's 2 GiB set: under the cap again"


@_host_streams
def test_the_joint_cache_is_a_holder_and_in_health():
    now = time.monotonic()
    alloc = _Alloc()
    rt = _Runtime(alloc, 0.5, now - 50, n=3)
    e = {0: _Serving(alloc, 0, 1.0, now - 10, rt), 1: _Serving(alloc, 1, 1.0, now - 20, rt)}
    with _server(e, alloc, busy=False):
        hs = app._graph_holders()
        assert [h[0] for h in hs] == [0, 1, app.JOINT], [h[0] for h in hs]
        j = hs[-1]
        assert j[1] is None and j[2] is None and j[3].graph_set is rt._joint_gc.graph_set
        assert j[3].graph_count() == 3 and len(j[3].graph_pools()) == 3
        assert [h[0] for h in app._graph_holders("slot1")] == [0, app.JOINT], "never the asker's own: no slot owns it"
        rep = app._graphs_report()
        by = {r["slot"]: r for r in rep["slots"]}
        assert sorted(by, key=str) == [0, 1, "joint"], by
        assert by["joint"]["graphs"] == 3 and by["joint"]["holding"] and not by["joint"]["dropped"]
        assert by[0]["graphs"] == 1 * 4, by[0]
    return "holders 0, 1, joint; /health memory.graphs.slots has a 'joint' entry with its 3 graphs"


@_host_streams
def test_the_joint_cache_drops_only_while_no_round_can_replay_it():
    """Skipped while the round runner holds a task not done (whatever its engine), while any slot is in a phase,
    while another holder has the GPU turn, while a capture runs; dropped when all is clear (its `on_drop` hooks run,
    one line, the turn taken and given back), and under the turn this thread already holds as its slot's."""
    now = time.monotonic()
    alloc = _Alloc()
    rt = _Runtime(alloc, 0.5, now - 50)
    e = {0: _Serving(alloc, 0, 1.0, now - 10, rt), 1: _Serving(alloc, 1, 1.0, now - 20, rt)}
    turn = slots_mod.Turn()
    with _server(e, alloc, busy=False, turn=turn) as (slots, _):
        j = [h for h in app._graph_holders() if h[0] == app.JOINT][0]
        drop = lambda: _quiet(app._drop_slot_graphs, *j, "reclaim")[0]      # noqa: E731
        task = types.SimpleNamespace(eng=e[1], done=False)
        app._round_runner.RUNNER = types.SimpleNamespace(tasks=[task])
        assert drop() is None and rt._joint_gc.graphs, "a live runner task, on any slot"
        task.done = True
        slots[1].phase = "decode"
        assert drop() is None and rt._joint_gc.graphs, "a slot in a phase (its own round may replay it)"
        slots[1].phase = ""
        turn.acquire("runner")
        try:
            assert drop() is None and rt._joint_gc.graphs, "the turn is another holder's"
        finally:
            turn.release("runner")
        box: list = []
        with capture_lock.GUARD:
            t = threading.Thread(target=lambda: box.append(drop()))
            t.start()
            t.join()
        assert box == [None] and rt._joint_gc.graphs, "a capture runs"
        got, lines = _quiet(app._drop_slot_graphs, *j, "reclaim")
        assert got == int(0.5 * GiB) and not rt._joint_gc.graphs and turn.owner is None, (got, turn.owner)
        assert lines == ["[graphs] dropped the joint graphs: 2 graphs, 0.50 GiB back (why=reclaim)"], lines
        if hasattr(rt._joint_gc, "add_on_drop"):
            assert rt.hooks == ["on_drop"], "the cache's own hooks run with the server's drop"
        assert app.GRAPH_DROPS["last"]["slot"] == app.JOINT
        assert not e[0].graph_set.dropped and not e[1].graph_set.dropped, "no slot's set went with it"
        # captured again; a request on slot 1 holds the turn as its own while it waits for memory
        rt2 = _Runtime(alloc, 0.25, now - 5)
        rt._joint_gc = rt2._joint_gc
        j = [h for h in app._graph_holders() if h[0] == app.JOINT][0]
        turn.acquire(1)
        try:
            assert drop() is None and rt._joint_gc.graphs, "try_acquire never succeeds for the turn's own owner"
            with app._turn_mine(app.STATE["pool"], 1):
                got = drop()
            assert got == int(0.25 * GiB) and not rt._joint_gc.graphs
            assert turn.held_by(1), "the request's turn is still its own"
        finally:
            turn.release(1)
        assert getattr(app._TURN, "who", None) is None
    return "skipped: runner task, a phase, another's turn, a capture; dropped clear (hooks ran) and under its own turn"


@_host_streams
def test_the_cap_and_the_reclaim_reach_the_joint_cache():
    """The joint cache is in the LRU like any slot's set: the cap takes it when it is the oldest idle holder (and
    never one used in the last GRAPH_SET_MIN_IDLE_S), the reclaim takes it for a waiting request."""
    now = time.monotonic()
    alloc = _Alloc()
    rt = _Runtime(alloc, 3.0, now - 9000, n=3)
    e = {0: _Serving(alloc, 0, 0.5, now - 10, rt), 1: _Serving(alloc, 1, 0.5, now - 4000, rt)}
    with _server(e, alloc):
        _, lines = _quiet(app.graphs_once)
        assert [ln for ln in lines if "dropped" in ln] == [
            "[graphs] dropped the joint graphs: 3 graphs, 3.00 GiB back (why=cap)"], lines
        assert not e[1].graph_set.dropped, "under the low water after the joint cache: slot 1 kept"
    alloc = _Alloc()
    rt = _Runtime(alloc, 1.0, now - 5)                      # just used: the cap leaves it, the reclaim may take it
    e = {0: _Serving(alloc, 0, 0.5, now - 3, rt), 1: _Serving(alloc, 1, 2.0, now - 2, rt)}
    with _server(e, alloc):
        _, lines = _quiet(app.graphs_once)
        assert not [ln for ln in lines if "dropped" in ln] and rt._joint_gc.graphs, lines
        got, lines = _quiet(app._kv_reclaim_graphs, int(0.75 * GiB), "slot1")
        assert got == GiB and not rt._joint_gc.graphs and not e[0].graph_set.dropped, (got, lines)
    return "the cap took the oldest holder (joint, 3 GiB); a recent joint cache stays at the cap, the reclaim takes it"


if __name__ == "__main__":
    fails = 0
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        try:
            print(f"  {name:<84} ok   {fn() or ''}")
        except Exception as exc:                                   # noqa: BLE001
            fails += 1
            import traceback
            traceback.print_exc()
            print(f"  {name:<84} FAIL ({exc})")
    print(f"{len(tests) - fails} passed" + (f", {fails} FAILED" if fails else ""))
    sys.exit(1 if fails else 0)
