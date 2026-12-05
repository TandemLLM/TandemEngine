"""Two waiters for memory that hold each other's memory: the admission's hold-and-wait deadlock (server/app.py
`_par_admit`, `_drop_own_graphs`, `_kv_need`; server/slots.py `Admission.ask_yield`, `wait_tick`, `note_yielded`,
`clear_yield`). CPU only: two real request threads in `_par_admit`, slot 0 and side slot 5, with the real `Admission`
and GPU `Turn`; fake engines, KV pages, graph pools and MemAvailable.

THE INCIDENT: slot 0's request bound its slot (the engine lock held) and waited for memory, first in line, 2.75 GiB
short; 43 ms later a continuation bound slot 5 and waited too, second in line. Nothing ran (in flight 0, GPU idle),
yet nothing could free anything: the pool's ladder never takes a slot whose lock is held, so slot 0's own graphs and
its own KV (already written to the NVMe) and slot 5's graphs and KV stayed where they were; slot 5 slept its blind
one-second slices behind slot 0, and both waited up to 3 h.

  * the first in line, still short once the ladder ran, gives back what its own slot holds: its graphs, the idle joint
    graphs (under the GPU turn it holds), its KV pages where they are on the NVMe as they are; its KV need is priced
    again at every check (`_kv_need`): pages its slot gave back are pages to commit again;
  * still short, it asks the last in line to yield (`ask_yield`): that waiter wakes at once (`wait_tick`), drops its
    own graphs (pass 1), then gives back its KV pages (pass 2), each on its own thread, and wakes the asker
    (`note_yielded`); both requests complete, the second priced on the pages it gave back (it waits for the first's
    end instead of being let in on a stale KV need);
  * a waiter that leaves (its client gone) leaves no ask pending for it or by it (`clear_yield`), nor the GPU turn.

Run: python tests/test_admission_waiter_deadlock.py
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

import torch  # noqa: E402

from engine import capture_lock, kvpool  # noqa: E402
from engine.models.graph_set import GraphSet  # noqa: E402
from server import app, slots as slots_mod  # noqa: E402

GiB = 1 << 30
ROW = 32 << 10                    # KV bytes a row: 32,768 rows a GiB
WS = int(0.75 * GiB)              # every prefill's workspace here
FLOOR = 5 * GiB                   # the admission's floor
PROMPT = 8000                     # every prompt's rows (the KV need adds PLAN_MARGIN + SIDE_MARGIN)


def _host_streams(fn):
    """The test with capture_lock's streams made on the host (no CUDA)."""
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


class _Box:
    """The unified memory: MemAvailable is `base` plus what the graphs' pools and the KV pages gave back."""

    def __init__(self, base: int):
        self.base, self.kv_back, self.lock = int(base), 0, threading.Lock()
        self.pools: dict = {}
        self.freeable: set = set()
        self.graphs_back = 0

    def avail(self) -> int:
        with self.lock:
            return self.base + self.graphs_back + self.kv_back

    def empty(self) -> None:
        with self.lock:
            for p in sorted(self.freeable):
                self.graphs_back += self.pools.pop(p, 0)
            self.freeable = set()


class _Mem:
    """The memory policy as `_par_admit` reads it, off (no gate): a constant workspace; `empty` gives the reset
    graphs' pools back."""

    on, peak, ws_floor = False, 1 << 60, 0

    def __init__(self, box: _Box):
        self.box = box

    def workspace_rows(self, n, rows=None, line=True):
        return WS

    def empty(self, why):
        self.box.empty()
        return 0


class _Graph:
    def __init__(self, box: _Box, pid):
        self.box, self.pid = box, pid

    def pool(self):
        return self.pid

    def reset(self):
        self.box.freeable.add(self.pid)


class _Pages:
    """A slot's KV pages: rows [0, rows) committed; `need_bytes` what committing [0, rows) would add."""

    def __init__(self, box: _Box, owner: str, rows: int):
        self.box, self.owner, self.rows = box, owner, int(rows)

    def need_bytes(self, rows: int) -> int:
        return max(0, int(rows) - self.rows) * ROW

    def committed_bytes(self) -> int:
        return self.rows * ROW

    def trim(self, rows: int = 0) -> int:
        got = max(0, self.rows - int(rows)) * ROW
        self.rows = min(self.rows, int(rows))
        with self.box.lock:
            self.box.kv_back += got
        return got

    def ensure(self, rows: int) -> int:
        add = self.need_bytes(rows)
        self.rows = max(self.rows, int(rows))
        with self.box.lock:
            self.box.kv_back -= add
        return add


class _Engine:
    """A slot's engine: a graph set holding `graphs_gib` in the box's pools, `kv_gib` of KV pages; `fn` the shared
    runtime (its joint graph cache, when given)."""

    def __init__(self, box: _Box, idx: int, graphs_gib: float, kv_gib: float, fn=None):
        self.idx, self.fn = idx, fn
        self.graph_set = GraphSet()
        self.graphs = {}
        if graphs_gib:
            self.graph_set.stream()
            self.graph_set.t_used = time.monotonic()
            for k in range(2):
                pid = ("slot", idx, k)
                box.pools[pid] = int(graphs_gib * GiB / 2)
                self.graphs[k] = _Graph(box, pid)
        pages = _Pages(box, f"slot{idx}", int(kv_gib * GiB) // ROW)
        self.kv = types.SimpleNamespace(pages=pages, max_len=1 << 20, length=pages.rows)

    def graph_count(self):
        return len(self.graphs)

    def graph_pools(self):
        return {g.pool() for g in self.graphs.values()}

    def drop_graphs(self):
        n = self.graph_set.drop(list(self.graphs.values()))
        self.graphs = {}
        return n


class _Spill:
    """The NVMe tier of a slot's rows: `current` the entry when the rows are on it as they are; `candidate` the rows
    a restore would serve once the slot's own rows went."""

    def __init__(self, current: bool):
        self.on = bool(current)

    def current(self, res):
        return {"eid": "e1"} if self.on else None

    def candidate(self, res, keys, n, *a, **kw):
        return ("e1", PROMPT - 10) if self.on and res.valid == 0 else None


class _Resident:
    """A slot's resident conversation: the prompt resumes at `start` in its rows."""

    def __init__(self, valid: int, start: int, spill: _Spill, owner: str):
        self.valid, self.start, self.spiller, self.owner = int(valid), int(start), spill, owner
        self._stash, self.cleared = None, 0

    def resume_estimate(self, keys, n, mm_ok):
        return (min(self.start, self.valid), "resident" if self.valid else None)

    def clear(self):
        self.valid, self.cleared = 0, self.cleared + 1


class _Handler:
    def __init__(self, gone=None):
        self.gone, self.sent = gone, []

    def _client_gone(self):
        return bool(self.gone is not None and self.gone.is_set())

    def _busy(self, code, msg, retry=None):
        self.sent.append(code)

    def _send_bytes(self, code, body, extra_headers=()):
        self.sent.append(code)


class _ThreadOut(io.TextIOBase):
    """`sys.stdout` while the requests run: each thread's lines in its own buffer (a `redirect_stdout` per thread
    would swap the one process-wide stream under the other thread)."""

    def __init__(self):
        self.bufs: dict = {}
        self.lock = threading.Lock()

    def write(self, s):
        with self.lock:
            self.bufs.setdefault(threading.get_ident(), []).append(s)
        return len(s)

    def flush(self):
        pass

    def of(self, ident) -> str:
        with self.lock:
            return "".join(self.bufs.get(ident, ()))


@contextlib.contextmanager
def _server(box: _Box, eng0: _Engine, eng5: _Engine, res0: _Resident, res5: _Resident, timeout_s: float = 30.0):
    """STATE with slot 0 (its engine and resident conversation) and side slot 5 (in its values), a real `Admission`
    on the box's MemAvailable, a real GPU `Turn` (the engine lock takes it as slot 0), the pool's ladder with its
    graphs level, the NVMe write recorded, each thread's printed lines kept apart."""
    adm = slots_mod.Admission(FLOOR, meminfo=lambda: {"MemAvailable": box.avail()})
    turn = slots_mod.Turn()
    side = slots_mod.Slot(5, 1 << 20, values={"engine": eng5, "resident": res5, "drafter": None})
    slot0 = slots_mod.Slot(0, 1 << 20)
    pool = types.SimpleNamespace(admission=adm, turn=turn, burst=None, slots=[slot0, side], side=lambda: [side],
                                 running=lambda: 0, release_side=lambda s: None)
    written = []
    out = _ThreadOut()
    real = (kvpool.POOL, app.LOCK.turn, app._round_runner.RUNNER, app._write_rows, app._pools_bytes,
            app.RECLAIM_GRAPHS, app.GRAPH_POOL_GIB, dict(app.INFLIGHT), sys.stdout)
    keep = {k: dict.get(app.STATE, k) for k in ("engine", "resident", "drafter", "pool", "mem", "queue_timeout",
                                                "draining", "verbose", "mem_load")}
    try:
        kvpool.POOL = types.SimpleNamespace(reclaimers=[("graphs", app._kv_reclaim_graphs)],
                                            stats={"reclaims": 0, "reclaimed_bytes": 0}, meminfo=box.avail)
        app.LOCK.turn = turn
        app._round_runner.RUNNER = None
        app.RECLAIM_GRAPHS, app.GRAPH_POOL_GIB = True, 0.0
        app._pools_bytes = lambda pids: sum(box.pools.get(p, 0) for p in pids)
        app._write_rows = lambda res, eng, drafter, why, *a, **kw: (written.append((res.owner, why)) or
                                                                     ({"eid": "e1"}, None))
        app.STATE["engine"], app.STATE["resident"], app.STATE["drafter"] = eng0, res0, None
        app.STATE["pool"], app.STATE["mem"] = pool, _Mem(box)
        app.STATE["queue_timeout"] = float(timeout_s)
        app.STATE.pop("draining", None)
        app.STATE.pop("verbose", None)
        app.STATE.pop("mem_load", None)
        sys.stdout = out
        yield types.SimpleNamespace(adm=adm, turn=turn, pool=pool, side=side, slot0=slot0, written=written, out=out)
    finally:
        sys.stdout = real[8]
        with app.QUEUE:
            app.INFLIGHT.clear()
            app.INFLIGHT.update(real[7])
        (kvpool.POOL, app.LOCK.turn, app._round_runner.RUNNER, app._write_rows, app._pools_bytes,
         app.RECLAIM_GRAPHS, app.GRAPH_POOL_GIB) = real[:7]
        for k, v in keep.items():
            if v is None:
                app.STATE.pop(k, None)
            else:
                app.STATE[k] = v


class _Request(threading.Thread):
    """A request's thread as the handler runs it: its slot bound (slot 0: the engine lock, which takes the turn as
    slot 0; a side slot: its lock, then its turn once `go` is set), `_par_admit`, then `hold_s` of work (its
    prefill commits its KV need) and its end (`_par_end`)."""

    def __init__(self, srv, cid: str, side=None, handler=None, hold_s: float = 0.0, after=None, prompt_rows: int = PROMPT):
        super().__init__(daemon=True)
        self.srv, self.cid, self.side, self.h = srv, cid, side, handler or _Handler()
        self.hold_s, self.after, self.prompt_rows = hold_s, after, int(prompt_rows)
        self.bound, self.go = threading.Event(), threading.Event()
        self.result, self.err, self.t_admitted, self.t_end, self.log = None, None, None, None, ""

    def run(self):
        pool = self.srv.pool
        try:
            if self.side is None:
                app.LOCK.acquire()
            else:
                self.side.lock.acquire()
                slots_mod.bind(self.side)
            self.bound.set()
            self.go.wait()
            try:
                if self.side is not None:
                    pool.turn.reset(self.side.index)
                    pool.turn.acquire(self.side.index)
                ok = app.Handler._par_admit(self.h, pool, self.cid, torch.zeros(self.prompt_rows, dtype=torch.long))
                self.result = ok
                if ok:
                    self.t_admitted = time.monotonic()
                    if self.after is not None:
                        self.after(self)
                    eng = app.STATE.get("engine")
                    eng.kv.pages.ensure(self.prompt_rows + app.PLAN_MARGIN + app.SIDE_MARGIN)
                    time.sleep(self.hold_s)
                    self.t_end = time.monotonic()
                    app._par_end(pool, self.side, self.cid)
            finally:
                if self.side is None:
                    app.LOCK.release()
                else:
                    if pool.turn.held_by(self.side.index):
                        pool.turn.release(self.side.index)
                    slots_mod.bind(None)
                    self.side.lock.release()
        except BaseException as exc:                               # noqa: BLE001
            self.err = exc
        finally:
            self.log = self.srv.out.of(threading.get_ident())


def _wait_for(cond, s: float = 10.0) -> None:
    end = time.monotonic() + s
    while not cond():
        if time.monotonic() > end:
            raise AssertionError("timed out")
        time.sleep(0.005)


def _start_pair(srv, a: _Request, b: _Request) -> None:
    """Slot 5 bound first (its previous turn's continuation, so the ladder never takes its slot), then slot 0's
    request first in line, then slot 5's second (it waits 43 ms after slot 0 in the incident)."""
    b.start()
    _wait_for(b.bound.is_set)
    a.go.set()
    a.start()
    _wait_for(lambda: a.cid in srv.adm.waiting)
    b.go.set()
    _wait_for(lambda: b.cid in srv.adm.waiting or b.result is not None)


# ------------------------------------------------------------------ the yield, unit by unit

def test_ask_yield_picks_the_last_in_line_graphs_first_then_kv_then_the_next():
    adm = slots_mod.Admission(FLOOR, meminfo=None)
    for k in ("first", "second", "third"):
        adm.wait(k)
        time.sleep(0.002)
    assert adm.ask_yield("first", GiB) is True
    t0 = time.monotonic()
    assert adm.wait_tick("third", 5.0) == 1 and time.monotonic() - t0 < 0.1, "the last in line, graphs, at once"
    assert adm.ask_yield("first", GiB) is True, "one ask pending at a time"
    assert adm.wait_tick("second", 0.01) == 0, "the second in line is not asked yet"
    woke = []
    t = threading.Thread(target=lambda: woke.append((adm.wait_tick("first", 5.0), time.monotonic())))
    t.start()
    time.sleep(0.05)
    adm.note_yielded("third", GiB // 4)
    t.join()
    assert woke[0][0] == 0 and woke[0][1] - t0 < 1.0, "the asker woken at once, a plain tick"
    assert adm.ask_yield("first", GiB) and adm.wait_tick("third", 1.0) == 2, "then its KV pages"
    adm.note_yielded("third", 0)
    assert adm.ask_yield("first", GiB) and adm.wait_tick("second", 1.0) == 1, "then the next one up the line"
    adm.note_yielded("second", 0)
    assert adm.ask_yield("first", GiB) and adm.wait_tick("second", 1.0) == 2
    adm.note_yielded("second", 0)
    assert adm.ask_yield("first", GiB) is False, "nobody left with anything to yield"
    assert adm.stats["yield_asks"] == 4 and adm.stats["yields"] == 4 and adm.stats["yielded_bytes"] == GiB // 4
    return "third: graphs, KV; then second: graphs, KV; then none; the asker woken at once"


def test_clear_yield_leaves_nothing_pending_for_or_by_a_waiter_that_stops():
    adm = slots_mod.Admission(FLOOR, meminfo=None)
    for k in ("a", "b", "c"):
        adm.wait(k)
        time.sleep(0.002)
    assert adm.ask_yield("a")
    assert "c" in adm._asks
    adm.unwait("c")                                     # the asked waiter leaves (admitted, gone, refused)
    assert not adm._asks and "c" not in adm._yielded
    assert "a" in adm._woken and adm.wait_tick("a", 0.01) == 0, "asker woken when target departs"
    assert adm.ask_yield("a") and adm._asks["b"]["by"] == "a"
    adm.clear_yield("a")                                # the asker leaves: its ask goes with it
    assert not adm._asks and adm.wait_tick("b", 0.01) == 0
    adm.clear_yield("a")                                # idempotent
    return "the asked one leaves: its ask goes and asker wakes; the asker leaves: its asks go"


def test_ask_yield_never_strands_asker_when_target_departs_concurrently():
    """Atomic `lock -> _ycv` in `ask_yield` and `unwait` (plus stale-target pruning) ensures a departing waiter
    never leaves a ghost entry in `_asks` that blocks the asker from advancing to the next waiter."""
    adm = slots_mod.Admission(FLOOR, meminfo=None)
    for k in ("a", "b"):
        adm.wait(k)
        time.sleep(0.002)
    # Simulate a stale ask entry whose target already left `waiting`: `ask_yield` prunes it and advances to "b".
    with adm._ycv:
        adm._asks["ghost"] = {"pass": 1, "by": "a", "short": GiB, "t": time.monotonic()}
    assert adm.ask_yield("a", GiB) is True
    assert "ghost" not in adm._asks and "b" in adm._asks and adm._asks["b"]["by"] == "a"
    adm.clear_yield("a")
    # Concurrent race: many iterations of "c" departing via `unwait` while "a" calls `ask_yield`.
    for i in range(200):
        c = f"c-{i}"
        adm.wait(c)
        go = threading.Barrier(2)

        def depart():
            go.wait()
            adm.unwait(c)

        t = threading.Thread(target=depart)
        t.start()
        go.wait()
        adm.ask_yield("a", GiB)
        t.join()
        with adm.lock, adm._ycv:
            assert c not in adm._asks, f"departed waiter {c} left stranded in _asks"
            adm._asks.clear()
            adm._yielded.clear()
    return "stale ghost pruned; 200 concurrent ask_yield vs unwait races left 0 stranded asks"


# ------------------------------------------------------------------ the two-slot deadlock

@_host_streams
def test_first_in_line_gives_back_its_own_graphs_joint_graphs_and_spilled_kv():
    """Slot 0 (first in line): 0.25 GiB of its own graphs, the runtime's idle joint graphs 0.25 GiB, 3 GiB of KV
    pages its conversation holds and the NVMe holds as they are. Slot 5: 0.25 GiB of graphs and 1.5 GiB of KV, its
    slot lock held. MemAvailable 5.0 GiB, floor 5.0, each needs a 0.75 GiB workspace: both short, nothing in flight.
    The ladder takes the joint graphs (under the turn slot 0 holds), then slot 0 its own graphs, then its own KV
    (its need priced again: the prompt's pages to commit anew); it is admitted, then slot 5, which gave nothing."""
    box = _Box(5 * GiB)

    class _Rt:
        pass
    rt = _Rt()
    from engine.methods.passes.graphs import GraphCache
    rt._joint_gc = GraphCache(GraphSet(), warmups=0)
    rt._joint_gc.graph_set.stream()
    for k in range(2):
        box.pools[("joint", k)] = GiB // 8
        rt._joint_gc.graphs[k] = _Graph(box, ("joint", k))
    eng0 = _Engine(box, 0, 0.25, 3.0, fn=rt)
    eng5 = _Engine(box, 5, 0.25, 1.5, fn=rt)
    res0 = _Resident(eng0.kv.pages.rows, PROMPT - 10, _Spill(True), "conv-a")
    res5 = _Resident(eng5.kv.pages.rows, PROMPT - 10, _Spill(False), "conv-b")
    with _server(box, eng0, eng5, res0, res5) as srv:
        a = _Request(srv, "chatcmpl-a", hold_s=0.2)
        b = _Request(srv, "chatcmpl-b", side=srv.side)
        t0 = time.monotonic()
        _start_pair(srv, a, b)
        a.join(10)
        b.join(10)
        assert a.err is None and b.err is None, (a.err, b.err)
        assert a.result is True and b.result is True, (a.result, b.result, a.h.sent, b.h.sent)
        assert time.monotonic() - t0 < 6.0
        assert not rt._joint_gc.graphs and not eng0.graphs, "the joint graphs and its own graphs went"
        assert res0.cleared == 1 and srv.written == [], ("already current on NVMe: no duplicate write", srv.written)
        assert eng5.graphs and eng5.kv.pages.rows > 0 and res5.cleared == 0, "slot 5 kept what it holds"
        assert srv.adm.stats.get("yield_asks", 0) == 0, "no waiter was asked"
        assert "dropped the joint graphs" in a.log and "dropped slot0" in a.log and "own slot's KV" in a.log, a.log
        assert not srv.adm.held and not srv.adm.waiting and not srv.adm._asks
        assert srv.turn.owner is None and not app.LOCK.locked()
    return "slot 0: joint 0.25 + own graphs 0.25 + own current KV 3 GiB (no dup write); slot 5 untouched"


@_host_streams
def test_the_last_in_line_yields_its_graphs_then_its_kv_and_both_complete():
    """Slot 0 (first in line) holds no graphs and KV pages it needs (its rows, not on the NVMe): nothing of its own to
    give. Slot 5 (second) holds 0.25 GiB of graphs and 1.5 GiB of KV not yet on NVMe (`_Spill(False)`). MemAvailable
    5.0, floor 5.0, 0.75 each: slot 0 asks slot 5, which drops its graphs (0.25: still short), then writes & gives
    back its KV (1.5): slot 0 is admitted. Slot 5 now needs its prompt's pages again (0.50 GiB, `_kv_need`): with
    slot 0's 0.75 held it is short by 0.25 and waits for slot 0's end (a stale need of 0 would have let it in),
    then is admitted."""
    box = _Box(5 * GiB)
    eng0 = _Engine(box, 0, 0.0, 2.0)
    eng5 = _Engine(box, 5, 0.25, 1.5)
    res0 = _Resident(eng0.kv.pages.rows, PROMPT - 10, _Spill(False), "conv-a")
    res5 = _Resident(eng5.kv.pages.rows, PROMPT - 10, _Spill(False), "conv-b")
    with _server(box, eng0, eng5, res0, res5) as srv:
        seen = {}
        a = _Request(srv, "chatcmpl-a", hold_s=0.6,
                     after=lambda r: seen.update(b_held_at_a=("chatcmpl-b" in srv.adm.held),
                                                 avail=box.avail()))
        b = _Request(srv, "chatcmpl-b", side=srv.side)
        t0 = time.monotonic()
        _start_pair(srv, a, b)
        a.join(10)
        b.join(10)
        assert a.err is None and b.err is None, (a.err, b.err)
        assert a.result is True and b.result is True, (a.h.sent, b.h.sent, getattr(a, "log", ""))
        assert time.monotonic() - t0 < 8.0, time.monotonic() - t0
        assert not eng5.graphs and res5.cleared == 1 and srv.written == [("conv-b", "kv_pool")], srv.written
        assert srv.side.written == {"eid": "e1", "owner": "conv-b"}, srv.side.written
        assert eng0.kv.pages.rows > 0 and res0.cleared == 0, "slot 0 kept the rows it resumes in"
        assert srv.adm.stats["yield_asks"] == 2 and srv.adm.stats["yields"] == 2, srv.adm.stats
        assert srv.adm.stats["yielded_bytes"] == int(1.75 * GiB), srv.adm.stats
        assert seen["avail"] == int(6.75 * GiB) and not seen["b_held_at_a"]
        assert b.t_admitted >= a.t_end, "slot 5 waited for slot 0's end: its KV need priced on the pages it gave"
        assert "gives way to the first in line: its graphs" in b.log and "its KV pages" in b.log, b.log
        assert not srv.adm.held and not srv.adm.waiting and not srv.adm._asks and not srv.adm._yielded
        assert srv.turn.owner is None and not app.LOCK.locked()
    return "slot 5 yielded 0.25 GiB graphs then wrote & gave back 1.5 GiB KV; slot 0 admitted, then slot 5"


@_host_streams
def test_continuation_with_zero_net_gain_keeps_own_hot_kv_and_yields_waiter():
    """Slot 0 (first in line) continues a 32,768-row (1.0 GiB) conversation that is ALREADY current on NVMe
    (`_Spill(True)`), with a longer prompt (40,000 rows -> `need_bytes(kv_rows) > 0`, 0 B net gain from trimming own
    KV). `self_reclaim` MUST skip own-KV eviction (keeping hot resident KV intact) and cooperatively yield slot 5
    (whose KV is also current on NVMe -> skips duplicate write, sets `slot.written`). Both requests complete."""
    box = _Box(5 * GiB)
    eng0 = _Engine(box, 0, 0.0, 1.0)
    eng5 = _Engine(box, 5, 0.25, 2.0)
    res0 = _Resident(eng0.kv.pages.rows, eng0.kv.pages.rows - 10, _Spill(True), "conv-a")
    res5 = _Resident(eng5.kv.pages.rows, PROMPT - 10, _Spill(True), "conv-b")
    with _server(box, eng0, eng5, res0, res5) as srv:
        a = _Request(srv, "chatcmpl-a", hold_s=0.3, prompt_rows=40000)
        b = _Request(srv, "chatcmpl-b", side=srv.side)
        t0 = time.monotonic()
        _start_pair(srv, a, b)
        a.join(10)
        b.join(10)
        assert a.err is None and b.err is None, (a.err, b.err)
        assert a.result is True and b.result is True, (a.result, b.result, a.h.sent, b.h.sent)
        assert time.monotonic() - t0 < 8.0, time.monotonic() - t0
        assert res0.cleared == 0 and eng0.kv.pages.rows >= 40000, "zero-gain continuation kept its hot resident KV"
        assert res5.cleared == 1 and srv.written == [], ("slot 5 current on NVMe: skipped dup write", srv.written)
        assert srv.side.written == {"eid": "e1", "owner": "conv-b"}, srv.side.written
        assert srv.adm.stats["yield_asks"] == 2 and srv.adm.stats["yields"] == 2, srv.adm.stats
        assert not srv.adm.held and not srv.adm.waiting and not srv.adm._asks and not srv.adm._yielded
        assert srv.turn.owner is None and not app.LOCK.locked()
    return "0-gain continuation kept slot 0's hot KV; slot 5 yielded graphs + current KV (no dup write); both finished"


@_host_streams
def test_a_waiter_whose_client_leaves_leaves_no_ask_and_no_turn():
    """As above, but slot 5's client leaves once it waits: its thread ends with ClientGone (yielding what it was
    asked first or not), no ask stays pending for or by it, its turn is free; slot 0, alone and still short with no
    one left to ask, is refused at its bound with a 503, its wait's state cleared too."""
    box = _Box(5 * GiB)
    eng0 = _Engine(box, 0, 0.0, 2.0)
    eng5 = _Engine(box, 5, 0.0, 0.0)                    # nothing to yield: slot 0 stays short
    res0 = _Resident(eng0.kv.pages.rows, PROMPT - 10, _Spill(False), "conv-a")
    res5 = _Resident(0, 0, _Spill(False), "conv-b")
    gone = threading.Event()
    with _server(box, eng0, eng5, res0, res5, timeout_s=2.5) as srv:
        a = _Request(srv, "chatcmpl-a")
        b = _Request(srv, "chatcmpl-b", side=srv.side, handler=_Handler(gone))
        _start_pair(srv, a, b)
        gone.set()
        b.join(10)
        assert isinstance(b.err, app.ClientGone), b.err
        assert "chatcmpl-b" not in srv.adm.waiting and "chatcmpl-b" not in srv.adm._asks
        assert not any(x["by"] == "chatcmpl-b" for x in srv.adm._asks.values())
        assert not srv.turn.held_by(5)
        a.join(10)
        assert a.err is None and a.result is False and a.h.sent == [503], (a.err, a.result, a.h.sent)
        assert not srv.adm.held and not srv.adm.waiting and not srv.adm._asks and not srv.adm._yielded
        assert srv.adm.stats["timeouts"] == 1
        assert srv.turn.owner is None and not app.LOCK.locked()
    return "slot 5 left: ClientGone, no ask for or by it, turn free; slot 0 refused (503) at its 2.5 s bound, clean"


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
