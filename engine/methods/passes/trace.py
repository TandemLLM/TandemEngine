"""The launch recorder (ENG-494, R2): design D46's P2 and D49's test.

A record is what a pass issues at the launch boundary, in order, one event each:

    aten    every tensor operation, from torch's dispatcher below autograd: its op, each argument's shape,
            strides, dtype and producer, its scalars; `cls` says what it is: a view, an allocation (no tensor
            argument), a host read, a staging copy (into or out of a control buffer), or an op
    jit     every Triton launch (`wrap_triton`): the kernel, its grid, its arguments and constexprs
    native  every function of a native extension module the caller hands in (`wrap_module`), or a stand-in
            for one (`standin_module`)
    call    a Python function the caller wraps (`wrap`), run as it is or by a stand-in
    flag    a global flag the caller names (`flag`), when its value changes; the first values at the start
    ctx     entering and leaving a backend context the caller names (`context`), with its arguments

Inside a launch or a call nothing else is recorded: it is one unit. An argument's producer is the event that
last wrote its storage ("e<i>"), else the caller's name for it (`name`, `names`), else the order in which the
record first saw it ("in<k>"), so two runs of the same plan give the same labels: every tensor the record labels
is kept alive while it is open, so no storage's address is taken again by another (P2 runs on a tiny model). A
Python scalar reaches the dispatcher as a 0-dim host tensor; its value is recorded with it. An operation writes its
outputs and every argument its schema marks written; a launch writes what it returns, what the caller says it
writes (`writes`), and every tensor argument nothing had written since its allocation.

Device names are left out of the record, so a CPU run and a device run compare event for event.

D49: `outside()` is every event that computes a value outside a step of an op (`step`): a launch, a call, or
an operation that is not a view, an allocation, a host read or a staging copy. The passes may issue only those
outside a step; their test asserts the list is empty.

The CPU form: `shim` puts the box's GPU profile in place of the device's (`tools.gpu.profile`), and
`standin_module` / `wrap(..., standin=)` run named launch points by host stand-ins recorded under the launch
point's own name. Code that branches on the profile then issues the device's launches on a CPU; code that
branches on a tensor's device does not, which is why a family's CPU form counts only once its record equals
the box record (D46).
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import types

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

#: operations that read a result to the host: they compute no stored value
HOST_READS = frozenset({"aten._local_scalar_dense.default", "aten.item.default", "aten.equal.default"})
#: copies, which outside a step are allowed only into or out of a control buffer
COPIES = frozenset({"aten.copy_.default", "aten._to_copy.default", "aten.copy.default"})
#: what a launch is
LAUNCHES = frozenset({"jit", "native", "call"})
_MISSING = object()


def _key(t: torch.Tensor):
    """A tensor's storage, as the record tracks it (None: nothing to track)."""
    try:
        p = t.untyped_storage().data_ptr()
    except (RuntimeError, NotImplementedError, TypeError):
        return None
    return p or None


def _scalar(v):
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, torch.dtype):
        return str(v).replace("torch.", "")
    if isinstance(v, torch.device):
        return "<device>"
    if isinstance(v, (torch.memory_format, torch.layout)):
        return str(v)
    if type(v).__name__ == "constexpr" and hasattr(v, "value"):
        return _scalar(v.value)
    if isinstance(v, slice):
        return f"slice({v.start},{v.stop},{v.step})"
    return f"<{type(v).__name__}>"


def _flag_value(v):
    if isinstance(v, dict):
        body = json.dumps({str(k): repr(x) for k, x in v.items()}, sort_keys=True)
        return f"dict:{len(v)}:{hashlib.sha256(body.encode()).hexdigest()[:16]}"
    return _scalar(v)


class _Mode(TorchDispatchMode):
    def __init__(self, rec: "Recorder"):
        super().__init__()
        self.rec = rec

    def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
        kwargs = kwargs or {}
        if self.rec._quiet or not self.rec._active:
            return func(*args, **kwargs)
        return self.rec._aten(func, args, kwargs)


class Recorder:
    """`with Recorder() as rec: ...` records; `rec.events` is the record."""

    def __init__(self):
        self.events: list[dict] = []
        self._writer: dict = {}       # storage -> "e<i>", the event that last wrote it
        self._fresh: set = set()      # storages an allocation made and nothing wrote since
        self._names: dict = {}        # storage -> the caller's name
        self._seen: dict = {}         # storage -> "in<k>"
        self._control: set = set()    # storages of control buffers
        self._keep: list = []         # every tensor the record labelled or saw written, alive until it closes: no
                                      # storage is freed and its address taken again while a label points at it
        self._steps: list = []
        self._flags: dict = {}
        self._last: dict = {}
        self._undo: list = []
        self._quiet = 0
        self._active = False
        self._mode = None

    # ------------------------------------------------------------------ inputs
    def name(self, t: torch.Tensor, label: str) -> None:
        k = _key(t)
        if k is not None:
            self._names[k] = label

    def names(self, tensors: dict, prefix: str = "") -> None:
        for n, t in tensors.items():
            if torch.is_tensor(t):
                self.name(t, f"{prefix}{n}")

    def control(self, *tensors) -> None:
        """Control buffers (tokens, positions, slots, ancestors, ...): copies into or out of them are staging."""
        for t in tensors:
            k = _key(t)
            if k is not None:
                self._control.add(k)

    # ------------------------------------------------------------------ what is recorded
    def _label(self, t: torch.Tensor):
        k = _key(t)
        if k is None:
            return None
        self._keep.append(t)
        if k in self._writer:
            return self._writer[k]
        if k in self._names:
            return self._names[k]
        got = self._seen.get(k)
        if got is None:
            got = self._seen[k] = f"in{len(self._seen)}"
        return got

    def _arg(self, v):
        if torch.is_tensor(v):
            d = {"t": list(v.shape), "s": list(v.stride()), "dtype": str(v.dtype).replace("torch.", ""),
                 "src": self._label(v)}
            if v.dim() == 0 and v.device.type == "cpu":
                # a Python scalar reaches the dispatcher as a 0-dim host tensor: its value is a scalar of the call
                self._quiet += 1
                try:
                    d["v"] = _scalar(v.item())
                finally:
                    self._quiet -= 1
            return d
        if isinstance(v, (list, tuple)):
            return [self._arg(x) for x in v]
        return _scalar(v)

    def _kw(self, kwargs: dict) -> dict:
        return {k: self._arg(v) for k, v in sorted((kwargs or {}).items())}

    def _emit(self, kind: str, name: str, **fields) -> dict:
        ev = {"i": len(self.events), "kind": kind, "name": name, "step": self._steps[-1] if self._steps else None}
        ev.update(fields)
        self.events.append(ev)
        return ev

    def _wrote(self, ev: dict, t: torch.Tensor, alloc: bool = False) -> None:
        k = _key(t)
        if k is None:
            return
        self._keep.append(t)
        self._writer[k] = f"e{ev['i']}"
        if alloc:
            self._fresh.add(k)
        else:
            self._fresh.discard(k)

    def _aten(self, func, args, kwargs):
        name = str(func)
        schema = func._schema
        tensors = [v for v in tree_flatten((list(args), kwargs))[0] if torch.is_tensor(v)]
        if any(r.alias_info is not None and not r.alias_info.is_write for r in schema.returns):
            cls = "view"
        elif not tensors:
            cls = "alloc"
        elif name in HOST_READS:
            cls = "host"
        elif name in COPIES and any(_key(t) in self._control for t in tensors):
            cls = "stage"
        else:
            cls = "op"
        if cls == "op":
            self._sample_flags()
        ev = self._emit("aten", name, cls=cls, a=self._arg(list(args)), k=self._kw(kwargs))
        out = func(*args, **kwargs)
        if cls == "view":
            return out
        for t in tree_flatten(out)[0]:
            if torch.is_tensor(t):
                self._wrote(ev, t, alloc=cls == "alloc")
        for i, a in enumerate(schema.arguments):
            if a.alias_info is not None and a.alias_info.is_write:
                v = args[i] if i < len(args) else kwargs.get(a.name)
                for t in tree_flatten(v)[0]:
                    if torch.is_tensor(t):
                        self._wrote(ev, t)
        return out

    def _launch(self, kind: str, name: str, call, args, kwargs, shown: dict | None = None, writes=(), extra=None):
        self._sample_flags()
        ev = self._emit(kind, name, a=self._arg(list(args)), k=self._kw(kwargs if shown is None else shown),
                        **(extra or {}))
        tensors = [v for v in tree_flatten((list(args), dict(kwargs)))[0] if torch.is_tensor(v)]
        self._quiet += 1
        try:
            out = call()
        finally:
            self._quiet -= 1
        for t in tensors:
            if _key(t) in self._fresh:
                self._wrote(ev, t)
        for w in writes:
            v = args[w] if isinstance(w, int) and w < len(args) else kwargs.get(w) if isinstance(w, str) else None
            if torch.is_tensor(v):
                self._wrote(ev, v)
        for t in tree_flatten(out)[0]:
            if torch.is_tensor(t):
                self._wrote(ev, t)
        return out

    def _sample_flags(self) -> None:
        for name, read in self._flags.items():
            try:
                v = _flag_value(read())
            except Exception as e:                       # noqa: BLE001  (a flag that cannot be read is a value too)
                v = f"<{type(e).__name__}>"
            if self._last.get(name, _MISSING) != v:
                self._last[name] = v
                self._emit("flag", name, value=v)

    # ------------------------------------------------------------------ what the caller names
    def flag(self, name: str, read) -> None:
        """A global flag read by `read()`: an event whenever its value changes (sampled at every launch, call,
        operation and step)."""
        self._flags[name] = read

    def wrap(self, owner, attr: str, kind: str = "call", standin=None, writes=(), label: str | None = None):
        """`owner.attr` recorded as one event of `kind` while the record is open; run by `standin` when given
        (a host stand-in recorded under the launch point's own name). Undone when the record closes."""
        orig = getattr(owner, attr)
        raw = owner.__dict__.get(attr, _MISSING) if isinstance(owner, type) else _MISSING
        body = standin if standin is not None else orig
        name = label or f"{getattr(owner, '__name__', type(owner).__name__)}.{attr}"
        rec = self

        @functools.wraps(orig)
        def run(*a, **k):
            if not rec._active or rec._quiet:
                return body(*a, **k)
            return rec._launch(kind, name, lambda: body(*a, **k), a, k, writes=writes)
        setattr(owner, attr, staticmethod(run) if isinstance(raw, staticmethod) else run)
        if isinstance(owner, type):
            # a class gets back its own attribute as it was (a staticmethod stays one), or loses the one set here
            self._undo.append(lambda: setattr(owner, attr, raw) if raw is not _MISSING else delattr(owner, attr))
        else:
            self._undo.append(lambda: setattr(owner, attr, orig))
        return run

    def wrap_module(self, mod, prefix: str = "fn_", kind: str = "native") -> int:
        """Every callable of a native extension module whose name starts with `prefix`."""
        n = 0
        for attr in sorted(dir(mod)):
            if attr.startswith(prefix) and callable(getattr(mod, attr)):
                self.wrap(mod, attr, kind, label=f"{kind}.{attr}")
                n += 1
        return n

    def standin_module(self, owner, attr: str, functions: dict) -> None:
        """`owner.attr()` (a module getter, e.g. a kernel file's `_module`) returns a module whose functions are
        `functions`' host stand-ins, each recorded as the native launch of its name."""
        fake = types.SimpleNamespace(**functions)
        for name in functions:
            self.wrap(fake, name, "native", label=f"native.{name}")
        orig = getattr(owner, attr)
        setattr(owner, attr, lambda *a, **k: fake)
        self._undo.append(lambda: setattr(owner, attr, orig))

    def wrap_triton(self) -> bool:
        """Every Triton launch (the compiled kernels' `JITFunction.run` and the interpreter's), while the record
        is open. False where Triton is not installed."""
        try:
            from triton.runtime import jit as _jit
        except ImportError:
            return False
        classes = [_jit.JITFunction]
        try:
            from triton.runtime import interpreter as _ip
            classes.append(_ip.InterpretedFunction)
        except (ImportError, AttributeError):
            pass
        rec = self
        for cls in classes:
            orig = cls.__dict__.get("run")
            if orig is None:
                continue

            def run(self_, *a, _orig=orig, **k):
                if not rec._active or rec._quiet:
                    return _orig(self_, *a, **k)
                fn = getattr(self_, "fn", None)
                name = f"jit.{getattr(fn, '__module__', '?')}.{getattr(fn, '__name__', '?')}"
                grid = k.get("grid")
                g = [_scalar(x) for x in grid] if isinstance(grid, (tuple, list)) else \
                    ("<fn>" if callable(grid) else _scalar(grid))
                shown = {x: v for x, v in k.items() if x not in ("grid", "warmup")}
                return rec._launch("jit", name, lambda: _orig(self_, *a, **k), a, k, shown=shown, extra={"grid": g})
            setattr(cls, "run", run)
            self._undo.append(functools.partial(setattr, cls, "run", orig))
        return True

    def context(self, owner, attr: str, label: str | None = None) -> None:
        """A backend context manager (`owner.attr(...)`): an event on entering it, with its arguments, and one on
        leaving it."""
        orig = getattr(owner, attr)
        name = label or f"{getattr(owner, '__name__', type(owner).__name__)}.{attr}"
        rec = self

        @contextlib.contextmanager
        def ctx(*a, **k):
            if rec._active:
                rec._emit("ctx", name, a=rec._arg(list(a)), k=rec._kw(k), enter=True)
            with orig(*a, **k) as v:
                yield v
            if rec._active:
                rec._emit("ctx", name, enter=False)
        setattr(owner, attr, ctx)
        self._undo.append(lambda: setattr(owner, attr, orig))

    @contextlib.contextmanager
    def step(self, name: str):
        """The events issued inside are a step of an op (`name`, e.g. "attn.gqa/row")."""
        self._steps.append(name)
        try:
            if self._active:
                self._sample_flags()
            yield
        finally:
            self._steps.pop()

    # ------------------------------------------------------------------ the record
    def __enter__(self) -> "Recorder":
        self._active = True
        self._sample_flags()
        self._mode = _Mode(self)
        self._mode.__enter__()
        return self

    def __exit__(self, *exc):
        try:
            self._mode.__exit__(*exc)
        finally:
            self._active = False
            self._keep = []
            while self._undo:
                self._undo.pop()()
        return False

    def outside(self) -> list[dict]:
        """D49: the events that compute a value outside a step."""
        return [e for e in self.events if e["step"] is None and
                (e["kind"] in LAUNCHES or (e["kind"] == "aten" and e["cls"] == "op"))]

    def launches(self) -> list[dict]:
        """The events a device runs: launches, calls and operations (no views, allocations, host reads, flags)."""
        return [e for e in self.events if e["kind"] in LAUNCHES or (e["kind"] == "aten" and e["cls"] in ("op", "stage"))]

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.events, sort_keys=True).encode()).hexdigest()

    def record(self) -> dict:
        return {"events": self.events, "digest": self.digest()}


def compare(a: list[dict], b: list[dict], limit: int = 8) -> list[str]:
    """Where two records differ, event by event (the first `limit` differences); empty when they are equal."""
    out = []
    for i in range(max(len(a), len(b))):
        x = a[i] if i < len(a) else None
        y = b[i] if i < len(b) else None
        if x != y:
            out.append(f"event {i}: {json.dumps(x, sort_keys=True)[:300]} != {json.dumps(y, sort_keys=True)[:300]}")
            if len(out) >= limit:
                break
    if len(a) != len(b):
        out.append(f"{len(a)} events against {len(b)}")
    return out


def default_flags(rec: Recorder) -> None:
    """The shared kernels' globals and torch's matmul flags D46 names (the slab cache, the weight cache, the dense
    split table, TF32), and the attention backend context. A family's own globals are its caller's to add."""
    rec.flag("allow_tf32", lambda: torch.backends.cuda.matmul.allow_tf32)
    rec.flag("cudnn_tf32", lambda: torch.backends.cudnn.allow_tf32)
    rec.flag("bf16_reduced", lambda: torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
    rec.flag("fp16_reduced", lambda: torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)

    def _global(mod: str, name: str, table: bool):
        def read():
            import importlib
            v = getattr(importlib.import_module(mod), name)
            return v if table else ("on" if v is not None else "off")
        return read
    rec.flag("exl3.slab_cache", _global("tools.exl3_linear", "_SLAB_CACHE", False))
    rec.flag("prefill.wf_cache", _global("tools.fn_prefill_kernels", "_WF_CACHE", False))
    rec.flag("dense_split", _global("tools.fn_kernels", "DENSE_SPLIT", True))
    try:
        import torch.nn.attention as _att
        rec.context(_att, "sdpa_kernel", label="sdpa_kernel")
    except (ImportError, AttributeError):
        pass


@contextlib.contextmanager
def shim(name: str = "NVIDIA GB10", cap: tuple = (12, 1)):
    """The CPU form's GPU profile: `tools.gpu.profile(any device)` answers as the box's GPU (default the DGX
    Spark's GB10), so code that asks the profile takes the device's branch. Yields the profile."""
    import tools.gpu as G
    prof = G.profile_for(cap, name)
    orig = G.profile
    G.profile = lambda device=None: prof
    try:
        yield prof
    finally:
        G.profile = orig
