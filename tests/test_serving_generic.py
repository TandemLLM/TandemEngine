"""ENG-599 (WP8b): the generic serving object (engine/methods/serving/) over the made-up family
(tests/families/qline.py: library ops, the CPU's host kernels), on a CPU. Every check is against the bare `Runtime` or
a cold read:

  T1  the loop's verbs: a prompt in chunks, decode steps, a tree with a moved path committed, a chain rolled back, a
      chain landed by `settle` give the bare runtime's logits, picks, final rows and state; a wrong start raises
  T2  the prompt forms: one row at 0 a prompt row, one row past 0 a decode step, `prompt=True` a one-row chunk
  T3  P1 twice: the script's digest equal on two fresh objects, moved by one ulp of a weight every row reads
  T4  pending work: the length counts a pending chain and commits nothing; `trim_pending` inside, at and past it;
      `discard_pending`, `resume_at`, `restart`; parked rows: `settle` flushes once, `discard_pending` and
      `resume_at` drop them, and a parked commit settled is the walked commit's state
  T5  the cold verbs: `cost`, `memory_parts`, `price_class` (no key, one key, two keys), `manifest`, the protocol
  T6  the tiers through the real verbs: tests/test_cache_any_model.py's four scenarios and tests/test_qline.py's three
      with the object in place of their toy (needs Triton: those files import engine.model); after drafted rounds
      with a chain pending, `capture`, `keep_end`, the next turn's disk anchor and the spill equal a cold read
  T7  P6: the cache state's names, order, dtypes and shapes are the description's declarations
  T8  graphs, plumbing only: decode, verify and commit through a stand-in cache with the lane's state; two lanes never
      share a key; `drop_graphs` settles first and empties it
  T9  the pool's ensure: every pass its rows plus 64 first, at least a read floor, at most the window, never inside a
      capture, nothing when committed, again after a trim
  T10 lanes: a side slot shares the runtime and owns its state, graph set and row buffers; two sequences switched after
      every step, a chain pending on one while the other runs, give each its lone bits; `side_slot_bytes`; the side
      slot's drafter takes slot 0's table and corpus and writes the plain greedy text with drafts accepted
  T11 the self-check at every width through `build`; a block kernel wrong at one width fails it there and `serve`
      gives no drafter
  T12 the server's request path: an architecture registered here whose builder is `build.serve`, started through
      `_load` on a CPU, one chat answer of a fixed length (no file under server/ edited)
  T13 the two shared tests the object joins: tests/test_modelspec.py's capabilities rule on its Family record, and
      tests/test_lane_contract.py's `LANES` entry (that file needs Triton)
  T14 the joint pass (ENG-607 round 4 D4b): a family that declares it builds `JointServing` (its side slots too), whose
      protocol offers the joint verbs; at 2, 4 and 8 lanes, rounds of plain steps (one-row blocks), chains with a
      prefix kept and trees with a moved path, some rounds every lane plain (`joint_plain`), some with a second
      group's pass between a group's pass and its commits: every lane's logits, picks, final rows and state equal its
      lone run's (`forward` for a plain step, `forward_tree` for a block) to the bit; one lane is its lone verify; a
      pass past the widest block and lanes of two runtimes are refused (`joint_rounds`, which
      tests/test_lingsante_joint.py runs on LingSante's description); the harness reads each pass's capture by the
      flag and the lane's graph count: a joint pass captures nothing, a group of one lane (its lone verify) is flagged
      exactly when its count moved, and the passes are counted (joint, lone, lone captures); four stand-ins show a
      joint pass flagged, a joint pass counted and a lone pass flagged without a count each raise, and a lone pass
      that captured passes

Run: python tests/test_serving_generic.py
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import torch  # noqa: E402

from engine import cache, disk_cache, spill  # noqa: E402
from engine.methods.manifest import Manifest  # noqa: E402
from engine.methods.passes.runtime import Runtime  # noqa: E402
from engine.methods.serving import build as B  # noqa: E402
from engine.methods.serving import protocol  # noqa: E402
from engine.methods.serving.serving import Serving  # noqa: E402
from engine.models.adapter import Capabilities  # noqa: E402
from families import qline as Q  # noqa: E402
from families.base import one_ulp  # noqa: E402

NS = types.SimpleNamespace
ML = 256
V = Q.CFG.vocab
PROMPT = [5, 9, 31, 17, 22, 3, 40, 41, 12, 7, 53, 24, 30, 48, 60, 11, 2, 77, 90, 15]
PROMPT2 = [8, 14, 63, 27, 1, 99, 45, 33, 70, 6, 19, 58, 81, 4, 37]
CAPS = Capabilities(caches=True, side_slots=True, anchor_grid=Q.CFG.chunk_rows, shadow=False, joint_verify=False,
                    side_lane=False, joint_plain=False, conductor={"notes": False})
CFG = NS(vocab_size=Q.CFG.vocab, hidden_size=Q.CFG.hidden, num_hidden_layers=len(Q.CFG.layers))
_WS: dict = {}
_RT: dict = {}


def _W(perturb: bool = False) -> dict:
    if perturb not in _WS:
        W = Q.weights()
        if perturb:
            one_ulp(W[Q.PERTURB])
        _WS[perturb] = W
    return _WS[perturb]


def _parked(model):
    """The description with its delta-rule layers' commit parked for the next pass (`mix.gdn` commit="parked")."""
    from engine.methods.ops.mix_gdn import MixGDN
    for s in model.sites:
        if isinstance(s.op, MixGDN):
            s.op.commit_kind = "parked"
    return model


def _rt(perturb: bool = False, max_len: int = ML, parked: bool = False, fresh: bool = False):
    key = (perturb, max_len, parked)
    if fresh or key not in _RT:
        m = Q.describe(_W(perturb), max_len)
        rt = Runtime(_parked(m) if parked else m, "cpu", max_len)
        if fresh:
            return rt
        _RT[key] = rt
    return _RT[key]


def manifest() -> Manifest:
    return Manifest(arch="qline", modules=("tests/families/qline.py",))


def family(describe=None, perturb: bool = False, **over) -> B.Family:
    """The made-up family's record: its weights from the suite's generator, its description from qline.py."""
    def load(path, device, log):
        return CFG, _W(perturb), {"total_s": 0.0}

    def desc(cfg, W, device, max_len):
        return (describe or Q.describe)(W, max_len)
    return B.Family(**{"label": "made-up line", "model_id": "qline", "caps": CAPS, "manifest": manifest,
                       "load": load, "describe": desc, **over})


FAMILY = family()


def _srv(rt=None, max_len: int = ML, fam=None, lane=None) -> Serving:
    """The object the family's record builds (`serving_class`: `JointServing` when its capabilities declare the joint
    pass, as a family whose JOINT knob is on)."""
    from engine.methods.serving.serving import serving_class
    fam = FAMILY if fam is None else fam
    return serving_class(fam)(_rt() if rt is None else rt, max_len, fam, CFG, lane)


def _skip(why: str):
    from scriptmode import Skip
    raise Skip(why)


def _triton(what: str) -> None:
    try:
        import triton  # noqa: F401
    except ModuleNotFoundError:
        _skip(f"no Triton: {what} imports engine.model (run it on a host with Triton)")


# ------------------------------------------------------------------ the script, on the object and on the bare runtime
class _OnServing:
    def __init__(self, s):
        self.s = s

    def prompt(self, toks):
        lg = self.s.forward(torch.tensor(toks), start=self.s.kv.length)
        return lg[0, 0].clone(), self.s.hidden_post_norm[0].clone()

    def decode(self, t):
        lg = self.s.forward(torch.tensor([t]), start=self.s.kv.length)
        return lg[0, 0].clone(), self.s.hidden_post_norm[0].clone()

    def tree(self, toks, parents):
        lg = self.s.forward_tree(torch.tensor(toks), parents, start=self.s.kv.length)
        return lg.clone(), self.s.picks.clone(), self.s.hidden_post_norm[0].clone()

    def chain(self, toks):
        lg = self.s.forward_block(torch.tensor(toks), start=self.s.kv.length)
        return lg.clone(), self.s.picks.clone(), self.s.hidden_post_norm[0].clone()

    def commit(self, path):
        self.s.commit_tree(path)

    def keep(self, n):
        self.s.rollback_to(n)

    def land(self):
        self.s.settle()

    def state(self):
        return self.s.cache_state()


class _OnRuntime:
    def __init__(self, rt, cap: int = ML):
        self.rt, self.st, self.pending = rt, rt.new_state(cap), 0

    def prompt(self, toks):
        lg = self.rt.prompt(self.st, toks)
        return lg.view(-1).clone(), self.st.hidden.clone()

    def decode(self, t):
        rb = self.rt.decode(t, self.st)
        self.st.length += 1
        return rb["logits"][0].clone(), rb["hidden"][:1].clone()

    def tree(self, toks, parents):
        rb = self.rt.verify(toks, parents, self.st)
        M = len(toks)
        return rb["logits"][:M].clone(), rb["next"][:M].clone(), rb["hidden"][:M].clone()

    def chain(self, toks):
        self.pending = len(toks)
        return self.tree(toks, list(range(-1, len(toks) - 1)))

    def commit(self, path):
        self.rt.commit(self.st, path)

    def keep(self, n):
        self.rt.commit(self.st, list(range(n)))

    def land(self):
        self.rt.commit(self.st, list(range(self.pending)))

    def state(self):
        return self.st


def _state_rows(st) -> list:
    return [t.clone() for t in st.sections().values()] + [t.narrow(ax, 0, st.length).clone() for _, t, ax in st.views()]


def script(e, prompt=PROMPT, out=None):
    """A prompt in chunks, 6 decode steps, a tree whose kept path moves, a chain rolled back to 2 rows, a chain landed
    by `settle`, a decode step; every logit, pick and final row, then the state. Yields after every step (a lane
    may switch there; it yields with a chain pending twice)."""
    out = [] if out is None else out
    lg, h = e.prompt(list(prompt))
    out += [lg, h]
    yield
    t = int(lg.argmax())
    for _ in range(6):
        lg, h = e.decode(t)
        out += [lg, h]
        t = int(lg.argmax())
        yield
    lg, pk, h = e.tree([t, (t + 1) % V, (t + 3) % V, (t + 5) % V, (t + 7) % V], [-1, 0, 0, 2, 3])
    out += [lg, pk, h]
    yield
    e.commit([0, 2, 3])
    yield
    t = int(lg[3].argmax())
    lg, pk, h = e.chain([t, (t + 2) % V, (t + 4) % V, (t + 6) % V])
    out += [lg, pk, h]
    yield
    e.keep(2)
    yield
    t = int(lg[1].argmax())
    lg, pk, h = e.chain([t, (t + 9) % V, (t + 11) % V])
    out += [lg, pk, h]
    yield
    e.land()
    yield
    lg, h = e.decode(int(lg[2].argmax()))
    out += [lg, h]
    st = e.state()
    out += _state_rows(st) + [torch.tensor(st.length)]
    yield


def run_script(e, prompt=PROMPT) -> list:
    out = []
    for _ in script(e, prompt, out):
        pass
    return out


def digest(rows) -> str:
    h = hashlib.sha256()
    for t in rows:
        t = t.detach().contiguous().reshape(-1)
        h.update(str((t.dtype, t.numel())).encode())
        h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


def _equal(a: list, b: list) -> list:
    bad = [i for i, (x, y) in enumerate(zip(a, b)) if x.dtype != y.dtype or x.shape != y.shape or not torch.equal(x, y)]
    return bad + (["count"] if len(a) != len(b) else [])


# ------------------------------------------------------------------ T1, T2, T3
def test_t1_the_loops_verbs_are_the_runtimes():
    s = _srv()
    got, want = run_script(_OnServing(s)), run_script(_OnRuntime(_rt()))
    assert not _equal(got, want), _equal(got, want)
    assert s.kv.length == int(want[-1]) and s.stats["decode_steps"] == 7 and s.stats["verify_blocks"] == 3
    L = s.kv.length
    for bad in (L - 1, L + 1):
        try:
            s.forward(torch.tensor([3]), start=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"a forward at {bad} with {L} rows held")
    B_ = s.fn.model.block_rows
    assert s.tree_batchable(list(range(B_))) and not s.tree_batchable(list(range(B_ + 1)))
    assert s.precapture(None) is None and s.kv.length == 0 and s.st.length == 0
    return f"{len(got)} tensors equal to the bare runtime's; wrong starts raise; batchable to {B_} rows"


def test_t2_the_prompt_forms():
    s, e = _srv(), _OnRuntime(_rt())
    lg = s.forward(torch.tensor([PROMPT[0]]), start=0)[0, 0].clone()
    assert torch.equal(lg, e.prompt([PROMPT[0]])[0]) and s.stats["prefill_rows"] == 1 and s.stats["decode_steps"] == 0
    lg = s.forward(torch.tensor([PROMPT[1]]), start=1)[0, 0].clone()
    assert torch.equal(lg, e.decode(PROMPT[1])[0]) and s.stats["decode_steps"] == 1
    lg = s.forward(torch.tensor([PROMPT[2]]), start=2, prompt=True)[0, 0].clone()
    assert torch.equal(lg, e.prompt([PROMPT[2]])[0]) and s.stats["prefill_rows"] == 2 and s.stats["decode_steps"] == 1
    assert not _equal(_state_rows(s.st), _state_rows(e.st)) and s.st.length == 3
    return "a row at 0: the prompt pass; at 1: a decode step; prompt=True at 2: a one-row chunk"


def test_t3_p1_twice_equal_and_moved_by_one_ulp():
    a = digest(run_script(_OnServing(_srv(_rt(fresh=True)))))
    b = digest(run_script(_OnServing(_srv(_rt(fresh=True)))))
    c = digest(run_script(_OnServing(_srv(_rt(perturb=True, fresh=True)))))
    assert a == b and a != c, (a, b, c)
    return f"{a[:12]} twice; one ulp of {Q.PERTURB}: {c[:12]}"


# ------------------------------------------------------------------ T4
class _ParkRT:
    """A stand-in parking runtime: the counts are the state's, flush and drop recorded; the rest is the runtime's."""

    def __init__(self, rt):
        self.__dict__["rt"] = rt
        self.__dict__["calls"] = []

    def __getattr__(self, k):
        return getattr(self.rt, k)

    def parked(self, st):
        return st.parked > 0

    def flush(self, st, trace=None):
        self.calls.append("flush")
        st.parked = 0

    def drop_parked(self, st, trace=None):
        self.calls.append("drop")
        st.parked = 0


def _at(s, n=len(PROMPT)):
    s.forward(torch.tensor(PROMPT[:n]), start=0)
    return s


def test_t4_pending_work():
    rt = _rt()
    s = _at(_srv())
    L = s.kv.length
    block = torch.tensor([7, 11, 23, 44])
    s.forward_block(block, start=L)
    before = _state_rows(s.st)
    assert s.kv.length == L + 4 and s.kv.length == L + 4 and s.st.length == L, "the length counts the chain"
    assert not _equal(_state_rows(s.st), before), "a length read commits nothing"
    # inside the chain: the first rows committed, as the bare runtime's commit of them
    assert s.trim_pending(L + 2) and s.kv.length == L + 2 and s._chain is None
    ref = _OnRuntime(rt)
    ref.prompt(PROMPT)
    ref.tree([7, 11, 23, 44], [-1, 0, 1, 2])
    ref.keep(2)
    assert not _equal(_state_rows(s.st), _state_rows(ref.st))
    # at the chain's start: dropped; past its end: refused, nothing changed; no chain: only the length itself
    s2 = _at(_srv())
    s2.forward_block(block, start=L)
    assert not s2.trim_pending(L + 5) and s2._chain == 4 and s2.kv.length == L + 4
    assert s2.trim_pending(L) and s2._chain is None and s2.kv.length == L
    assert s2.trim_pending(L) and not s2.trim_pending(L - 1)
    s2.forward_block(block, start=L)
    assert s2.trim_pending(L + 4) and s2.kv.length == L + 4 and s2.st.length == L + 4
    # discard, then resume where the caller's state is
    s3 = _at(_srv())
    s3.forward_block(block, start=L)
    s3.discard_pending()
    assert s3._chain is None and s3.picks is None and s3.kv.length == L
    s3.resume_at(L - 3)
    assert s3.kv.length == L - 3 == s3.st.length
    s3.restart()
    assert s3.kv.length == 0 and all(not t.any() for t in s3.st.sections().values())
    # parked rows (a stand-in): settle flushes once; discard and resume drop; a length set keeps them
    p = _srv(_ParkRT(rt))
    p.st.parked = 3
    p.settle()
    p.settle()
    assert p.fn.calls == ["flush"], p.fn.calls
    p.st.parked = 2
    p.kv.length = 5
    assert p.fn.calls == ["flush"] and p.st.parked == 2, "a length set keeps the parked rows"
    p.discard_pending()
    p.st.parked = 2
    p.resume_at(4)
    assert p.fn.calls == ["flush", "drop", "drop"] and p.st.parked == 0, p.fn.calls
    # a real parked commit (mix.gdn commit="parked"): settled, it is the walked commit's state
    w, k = _at(_srv()), _at(_srv(_rt(parked=True)))
    assert k.fn.parkers and not w.fn.parkers
    for s_ in (w, k):
        s_.forward_tree(torch.tensor([7, 11, 23, 44, 31]), [-1, 0, 1, 0, 3], start=L)
        s_.commit_tree([0, 3, 4])
    assert k.fn.parked(k.st) and not w.fn.parked(w.st)
    k.settle()
    assert not k.fn.parked(k.st) and not _equal(_state_rows(k.st), _state_rows(w.st))
    nxt = [s_.forward(torch.tensor([19]), start=L + 3)[0, 0].clone() for s_ in (w, k)]
    assert torch.equal(nxt[0], nxt[1])
    k.forward_tree(torch.tensor([3, 4]), [-1, 0], start=L + 4)
    k.commit_tree([0, 1])
    assert k.fn.parked(k.st)
    k.discard_pending()
    assert not k.fn.parked(k.st)
    return "the chain counted, never committed by a read; trims inside, at, past; parked: one flush, two drops, " \
           "a parked commit settled is the walked one's state"


# ------------------------------------------------------------------ T5
class _Classed:
    """A runtime stand-in with other ops' context classes (`classed`)."""

    def __init__(self, rt, ops):
        self.__dict__["rt"] = rt
        self.__dict__["classed"] = ops

    def __getattr__(self, k):
        return getattr(self.rt, k)


def test_t5_the_cold_verbs():
    s = _at(_srv(fam=family(prefill_tok_s=123.0)))
    s.loaded = _W()
    c = s.cost()
    sec = sum(t.numel() * t.element_size() for t in s.st.sections().values())
    row = sum(t.numel() // t.shape[ax] * t.element_size() for _, t, ax in s.st.views())
    assert (c.section_bytes, c.view_bytes_per_token, c.prefill_tok_s) == (sec, row, 123.0) and row > 0 and sec > 0
    assert c.parts == {"recurrent": sec, "conv": 0}
    mp = s.memory_parts()
    packed = sum({t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in _W().values()}.values())
    views = sum(t.numel() * t.element_size() for _, t, _ in s.st.views())
    assert mp["weights"] >= packed and mp["kv_pool"] == views and mp["gdn_state"] == sec and mp["drafter_kv"] == 0, mp
    t = torch.zeros(64)
    assert B.weights_bytes({"a": t, "b": t[:8], "c": [t, (t[3:],)], "d": NS(x=t)}) == 256
    # context classes: the line's one attention layer; no key; one key on several layers; two keys
    att = [op for op in s.fn.model.ops() if hasattr(op, "ctx_class")]
    assert len(att) == 1 and s.price_class(100) == att[0].ctx_class(100, ML)
    assert _srv(_Classed(_rt(), [])).price_class(100) == 0

    def op(key, k):
        return NS(cls_key=key, ctx_class=lambda rows, cap: k * rows)
    assert _srv(_Classed(_rt(), [op("a", 2), op("a", 2)])).price_class(5) == 10
    try:
        _srv(_Classed(_rt(), [op("a", 2), op("b", 3)]))
    except ValueError:
        pass
    else:
        raise AssertionError("two class keys and no price_class: the build must stop")
    two = _srv(_Classed(_rt(), [op("a", 2), op("b", 3)]), fam=family(price_class=lambda n, cap: 7))
    assert two.price_class(5) == 7
    assert s.manifest() == manifest() and s.resident_files() == [] and s.draft_heads() == {}
    assert protocol.check(s) == [], protocol.check(s)
    for name in protocol.ABSENT:
        top = name.split(".")[0]
        if "." not in name:
            assert not hasattr(s, top) and not hasattr(Serving, top), name
    assert not hasattr(s.state, "primed")
    return f"cost {sec} B + {row} B a token; weights {mp['weights']} B; {len(protocol.ABSENT)} names absent"


# ------------------------------------------------------------------ T6
class _TierLine(Serving):
    """The object as the tier scenarios' toy: their two view aliases on the attention layer's keys (as
    tests/test_qline.py's QToy: `va` [heads, rows, dim], `vb` rows first)."""

    def __init__(self, max_len: int = 512, wide: int = 0):
        super().__init__(_rt(max_len=512), max_len, FAMILY, CFG)
        self.va = self.st[f"k.{Q.CFG.layers.index('attn')}"]
        self.vb = self.va.transpose(0, 1)


#: the scenario that swaps the toy's `kv` for a length whose read lands a block: the object's length never lands
#: anything (T4), and its forward keeps its own state's length, so a swapped `kv` would only break that; the same
#: case through the object's own pending chain is test_t6_a_guests_pending_chain_leaves_the_resident_rows
LANDING = "test_a_guest_whose_last_block_lands_late_leaves_the_resident_rows_intact"


def test_t6_the_tier_scenarios_on_the_object():
    _triton("tests/test_cache_any_model.py (through test_forward_tree)")
    import traceback

    import test_cache_any_model as TC
    import test_qline as TQ
    bad, ran = [], 0
    base, qbase = TC.Toy, TQ.QToy
    TC.Toy, TQ.QToy = _TierLine, _TierLine
    try:
        for mod, name in [(TC, n) for n in TQ.UNCHANGED if n != LANDING] + [(TQ, n) for n in (
                "test_the_resident_prefix_resumes", "test_the_disk_tier_after_a_restart", "test_the_session_spill")]:
            try:
                getattr(mod, name)()
                ran += 1
            except Exception:                                        # noqa: BLE001
                bad.append((name, traceback.format_exc(limit=4)))
    finally:
        TC.Toy, TQ.QToy = base, qbase
    assert not bad, "\n".join(f"{n}:\n{t}" for n, t in bad)
    return f"{ran} scenarios on the object"


CH = 16
BIG = 1 << 30


def _tokens(n: int, seed: int) -> list:
    return [(37 * i + 11 * seed + 5) % (V - 1) + 1 for i in range(n)]


def _tier(d):
    from disk_tier_util import waiting
    return waiting(disk_cache.DiskTier(d, chunk=CH, fingerprint="line", settings={"admit_after": 1, "budget_gb": 1},
                                       free_bytes=lambda p: 10 ** 15, head_anchors=2, min_tokens=CH).open())


def _cold(ids):
    ref = _TierLine()
    lg, _, _ = cache.prefill(ref, None, list(ids), "cpu", chunk=CH)
    return ref, lg


def _rounds(eng, n: int, pos: int, t: int) -> tuple:
    """Drafted rounds on `eng` at `pos` from token `t`: a tree whose path moves, a chain kept whole; then a chain left
    pending. The committed tokens, the pending block's, the position after the committed rows."""
    done = []
    for r in range(n):
        lg = eng.forward_tree(torch.tensor([t, (t + 1) % V, (t + 3) % V, (t + 5) % V]), [-1, 0, 0, 2], start=pos)
        eng.commit_tree([0, 2, 3])
        done += [t, (t + 3) % V, (t + 5) % V]
        pos, t = pos + 3, int(lg[3].argmax())
    block = [t, (t + 2) % V, (t + 4) % V, (t + 6) % V]
    eng.forward_block(torch.tensor(block), start=pos)
    return done, block, pos


def _same_rows(eng, ref, n):
    for (_, a, ax), (_, b, _) in zip(eng.cache_state().views(), ref.cache_state().views()):
        assert torch.equal(a.narrow(ax, 0, n), b.narrow(ax, 0, n))


def test_t6_the_tiers_after_drafted_rounds_with_a_chain_pending():
    ids = _tokens(60, 1)
    # capture lands the pending chain: the snapshot is a cold read of every row
    eng = _TierLine()
    lg, _, _ = cache.prefill(eng, None, ids, "cpu", chunk=CH)
    done, block, pos = _rounds(eng, 3, len(ids), int(lg.view(-1).argmax()))
    snap = cache.capture(eng)
    ref, _ = _cold(ids + done + block)
    want = cache.capture(ref)
    assert snap.length == want.length == pos + 4
    assert all(torch.equal(a, b) for a, b in zip(snap.views, want.views))
    assert all(torch.equal(a, b) for a, b in zip(snap.state, want.state))
    # keep_end with the chain pending past the committed tokens: cut back to them, a cold read's state
    d = tempfile.mkdtemp(prefix="line-tiers-")
    try:
        t = _tier(d)
        sp = spill.SessionSpill(os.path.join(d, "sessions"), chunk=CH, fingerprint="line", tier=t,
                                settings={"budget_gb": 1.0, "min_tokens": 64, "drain_min_tokens": CH, "codec": "off"},
                                free_bytes=lambda p: 10 ** 15, floor_bytes=0).open()
        eng, res = _TierLine(), cache.ResidentPrefix(BIG, CH, stash_bytes=BIG, end=True)
        lg, _, _ = cache.prefill(eng, None, ids, "cpu", chunk=CH, resident=res, disk=t)
        done, block, pos = _rounds(eng, 3, len(ids), int(lg.view(-1).argmax()))
        toks = ids + done + block[:2]
        assert eng.kv.length == pos + 4 > len(toks)
        assert res.keep_end(eng, None, toks, len(ids)) == "kept" and eng.kv.length == len(toks)
        ref, _ = _cold(toks)
        _same_rows(eng, ref, len(toks))
        assert all(torch.equal(a, b) for a, b in zip(res._end_bufs, cache.state_clone(ref)))
        # the spill of that conversation, read back in place
        info = sp.save_resident(res, eng, None, "evict")
        assert info is not None, sp.stats
        res.clear()
        for _, v, _ in eng.cache_state().views():
            v.zero_()
        assert sp.restore(res, eng, None, sp.entries[info["eid"]]) is not None, sp.stats
        _same_rows(eng, ref, res.valid)
        # the next turn from the disk tier after a restart: its anchors are a cold read's
        nxt = toks + _tokens(40, 2)
        e2, res2 = _TierLine(), cache.ResidentPrefix(BIG, CH, stash_bytes=BIG)
        cache.prefill(e2, None, nxt, "cpu", chunk=CH, disk=t)
        assert t.flush()
        t.close()
        t2 = _tier(d)
        e3, info = _TierLine(), {}
        lg3, reused, _ = cache.prefill(e3, None, nxt + _tokens(9, 3), "cpu", chunk=CH, disk=t2, info=info)
        assert info.get("kind") == "disk" and reused > len(toks), (info, reused)
        ref3, ref_lg = _cold(nxt + _tokens(9, 3))
        assert torch.equal(lg3, ref_lg) and e3.kv.length == ref3.kv.length
        _same_rows(e3, ref3, e3.kv.length)
        assert all(torch.equal(a, b) for a, b in zip(cache.state_clone(e3), cache.state_clone(ref3)))
        t2.close()
    finally:
        shutil.rmtree(d, ignore_errors=True)
    return f"capture at {pos + 4}, keep_end cut to {len(toks)}, the spill, a disk resume at {reused}: a cold read's"


def test_t6_a_guests_pending_chain_leaves_the_resident_rows():
    """tests/test_cache_any_model.py's late-landing guest through the object's own pending work: a guest's chain
    block whose commit waits when the resident conversation's next turn comes back."""
    eng, res = _TierLine(), cache.ResidentPrefix(BIG, CH, stash_bytes=BIG)
    turn1 = _tokens(100, 3)
    cache.prefill(eng, None, turn1, "cpu", chunk=CH, resident=res)
    guest = _tokens(20, 9)
    lg, _, _ = cache.prefill(eng, None, guest, "cpu", chunk=CH, resident=res)
    assert res._stash is not None, "a guest: the resident's rows were stashed"
    t = int(lg.view(-1).argmax())
    eng.forward_block(torch.tensor([t, (t + 1) % V, (t + 2) % V, (t + 3) % V]), start=20)
    assert eng.kv.length == 24 and eng.st.length == 20
    turn2 = turn1 + _tokens(30, 4)
    lg, reused, _ = cache.prefill(eng, None, turn2, "cpu", chunk=CH, resident=res)
    assert reused == 96, reused
    ref, ref_lg = _cold(turn2)
    assert torch.equal(lg, ref_lg) and eng.kv.length == ref.kv.length == len(turn2)
    _same_rows(eng, ref, len(turn2))
    assert all(torch.equal(a, b) for a, b in zip(cache.state_clone(eng), cache.state_clone(ref)))
    return "the guest's chain pending; turn 2 resumed at 96, equal to a cold run"


# ------------------------------------------------------------------ T7
def test_t7_p6_the_state_is_the_declarations():
    s = _srv()
    decls = s.fn.model.state_decls(ML)
    secs = [(x.name, x.dtype, tuple(x.shape)) for d in decls for x in d.sections]
    views = [(v.name, v.dtype, tuple(v.sized(ML)), v.axis) for d in decls for v in d.views]
    got_s = [(n, t.dtype, tuple(t.shape)) for n, t in s.cache_state().sections().items()]
    got_v = [(n, t.dtype, tuple(t.shape), ax) for n, t, ax in s.cache_state().views()]
    assert got_s == secs and got_v == views, (got_s, secs, got_v, views)
    return f"{len(secs)} sections, {len(views)} views in the declared order"


# ------------------------------------------------------------------ T8
class _Graph:
    def pool(self):
        return (0, id(self))


class _Cache:
    """A stand-in graph cache: `run` calls the pass (no capture on a CPU) and records its key and states."""

    def __init__(self):
        self.graphs, self.captures, self.seen = {}, 0, []

    def run(self, k, fn, states=()):
        if k not in self.graphs:
            self.graphs[k] = _Graph()
            self.captures += 1
        self.seen.append((k, tuple(id(s) for s in states)))
        fn()

    def drop(self):
        n = len(self.graphs)
        self.graphs.clear()
        return n


def test_t8_graphs_plumbing():
    rt = _rt(fresh=True)
    rt.commit_graph = True                  # the stand-in calls the pass: the plumbing of a capturable commit
    s0 = _at(_srv(rt))
    s1, _ = s0.side_slot(ML)
    _at(s1, 12)
    s0.gc, s1.gc = _Cache(), _Cache()
    L0, L1 = s0.kv.length, s1.kv.length
    s0.forward(torch.tensor([4]), start=L0)
    assert s0.plain_captured and s0.gc.seen[-1][1] == (id(s0.st),) and s0.gc.seen[-1][0][1] == "row"
    s0.forward(torch.tensor([5]), start=L0 + 1)
    assert not s0.plain_captured, "the same class and form: replayed"
    lg = s0.forward_tree(torch.tensor([6, 7, 8]), [-1, 0, 0], start=L0 + 2)
    assert s0.captured and s0.gc.seen[-1][0][1] == "block"
    s0.commit_tree([0, 2])
    assert s0.gc.seen[-1][0][0] == "commit" and s0.gc.seen[-1][1] == (id(s0.st),), s0.gc.seen[-1]
    s0.forward_tree(torch.tensor([6, 7, 8]), [-1, 0, 0], start=L0 + 4)
    assert not s0.captured
    s0.commit_tree([0])
    s1.forward_tree(torch.tensor([6, 7, 8]), [-1, 0, 0], start=L1)
    s1.commit_tree([0, 2])
    assert all(k[0] != "commit" for k, _ in s1.gc.seen), "a lane's keyed commit runs eagerly (Runtime.commit)"
    assert all(st == (id(s1.st),) for _, st in s1.gc.seen)
    assert not set(s0.gc.graphs) & set(s1.gc.graphs), "two lanes share no graph"
    n = s0.graph_count()
    assert n == len(s0.gc.graphs) and len(s0.graph_pools()) == n and s0.precapture(None) == n
    _at(s0)
    s0.forward_block(torch.tensor([6, 7, 8]), start=s0.kv.length)
    L = s0.st.length
    assert s0.drop_graphs() == n + 1 and s0.st.length == L + 3 and s0._chain is None and not s0.gc.graphs
    assert s0.graph_count() == 0 and lg.shape == (3, V)
    g = _srv()
    assert g.gc is None and g.graph_count() == 0 and g.drop_graphs() == 0 and g.precapture(None) is None
    return f"decode, verify and commit through the cache with the lane's state; {n} graphs dropped after a settle"


# ------------------------------------------------------------------ T9
class _Pages:
    """A paged set's bookkeeping (tests/test_lane_contract.py's): committed rows, margin, place, what was asked."""

    def __init__(self, have: int = 0, margin: int = 8, dev: bool = False):
        self.rows, self._m, self._dev, self.asked = have, margin, dev, []

    def margin(self) -> int:
        return self._m

    def on_device(self) -> bool:
        return self._dev

    def ensure(self, rows: int) -> None:
        self.asked.append(int(rows))
        self.rows = int(rows) + self._m

    def trim(self, rows: int) -> None:
        self.rows = int(rows)


class _Floored:
    """A runtime stand-in whose model has one more op, reading `floor` rows past the length."""

    def __init__(self, rt, floor):
        self.__dict__["rt"] = rt
        m = rt.model
        self.__dict__["model"] = NS(ops=lambda: m.ops() + [NS(read_floor=lambda: floor)], block_rows=m.block_rows,
                                    hidden=m.hidden, vocab=m.vocab, dtype=m.dtype, chunk_rows=m.chunk_rows,
                                    scratch=m.scratch, state_decls=m.state_decls)

    def __getattr__(self, k):
        return getattr(self.rt, k)


def test_t9_the_pools_ensure():
    s = _srv()
    s.st.pages = p = _Pages()
    s.forward(torch.tensor(PROMPT), start=0)
    assert p.asked == [20 + 64], p.asked
    s.forward(torch.tensor([3]), start=20)
    assert p.asked == [84, 85], p.asked
    s.kv.ensure(21)
    assert p.asked == [84, 85], "committed with the margin: nothing asked"
    s.forward_tree(torch.tensor([3, 4, 5, 6, 7]), [-1, 0, 1, 2, 3], start=21)
    assert p.asked == [84, 85, 21 + 5 + 64], p.asked
    s.kv.ensure(300)
    assert p.asked[-1] == ML, "capped at the window"
    p.trim(0)
    s.commit_tree([0])
    s.forward(torch.tensor([9]), start=22)
    assert p.asked[-1] == 22 + 1 + 64, "after a trim the next pass asks again"
    f = _srv(_Floored(_rt(), 200))
    f.st.pages = q = _Pages()
    f.forward(torch.tensor(PROMPT[:4]), start=0)
    assert q.asked == [200], q.asked
    c = _srv()
    c.st.pages = r = _Pages(dev=True)
    real = torch.cuda.is_current_stream_capturing
    torch.cuda.is_current_stream_capturing = lambda: True
    try:
        c.kv.ensure(10)
    finally:
        torch.cuda.is_current_stream_capturing = real
    assert r.asked == [], "inside a capture: its caller committed the rows"
    return "rows + 64 before each pass, the floor 200, the window 256, nothing in a capture, again after a trim"


# ------------------------------------------------------------------ T10
def _greedy(s, prompt, n) -> list:
    lg = s.forward(torch.tensor(prompt), start=0)
    out = [int(lg[0, 0].argmax())]
    while len(out) < n:
        lg = s.forward(torch.tensor([out[-1]]), start=s.kv.length)
        out.append(int(lg[0, 0].argmax()))
    return out


def _walk(tree, picks):
    """The greedy acceptance down a draft tree: the rows whose token is their parent's pick, and the new tokens."""
    path, node = [0], 0
    while True:
        nxt = [c for c in range(len(tree.tokens)) if tree.parents[c] == node and tree.tokens[c] == picks[node]]
        if not nxt:
            return path, [int(tree.tokens[i]) for i in path[1:]] + [int(picks[node])]
        node = nxt[0]
        path.append(node)


def _drafted(s, d, prompt, n) -> tuple:
    """The server's round on one lane: the drafter's tree verified, its greedy path committed, the drafter synced."""
    s.reset()
    d.reset()
    d.prime(list(prompt))
    lg = s.forward(torch.tensor(prompt), start=0)
    d.sync(list(prompt), s.hidden_post_norm[0], 0)
    pos, tok = len(prompt), int(lg[0, 0].argmax())
    out, ctx, acc = [tok], list(prompt) + [tok], 0
    d.observe([tok])
    while len(out) < n:
        tree = d.propose_tree(ctx, min(8, n - len(out)))
        if tree is None or tree.n_draft == 0:
            lg = s.forward(torch.tensor([tok]), start=pos)
            d.sync([tok], s.hidden_post_norm[0], pos)
            pos, tok = pos + 1, int(lg[0, 0].argmax())
            out.append(tok)
            ctx.append(tok)
            d.observe([tok])
            continue
        s.forward_tree(torch.tensor(tree.tokens), tree.parents, start=pos)
        path, new = _walk(tree, s.picks.tolist())
        s.commit_tree(path)
        d.sync([int(tree.tokens[i]) for i in path], s.hidden_post_norm[0, torch.tensor(path)], pos)
        pos += len(path)
        acc += len(path) - 1
        out += new
        ctx += new
        d.observe(new)
        tok = out[-1]
    return out[:n], acc


def test_t10_lanes():
    from tools.build_corpus import build_suffix_array
    import numpy as np
    from engine.drafters.ngram import CorpusSuffixStore
    rt = _rt()
    s0 = _srv()
    s1, d1 = s0.side_slot(128)
    assert d1 is None and s1.fn is s0.fn and s1.st is not s0.st and s1.graph_set is not s0.graph_set
    assert s1.lane is not None and s1.max_len == 128 and s1.st.cap == 128 and s1.family is s0.family
    # two sequences switched after every step, a chain pending on one while the other runs
    a, b = [], []
    live = [script(_OnServing(s0), PROMPT, a), script(_OnServing(s1), PROMPT2, b)]
    while live:
        for g in list(live):
            try:
                next(g)
            except StopIteration:
                live.remove(g)
    assert not _equal(a, run_script(_OnServing(_srv()), PROMPT)), "slot 0 against its lone run"
    assert not _equal(b, run_script(_OnServing(_srv()), PROMPT2)), "the side slot against its lone run"
    assert (s1.lane, 5) in rt._rb and 5 in rt._rb, "each lane stages into its own row buffers"
    # its bytes
    c = s0.cost()
    const = s0.lane_bytes() + FAMILY.lane_graph_bytes
    assert s0.side_slot_bytes(128, True) == (0, c.section_bytes + const)
    assert s0.side_slot_bytes(128, False) == (c.view_bytes_per_token, c.section_bytes + const) and const > 0
    # the side slot's drafter: slot 0's table, step and corpus; the plain greedy text with drafts accepted
    plain = _greedy(_srv(), PROMPT, 40)
    toks = np.array(PROMPT + plain, dtype=np.int32)
    d0 = B.lookup_drafter(s0, FAMILY, "/nonexistent", None, log=lambda *a: None)
    d0.ngram.corpus = CorpusSuffixStore(toks, build_suffix_array(toks, 8), max_order=8)
    e2, d2 = s0.side_slot(ML, d0)
    assert d2.s is e2 and d2.ngram.corpus is d0.ngram.corpus and d2.cut is not d0.cut
    assert d2.cut.prices.table == d0.cut.prices.table and d2.cut.prices.step == d0.cut.prices.step
    assert d2.cut.siblings is False and d2.ngram.min_order == d0.ngram.min_order
    sync = torch.cuda.synchronize
    torch.cuda.synchronize = lambda *a: None
    try:
        got, acc = _drafted(e2, d2, PROMPT, 40)
    finally:
        torch.cuda.synchronize = sync
    assert got == plain and acc > 0, (got, plain, acc)
    return f"turns of two lanes at their lone bits; const {const} B; the side slot's drafter: 40 tokens, {acc} drafted"


# ------------------------------------------------------------------ T11
def _bad_at(width: int):
    """The line's description with its attention rows kernel wrong in the last row of a `width`-row block."""
    def describe(W, max_len):
        m = Q.describe(W, max_len)

        def rows(q, *a, **k):
            out = Q.GROUP.rows(q, *a, **k)
            if q.shape[0] == width:
                out[-1] += 1.0
            return out
        for s in m.sites:
            if hasattr(s.op, "G"):
                s.op.G = NS(**{**vars(Q.GROUP), "rows": rows})
        return m
    return describe


class _Ctx:
    def __init__(self):
        self.lines, self.marks = [], []

    def keys(self, path, weights):
        pass

    def mark(self, stage):
        self.marks.append(stage)

    def log(self, line):
        self.lines.append(line)


def _args(d, drafter="lookup"):
    return NS(model=d, max_len=ML, drafter=drafter, corpus=None, k=0, store_entry_gb=B.SERVER_STORE_ENTRY_GB)


def test_t11_the_self_check_at_every_width():
    srv, info = B.build(FAMILY, "/nonexistent", ML, log=None)
    res = info["self_check"]
    Bw = srv.fn.model.block_rows
    assert res["ok"], res
    assert sorted(w for c, w in res["cases"] if c == "chain") == list(range(2, Bw + 1))
    assert {c for c, _ in res["cases"]} == {"chain", "tree", "lanes", "image"} and srv.kv.length == 0
    bad, binfo = B.build(family(describe=_bad_at(7)), "/nonexistent", ML, log=None)
    assert not binfo["self_check"]["ok"] and binfo["self_check"]["first_diff"] == ("chain", 7, 6), binfo["self_check"]
    d = tempfile.mkdtemp(prefix="line-serve-")
    try:
        ctx = _Ctx()
        a = _args(d)
        m = B.serve(a, ctx, family(describe=_bad_at(7), tokenizer=lambda p: LineTok(), store_entry_gb=0.25))
        assert m["drafter"] is None and any("self-check FAILED" in x for x in ctx.lines), ctx.lines
        assert a.store_entry_gb == 0.25 and ctx.marks == ["weights", "engine", "drafters"]
        ctx, a = _Ctx(), _args(d)
        m = B.serve(a, ctx, family(tokenizer=lambda p: LineTok()))
        assert m["drafter"] is not None and a.k == m["drafter"].cut.max_rows - 1 and m["serving"]["tree"]
        assert a.store_entry_gb == B.SERVER_STORE_ENTRY_GB and m["engine"].kv.length == 0
    finally:
        shutil.rmtree(d, ignore_errors=True)
    return f"{len(res['cases'])} cases ok; wrong at width 7: first difference {binfo['self_check']['first_diff']}, " \
           "no drafter"


def test_t11_the_build_refuses_what_the_object_does_not_hold():
    """D55: a declared capability the runtime or the registry contradicts stops the start, naming it."""
    import dataclasses
    rt = _rt()
    cases = {"joint_plain": dict(joint_verify=False, joint_plain=True),
             "side_lane": dict(side_lane=True), "reread_end": dict(reread_end=True),
             "anchor_grid": dict(anchor_grid=Q.CFG.chunk_rows * 2)}
    for word, kw in cases.items():
        try:
            B.check_caps(family(caps=dataclasses.replace(CAPS, **kw)), rt)
        except ValueError as e:
            assert word in str(e), (word, e)
        else:
            raise AssertionError(f"{word}: accepted")
    B.check_caps(FAMILY, rt)
    B.check_caps(family(caps=dataclasses.replace(CAPS, prompt_rows=True, reread_end=True)), rt)
    B.check_caps(family(caps=dataclasses.replace(CAPS, joint_verify=True, joint_plain=True)), rt)    # D4b
    try:
        B.check_caps(FAMILY, rt, arch_side_slots=False)
    except ValueError as e:
        assert "side_slots" in str(e)
    else:
        raise AssertionError("a registry spec without side slots: accepted")
    try:
        B.build(family(caps=dataclasses.replace(CAPS, joint_verify=False, joint_plain=True)), "/nonexistent", ML,
                check=False, log=None)
    except ValueError as e:
        assert "joint_plain" in str(e)
    else:
        raise AssertionError("build accepted joint_plain without joint_verify")
    try:
        B.build(family(load=lambda path, device, log: (NS(vocab_size=V), _W(), {})), "/nonexistent", ML, check=False)
    except ValueError as e:
        assert "hidden_size" in str(e) and "num_hidden_layers" in str(e), e
    else:
        raise AssertionError("a config without the fields the server reads: accepted")

    class Joint(Serving):
        def forward_tree_multi(self, items):
            return []
    real = sys.modules["engine.methods.serving.serving"].Serving
    sys.modules["engine.methods.serving.serving"].Serving = Joint
    try:
        # a record without the joint pass (whatever the family's knob): `Serving`, here the stand-in
        B.build(family(caps=dataclasses.replace(CAPS, joint_verify=False, joint_plain=False)), "/nonexistent", ML,
                check=False, log=None)
    except ValueError as e:
        assert "present: forward_tree_multi" in str(e), e
    else:
        raise AssertionError("a serving object with an absent verb: accepted")
    finally:
        sys.modules["engine.methods.serving.serving"].Serving = real
    return f"{len(cases) + 1} capabilities refused, a config without the server's fields, an absent verb present"


# ------------------------------------------------------------------ T12
class LineTok:
    """tests/test_end_anchor.py's ChatTok over tests/test_app_loop.py's FakeTok (those files import engine.model):
    a template whose ids are the content's characters, a marker a role; text otherwise one id a character."""

    unk_token_id = -1
    eos_token_id = None
    BASE = 0x100

    def convert_tokens_to_ids(self, text):
        return -1

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        ids = [1 + (ord(c) % 50) for c in text]
        if return_tensors == "pt":
            ids = torch.tensor([ids])
        return type("R", (), {"input_ids": ids, "__getitem__": lambda self, k: getattr(self, k)})()

    def decode(self, seq, skip_special_tokens=True):
        return "".join(chr(self.BASE + int(t)) for t in seq)

    def apply_chat_template(self, messages, add_generation_prompt=True, **kw):
        ids = []
        for m in messages:
            ids += [1 if m["role"] == "user" else 2] + [ord(c) - self.BASE for c in m["content"]] + [4]
        ids += [2] if add_generation_prompt else []
        if kw.get("tokenize") is False:
            return self.decode(ids)
        return {"input_ids": torch.tensor([ids])}


class Req:
    """tests/test_app_loop.py's handler without a socket (that file imports engine.model)."""

    def __init__(self, path, body):
        import io

        from server import app
        raw = json.dumps(body).encode()
        h = app.Handler.__new__(app.Handler)
        h.rfile, h.wfile = io.BytesIO(raw), io.BytesIO()
        h.headers = {"Content-Length": str(len(raw))}
        h.path, h.command, h.request_version = path, "POST", "HTTP/1.1"
        h.requestline, h.client_address = "POST " + path, ("127.0.0.1", 0)
        h.close_connection = True
        self.h = h

    def response(self):
        self.h.do_POST()
        head, _, body = self.h.wfile.getvalue().partition(b"\r\n\r\n")
        return head.decode(), body.decode()


#: the capabilities T12 serves with (the declared ones need the caches' loader, which imports engine.model)
_T12 = {"caps": CAPS}


def serve_line(a, ctx):
    """The test architecture's builder: the generic one over the made-up family."""
    return B.serve(a, ctx, family(tokenizer=lambda p: LineTok(), caps=_T12["caps"]))


def _start_and_answer(caps) -> dict:
    from engine import models
    from engine.models.adapter import ServeSpec
    from server import app
    import importlib
    d = tempfile.mkdtemp(prefix="line-arch-")
    saved = dict(app.STATE)
    # the registry resolves the builder in this file imported as a module (in script mode another copy)
    _T12["caps"] = importlib.import_module("test_serving_generic")._T12["caps"] = caps
    models.register(models.Arch(name="madeupline", architectures=("MadeUpLineForCausalLM",),
                                model_types=("madeupline",), config="test_serving_generic:serve_line",
                                engine="test_serving_generic:serve_line", serve="test_serving_generic:serve_line",
                                spec=ServeSpec(side_slots=True)))
    try:
        json.dump({"architectures": ["MadeUpLineForCausalLM"], "model_type": "madeupline"},
                  open(os.path.join(d, "config.json"), "w"))
        app._load(app.parser().parse_args(["--model", d, "--max-len", str(ML), "--drafter", "none",
                                           "--prompt-token-cache", "0"]))
        eng = app.STATE["engine"]
        assert isinstance(eng, Serving) and app.STATE["device"] == "cpu" and eng.kv.length == 0
        assert app.STATE["weights_info"]["weights"] == d
        body = {"messages": [{"role": "user", "content": "".join(chr(0x100 + i) for i in range(5, 40))}],
                "max_tokens": 12, "stream": False, "chat_template_kwargs": {"enable_thinking": False}}
        head, raw = Req("/v1/chat/completions", body).response()
        assert head.startswith("HTTP/1.1 200"), (head, raw[:300])
        r = json.loads(raw)
        assert r["usage"]["completion_tokens"] == 12 and r["choices"][0]["message"]["content"], r
        return {"caches": bool(app.STATE.get("prefix_cache")), "tokens": r["usage"]["completion_tokens"]}
    finally:
        models.REGISTRY.pop("madeupline", None)
        app.STATE.clear()
        app.STATE.update(saved)
        shutil.rmtree(d, ignore_errors=True)


def test_t12_the_request_path_without_caches():
    import dataclasses
    _triton("the server's request path (server/app.py `_generate_stream`)")
    got = _start_and_answer(dataclasses.replace(CAPS, caches=False))
    assert got == {"caches": False, "tokens": 12}, got
    return "registered here, started through _load on CPU (caches off), 12 tokens through /v1/chat/completions"


def test_t12_the_request_path_with_the_declared_capabilities():
    _triton("the server's cache loader (server/app.py `_load` imports engine.model with caches on)")
    got = _start_and_answer(CAPS)
    assert got["tokens"] == 12, got
    return f"the declared capabilities through _load on CPU: {got}"


# ------------------------------------------------------------------ T13
def test_t13_the_modelspec_rule_reads_the_family_record():
    """tests/test_modelspec.py's spec-and-engine rule, on a registered entry whose serve module holds a Family record
    (this file); the registered families are that file's own run."""
    import importlib

    from engine import models
    from engine.models.adapter import ServeSpec
    TM = importlib.import_module("test_modelspec")
    keep = dict(models.REGISTRY)
    try:
        models.REGISTRY.clear()
        models.REGISTRY["madeupline"] = models.Arch(
            name="madeupline", architectures=("MadeUpLineForCausalLM",), model_types=("madeupline",),
            config="test_serving_generic:serve_line", engine="test_serving_generic:serve_line",
            serve="test_serving_generic:serve_line", spec=ServeSpec(side_slots=True))
        seen = TM.test_the_spec_says_what_the_engine_builds()
        models.REGISTRY["madeupline"] = dataclasses_replace(models.REGISTRY["madeupline"],
                                                            spec=ServeSpec(side_slots=False))
        try:
            TM.test_the_spec_says_what_the_engine_builds()
        except AssertionError:
            pass
        else:
            raise AssertionError("a spec that says no side slots against a record that builds them must fail")
    finally:
        models.REGISTRY.clear()
        models.REGISTRY.update(keep)
    assert seen == {"madeupline": True}, seen
    return f"{seen}; a spec that disagrees fails"


def dataclasses_replace(obj, **kw):
    import dataclasses
    return dataclasses.replace(obj, **kw)


def test_t13_the_lane_contract_through_its_generic_entry():
    _triton("tests/test_lane_contract.py (through test_forward_tree)")
    import test_lane_contract as TL
    assert "generic" in TL.LANES
    out = [TL.test_contract_a_side_slot_shares_the_engine_and_owns_its_state(),
           TL.test_contract_a_joint_family_has_its_pass(),
           TL.test_contract_a_round_of_two_lanes_is_each_lanes_lone_verify()]
    return "; ".join(str(x) for x in out)


# ------------------------------------------------------------------ T14
JOINT_CAPS = dataclasses_replace(CAPS, joint_verify=True, joint_plain=True)


def _lane_rounds(k: int, rounds: int, cap: int, vocab: int, seed: int = 0) -> list:
    """Lane k's blocks, fixed in advance (a joint run and the lone run take the same ones): (kind, tokens, parents,
    path) a round, each block at most `cap` rows. Kinds by (k + r): a plain step, a chain with a prefix kept, a tree
    with a moved path (4 rows, when `cap` holds it), a chain kept whole; every third round every lane plain."""
    g = torch.Generator().manual_seed(9100 + 31 * seed + k)
    out = []
    for r in range(rounds):
        kind = "plain" if r % 3 == 2 else ("plain", "chain", "tree", "whole")[(k + r) % 4]
        if kind == "tree" and cap < 4:
            kind = "chain"
        if kind != "plain" and cap < 2:
            kind = "plain"
        if kind == "plain":
            n, parents = 1, [-1]
        elif kind == "tree":
            n, parents = 4, [-1, 0, 0, 2]
        else:
            n = min(cap, 2 + (k + r) % 3)
            parents = list(range(-1, n - 1))
        toks = torch.randint(0, vocab, (n,), generator=g).tolist()
        path = {"plain": [0], "tree": [0, 2, 3], "whole": list(range(n))}.get(kind, list(range(1 + r % n)))
        out.append((kind, toks, parents, path))
    return out


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.detach().contiguous().view(torch.uint8) if t.is_floating_point() else t.detach()


def joint_rounds(lanes: list, lone, prompts: list, rounds: int = 6, seed: int = 0, deltas=None) -> dict:
    """`lanes` (JointServing objects of one runtime, each at length 0) through `prompts` (one each) and `rounds` joint
    rounds of `_lane_rounds`' blocks: odd rounds as two groups (the second group's pass runs between the first's pass
    and its commits, as the slot loop's groups of one round do), even ones as one pass, each committed by
    `commit_tree_multi`. `lone()`: a fresh object at length 0 on the same runtime, each lane's lone run in turn
    (`forward` for a plain step, `forward_tree` + `commit_tree` for a block). Every logit, pick and final row and the
    state rows at the end (each side settled: parked rows walked in) compared as bits; raises AssertionError at the
    first difference. `deltas`: each lane's `pos_delta` (the rows after an image) from its prompt on, the same on its
    lone run.

    Each pass's capture is read from the lane's graph count before and after it (before its commits, which capture
    too): a pass of two or more lanes is eager, so its flag is False and its count unmoved; a group of one lane is
    that lane's lone `forward_tree`, graphs and all, so its flag is True exactly when its count moved (a first use
    captures on a device; on a host there is no graph). -> counts, with `joint_passes` (groups of two or more lanes),
    `lone_passes` (groups of one) and `lone_captures` (lone passes whose count moved)."""
    from engine.methods.serving.serving import JointServing
    n = len(lanes)
    cap = lanes[0].fn.model.block_rows // n
    V_ = lanes[0].fn.model.vocab
    plans = [_lane_rounds(k, rounds, cap, V_, seed) for k in range(n)]
    deltas = [0] * n if deltas is None else list(deltas)
    got: list = [[] for _ in range(n)]
    for k, (s, pr) in enumerate(zip(lanes, prompts)):
        s.pos_delta = deltas[k]
        got[k].append(s.forward(torch.tensor(pr), start=0)[0, 0].clone())
    plain_all = joint_passes = lone_passes = lone_captures = 0
    for r in range(rounds):
        groups = [list(range(n))] if r % 2 == 0 or n < 2 else [list(range(n // 2)), list(range(n // 2, n))]
        if all(plans[k][r][0] == "plain" for k in range(n)):
            plain_all += 1
        done = []
        for grp in groups:
            items = [(lanes[k], torch.tensor(plans[k][r][1]), plans[k][r][2], lanes[k].kv.length) for k in grp]
            c0 = [lanes[k]._captures() for k in grp]
            outs = JointServing.forward_tree_multi(items)
            moved = [lanes[k]._captures() - c for k, c in zip(grp, c0)]
            for k, lg, m in zip(grp, outs, moved):
                at = f"lane {k} of {n}, round {r}"
                assert lg.shape == (len(plans[k][r][1]), V_), f"{at}: logits {tuple(lg.shape)}"
                flag = lanes[k].captured
                if len(grp) == 1:
                    assert flag is (m != 0), f"{at}: a lone pass left captured={flag} with its capture count moved {m}"
                else:
                    assert flag is False and m == 0, \
                        f"{at}: a joint pass of {len(grp)} lanes captured (flag {flag}, capture count moved {m})"
            if len(grp) == 1:
                lone_passes += 1
                lone_captures += int(moved[0] != 0)
            else:
                joint_passes += 1
            done.append((grp, outs))
        for grp, outs in done:
            # read after every group's pass: a lane's rows are in its own buffers
            for k, lg in zip(grp, outs):
                s = lanes[k]
                got[k] += [lg.clone(), s.hidden_post_norm[0].clone()] + \
                    ([] if plans[k][r][0] == "plain" else [s.picks.clone()])
            JointServing.commit_tree_multi([(lanes[k], plans[k][r][3]) for k in grp])
    parked = 0
    for k, s in enumerate(lanes):
        parked += int(s.fn.parked(s.st))
        s.settle()                  # a parked commit's rows walked in: the state a decode step leaves
        got[k] += _state_rows(s.st) + [torch.tensor(s.st.length)]
    rows = 0
    for k in range(n):
        e = lone()
        e.pos_delta = deltas[k]
        want = [e.forward(torch.tensor(prompts[k]), start=0)[0, 0].clone()]
        where = ["the prompt"]
        for r, (kind, toks, parents, path) in enumerate(plans[k]):
            if kind == "plain":
                lg = e.forward(torch.tensor(toks), start=e.kv.length)
                want += [lg[0].clone(), e.hidden_post_norm[0].clone()]
            else:
                lg = e.forward_tree(torch.tensor(toks), parents, start=e.kv.length)
                want += [lg.clone(), e.hidden_post_norm[0].clone(), e.picks.clone()]
            where += [f"round {r}"] * (len(want) - len(where))
            if kind != "plain":
                e.commit_tree(path)
        e.settle()
        want += _state_rows(e.st) + [torch.tensor(e.st.length)]
        where += ["the state at the end"] * (len(want) - len(where))
        assert len(got[k]) == len(want), \
            f"lane {k} of {n}, at the end: {len(got[k])} tensors against the lone run's {len(want)}"
        for i, (a, b) in enumerate(zip(got[k], want)):
            assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(_bits(a), _bits(b)), \
                f"lane {k} of {n}: tensor {i} differs from its lone run ({where[i]})"
        rows += sum(len(p[1]) for p in plans[k])
    return {"lanes": n, "rounds": rounds, "rows": rows, "all_plain_rounds": plain_all, "cap": cap,
            "parked_at_end": parked, "joint_passes": joint_passes, "lone_passes": lone_passes,
            "lone_captures": lone_captures}


def _joint_lanes(n: int, max_len: int = ML, rt=None):
    from engine.methods.serving.serving import serving_class
    fam = family(caps=JOINT_CAPS)
    s0 = serving_class(fam)(_rt() if rt is None else rt, max_len, fam, CFG)
    return [s0] + [s0.side_slot(max_len)[0] for _ in range(n - 1)]


def test_t14_the_joint_pass():
    from engine.methods.serving.serving import JointServing, serving_class
    fam = family(caps=JOINT_CAPS)
    srv, _ = B.build(fam, "/nonexistent", ML, check=False, log=None)
    assert type(srv) is JointServing and not protocol.check(srv) and type(srv.side_slot(64)[0]) is JointServing
    assert serving_class(FAMILY) is Serving and protocol.check(_srv()) == []
    assert srv.joint_policy() == {"max_rows": srv.fn.model.block_rows}
    bad = protocol.check(type("Half", (Serving,), {})(_rt(), ML, fam, CFG))
    assert bad == ["missing: forward_tree_multi", "missing: commit_tree_multi", "missing: joint_policy"], bad
    out = []
    prompts = [PROMPT, PROMPT2, PROMPT[:9], PROMPT2[3:], PROMPT[4:17], PROMPT2[:6], PROMPT[1:], PROMPT2[2:12]]
    for n in (2, 4, 8):
        res = joint_rounds(_joint_lanes(n), lambda: _srv(), prompts[:n], rounds=6, deltas=[0, 3] * (n // 2))
        assert res["all_plain_rounds"] == 2, res
        # even rounds one pass, odd rounds two groups of n // 2 lanes: at 2 lanes each group is one lane
        want = (6, 3) if n == 2 else (0, 9)
        assert (res["lone_passes"], res["joint_passes"]) == want and res["lone_captures"] == 0, (n, res)
        out.append(f"{n} lanes {res['rows']} rows, {res['joint_passes']} joint and {res['lone_passes']} lone passes")
    # one lane: its lone verify (with its graphs); a pass past the widest block, two runtimes: refused
    a, b = _joint_lanes(2)
    for s in (a, b):
        s.forward(torch.tensor(PROMPT), start=0)
    lone = _srv()
    lone.forward(torch.tensor(PROMPT), start=0)
    lg = JointServing.forward_tree_multi([(a, torch.tensor([3, 4, 5]), [-1, 0, 1], a.kv.length)])[0]
    assert torch.equal(lg, lone.forward_tree(torch.tensor([3, 4, 5]), [-1, 0, 1], start=lone.kv.length))
    Bw = a.fn.model.block_rows
    for items, word in (([(a, torch.tensor([1] * Bw), list(range(-1, Bw - 1)), a.kv.length),
                          (b, torch.tensor([2]), [-1], b.kv.length)], "at most"),
                        ([(a, torch.tensor([1]), [-1], a.kv.length),
                          (_joint_lanes(1, rt=_rt(fresh=True))[0], torch.tensor([2]), [-1], 0)], "one runtime")):
        try:
            JointServing.forward_tree_multi(items)
        except ValueError as e:
            assert word in str(e), (word, e)
        else:
            raise AssertionError(f"accepted: {word}")
    return "; ".join(out) + "; each lane its lone run's bits; one lane its lone verify; too wide, two runtimes refused"


def _harness_with(n: int, after) -> dict:
    """`joint_rounds` at `n` lanes with `JointServing.forward_tree_multi` wrapped: `after(items, count)` runs after
    each pass (it may set a lane's flag or move its count through `count[id(lane)]`), the original put back in a
    `finally`. A lane's capture count is read from `count` (the host has no graph to count)."""
    from engine.methods.serving.serving import JointServing
    lanes = _joint_lanes(n)
    count = {id(s): 0 for s in lanes}
    for s in lanes:
        s._captures = (lambda i=id(s): count[i])
    orig = JointServing.__dict__["forward_tree_multi"]

    def wrapped(items):
        outs = orig.__func__(items)
        after(items, count)
        return outs
    prompts = [PROMPT, PROMPT2, PROMPT[:9], PROMPT2[3:]]
    JointServing.forward_tree_multi = staticmethod(wrapped)
    try:
        return joint_rounds(lanes, lambda: _srv(), prompts[:n], rounds=6, deltas=[0, 3] * (n // 2))
    finally:
        JointServing.forward_tree_multi = orig
        for s in lanes:
            del s._captures


def test_t14_the_harness_reads_the_capture():
    from engine.methods.serving.serving import JointServing
    orig = JointServing.__dict__["forward_tree_multi"]

    def flag_joint(items, count):           # a joint pass that says it captured
        if len(items) > 1:
            items[1][0].captured = True

    def count_joint(items, count):          # a joint pass whose lane's count moved, the flag left False
        if len(items) > 1:
            count[id(items[0][0])] += 1

    def flag_lone(items, count):            # a lone pass that says it captured, its count unmoved
        if len(items) == 1:
            items[0][0].captured = True

    def capture_lone(items, count):         # a lone pass that captured: count moved, flag True (the device's case)
        if len(items) == 1:
            count[id(items[0][0])] += 1
            items[0][0].captured = True
    out = []
    for name, n, after, words in (("joint flag", 4, flag_joint, "a joint pass of 4 lanes captured (flag True, "
                                                                 "capture count moved 0)"),
                                  ("joint count", 4, count_joint, "a joint pass of 4 lanes captured (flag False, "
                                                                  "capture count moved 1)"),
                                  ("lone flag", 2, flag_lone, "a lone pass left captured=True with its capture "
                                                              "count moved 0")):
        try:
            _harness_with(n, after)
        except AssertionError as e:
            assert str(e).startswith("lane ") and f" of {n}, round " in str(e) and words in str(e), (name, str(e))
            out.append(f"{name}: raised ({e})")
        else:
            raise AssertionError(f"{name}: joint_rounds passed")
        assert JointServing.__dict__["forward_tree_multi"] is orig, name
    res = _harness_with(2, capture_lone)
    assert JointServing.__dict__["forward_tree_multi"] is orig
    assert (res["lone_passes"], res["joint_passes"]) == (6, 3) and res["lone_captures"] >= 1, res
    out.append(f"lone capture: passed, {res['lone_captures']} of {res['lone_passes']} lone passes captured "
               "(a stand-in; the device's T1 is the proof)")
    return "; ".join(out)


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
