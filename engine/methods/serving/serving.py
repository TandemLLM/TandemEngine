"""The generic serving object (D54, D55): one sequence slot over a description's `Runtime`, in the server's engine
interface. It names no family: what differs between models is the `Family` record a description hands in
(engine/methods/serving/build.py) and the plans the runtime runs.

    Serving(rt, max_len, family, cfg, lane=None)
    JointServing(...)       the same object with the joint pass (D4b): `forward_tree_multi`, `commit_tree_multi` and
                            `joint_policy`, for a family that declares `caps.joint_verify`
    serving_class(family)   the class a family's record builds (build.py, a side slot)

    fn          the shared `Runtime` (the slots of one model share it and its weights)
    st, state   the slot's `GenericState` (paged through the KV pool when the server opened one)
    kv          the length (a pending chain counted, nothing committed by a read), the window, the pages
    lane        None for slot 0, a side slot's tag: its row buffers are keyed (tag, rows), slot 0's by rows

A request's images (`mm`, set by the server: engine/vision.py `MMContext` or a tower's own context with its `n`,
`spans`, `embeds`, `pos3`, `axes`) go onto the state, where a description's image op reads them
(engine/methods/ops/image_rows.py, `part.state.mm`). A pass at or past the prompt's rows gets none (its rows are
text at index + `pos_delta`); a pass that starts inside the prompt and runs past it gets the context with those rows
added as text at index + `pos_delta` (`_Covered`), so every prompt chunk of the request, a hidden forward after it
and a later turn's rows included, lies inside the context it reads. A one-row pass inside the prompt is a prompt
chunk, never a decode step (decode rows are text). A description without an image op refuses a pass with images.

Pending work has two levels: a chain block whose commit waits (`forward_block`, landed by `rollback_to`,
`trim_pending`, `settle` or the next pass) and the rows a parking op's commit left for the state's next pass
(`Runtime.parked`; every pass takes them in). `settle()` lands both, so the sections a tier copies are the
sequence's whole; `discard_pending()` drops both. The hot verbs land the chain only and leave parked rows to
their pass. Every pass commits its pool pages first: its rows plus `CAPTURE_ROWS`, at least the ops' largest
read floor, capped at the window. Verbs the object does not offer are absent (engine/methods/serving/protocol.py).

Method code: it chooses how a slot is built, never how a row is computed, so it is in no manifest.
"""

from __future__ import annotations

import itertools
import time

import torch

from engine.methods.ops.image_rows import ImageRows
from engine.methods.passes.graphs import CAPTURE_ROWS, GraphCache
from engine.methods.passes.stage import scratch_bytes
from engine.methods.side_slot import ensure_rows, lane_drafter, side_slot_bytes
from engine.models.adapter import CostModel
from engine.models.graph_set import GraphSet

_LANES = itertools.count(1)


class _KV:
    """The `kv` the server reads. Zero starts a new sequence in place; any other length keeps the views' rows by
    length (the sections are the caller's to write first) and drops a pending chain, not parked rows."""

    def __init__(self, serving: "Serving"):
        self._s = serving

    @property
    def pages(self):
        return self._s.st.pages

    def ensure(self, rows: int) -> None:
        """The pool's pages for rows [0, rows) and the margin a pass needs, before the caller's pass."""
        self._s._ensure(rows)

    @property
    def length(self) -> int:
        # read by other threads too (the health report, the slot placement): it never commits
        s = self._s
        return s.st.length + (s._chain or 0)

    @length.setter
    def length(self, v: int) -> None:
        v = int(v)
        if v == 0:
            self._s.restart()
            return
        if not 0 < v <= self.max_len:
            raise ValueError(f"the state cannot hold {v} rows (capacity {self.max_len})")
        self._s._chain = None
        self._s.st.length = v

    @property
    def max_len(self) -> int:
        return self._s.max_len


class _Covered:
    """A request's image context over rows [0, n), n past its prompt's `mm.n`: the prompt's rows as the context has
    them, every row after them text at index + `delta` (the rotary a row after the prompt takes). The interface the
    image op reads (`n`, `spans`, `embeds`, `pos3`, `axes`); the images are the context's own (encoded once)."""

    def __init__(self, mm, n: int, delta: int):
        self.base, self.n, self.spans, self.axes = mm, int(n), mm.spans, mm.axes
        tail = torch.arange(int(mm.n), self.n, dtype=mm.pos3.dtype) + int(delta)
        self.pos3 = torch.cat([mm.pos3, tail.view(1, -1).expand(3, -1)], dim=1)

    def embeds(self, j: int) -> torch.Tensor:
        return self.base.embeds(j)


class Serving:
    """A description's runtime with one state, in the server's engine interface."""

    def __init__(self, rt, max_len: int, family, cfg, lane=None):
        self.fn, self.cfg, self.max_len, self.family, self.lane = rt, cfg, int(max_len), family, lane
        self.caps = family.caps
        self.st = rt.new_state(self.max_len, paged=True)
        self.state = self.st
        self.kv = _KV(self)
        self.graph_set = GraphSet()
        on = rt.device.type == "cuda" and (family.graphs is None or bool(family.graphs()))
        self.gc = GraphCache(self.graph_set) if on else None
        self.loaded = None                  # what the family's loader returned (the memory split's weights)
        self.picks = None
        self.tap = None
        self._mm = None                     # the request's images (`mm`), onto the state a pass at a time
        self._images = any(isinstance(op, ImageRows) for op in rt.model.ops())   # the description reads them
        self.commit_ms = 0.0
        self.captured = False
        self.plain_captured = False
        self.heads: dict = {}
        self.stats = {"prefill_rows": 0, "decode_steps": 0, "verify_blocks": 0, "verify_rows": 0}
        self._hidden = None
        self._last = None
        self._chain = None
        self._weights = None
        self._floor = max([int(op.read_floor()) for op in rt.model.ops()] + [0])
        keys = {op.cls_key for op in rt.classed}
        if len(keys) > 1 and family.price_class is None:
            raise ValueError(f"{family.label}: {len(keys)} context class keys {sorted(keys)} and no price_class "
                             "in its Family record: the draft prices need one class a round")

    # ------------------------------------------------------------------ the loop's verbs
    @property
    def mm(self):
        """The request's images as the server set them (None: text)."""
        return self._mm

    @mm.setter
    def mm(self, mm) -> None:
        self._mm = mm
        self.st.mm = mm

    @property
    def pos_delta(self) -> int:
        return int(getattr(self.st, "delta", 0))

    @pos_delta.setter
    def pos_delta(self, v: int) -> None:
        self.st.delta = int(v)

    @property
    def hidden_post_norm(self) -> torch.Tensor:
        return self._hidden

    def last_streams(self) -> torch.Tensor:
        """The last committed row's final row [1, H] (kept with a draft head registered); zeros before any."""
        return self._last if self._last is not None else torch.zeros(1, self.fn.model.hidden)

    @torch.no_grad()
    def forward(self, ids, start: int, last_only: bool = True, prompt: bool = False) -> torch.Tensor:
        """Rows `ids` at positions start..: one row past the start a decode step, anything else the prompt pass
        (in the model's chunks from the call's first row); `prompt`: the rows are a prompt's, so one row is a
        one-row chunk, as is one row inside a prompt with images. The last row's logits [1, 1, vocab] fp32."""
        if self._mm is not None and not self._images:
            raise ValueError(f"{self.family.label} is served text only: no image rows")
        self._settle_chain()
        ids = (ids if torch.is_tensor(ids) else torch.tensor(ids)).view(-1)
        self._at(start)
        T = ids.numel()
        self._ensure(start + T)
        self.graph_set.used()
        if self._cover(int(start), T) is not None:
            prompt = True
        if T == 1 and start > 0 and not prompt:
            n0 = self._captures()
            rb = self.fn.decode(int(ids[0]), self.st, key=self._key(1), graphs=self.gc)
            self.plain_captured = self._captures() != n0
            self.st.length += 1
            self.st.block = None
            self._hidden = rb["hidden"][:1].view(1, 1, -1)
            if self.heads:
                self._last = rb["hidden"][:1].clone()
            self.stats["decode_steps"] += 1
            return rb["logits"][:1].view(1, 1, -1)
        if (
            getattr(self.fn, "_short_prompt_graphs", False)
            and self.gc is not None
            and self.st.mm is None
            and 1 < T <= min(64, int(self.fn.model.block_rows))
        ):
            B = ((T + 3) // 4) * 4 if T <= 36 else ((T + 7) // 8) * 8
            if B <= int(self.fn.model.block_rows) and (
                start + B <= 512 or any(
                    k[1] == "block" and k[2] == B and k[6] == (id(self.st),) for k in self.gc.graphs
                )
            ):
                self._ensure(start + B)
                id_list = [int(t) for t in ids.tolist()]
                pad_tok = id_list[-1]
                toks = id_list + [pad_tok] * (B - T)
                parents = list(range(-1, B - 1))
                rb = self.fn.verify(toks, parents, self.st, key=self._key(B), graphs=self.gc)
                self._hidden = rb["hidden"][:T].unsqueeze(0)
                fc = getattr(self.fn, "_fast_commit_fn", None)
                if not (fc is not None and fc(self.st, list(range(T)))):
                    self.fn.commit(self.st, list(range(T)), graphs=None)
                sink = getattr(self.st, "taps", None)
                if sink is not None:
                    for tk in sink.hi:
                        sink.hi[tk] = int(self.st.length)
                self.st.block = None
                if self.heads:
                    self._last = self._hidden[0, T - 1:T].clone()
                self.stats["prefill_rows"] += T
                return rb["logits"][T - 1:T].view(1, 1, -1)
        lg = self.fn.prompt(self.st, [int(t) for t in ids.tolist()], head="last")
        self._hidden = self.st.hidden.unsqueeze(0)
        self._last = self.st.hidden[-1:]
        self.stats["prefill_rows"] += T
        return lg.view(1, 1, -1)

    @torch.no_grad()
    def forward_tree(self, block: torch.Tensor, parents: list, start: int) -> torch.Tensor:
        """A draft block in DFS pre-order (row 0 the anchor at `start`): every row's logits [M, vocab] fp32, the
        greedy picks in `picks`, the final rows in `hidden_post_norm`. Nothing is kept until `commit_tree`."""
        toks = self._block_at(block, start)
        M = len(toks)
        n0 = self._captures()
        rb = self.fn.verify(toks, [int(p) for p in parents], self.st, key=self._key(M), graphs=self.gc)
        self.captured = self._captures() != n0
        return self._verified(rb, M)

    def tree_batchable(self, parents) -> bool:
        return len(parents) <= self.fn.model.block_rows

    @torch.no_grad()
    def commit_tree(self, path: list) -> None:
        t0 = time.perf_counter()
        path = [int(p) for p in path]
        fc = getattr(self.fn, "_fast_commit_fn", None)
        if not (fc is not None and fc(self.st, path)):
            self.fn.commit(self.st, path, graphs=self.gc)
        if path and self.heads and self._hidden is not None and self._hidden.shape[1] > path[-1]:
            self._last = self._hidden[0, path[-1]:path[-1] + 1].clone()
        self.commit_ms = (time.perf_counter() - t0) * 1e3

    @torch.no_grad()
    def forward_block(self, block: torch.Tensor, start: int) -> torch.Tensor:
        n = block.numel()
        lg = self.forward_tree(block, list(range(-1, n - 1)), start)
        self._chain = n
        return lg

    @torch.no_grad()
    def rollback_to(self, keep: int) -> None:
        self._chain = None
        self.commit_tree(list(range(int(keep))))

    # ------------------------------------------------------------------ pending work and positions
    def settle(self) -> None:
        """Land the pending chain and the parked rows: the sections are then a decode step's."""
        self._settle_chain()
        if self.fn.parked(self.st):
            self.fn.flush(self.st)

    def discard_pending(self) -> None:
        """Forget what is pending after the state was overwritten (a restore)."""
        self._chain = None
        self.picks = None
        self.fn.drop_parked(self.st)

    def trim_pending(self, n: int) -> bool:
        """Back to length `n` inside work not committed yet (a chain block whose commit waits); False, nothing
        changed, when rows past `n` are in already."""
        n, L = int(n), self.st.length
        if self._chain is None:
            return n == L
        if not L <= n <= L + self._chain:
            return False
        self._chain = None
        if n > L:
            self.commit_tree(list(range(n - L)))
        return True

    def resume_at(self, n: int) -> None:
        """Continue at length `n` from the state the caller just wrote."""
        self.discard_pending()
        self.kv.length = n

    def reset(self) -> None:
        self.restart()

    def restart(self) -> None:
        """A new sequence in the same buffers: nothing pending, the sections zeroed, the length 0."""
        self.discard_pending()
        self.st.reset_inplace()

    def precapture(self, drafter) -> int | None:
        """After the server's warm-up, whose rows are nobody's; the graphs are captured at their first use."""
        pre_fn = getattr(self.fn, "_precapture_fn", None)
        if pre_fn is not None and self.lane is None and self.gc is not None:
            pre_fn(self, drafter)
        self.kv.length = 0
        return len(self.gc.graphs) if self.gc is not None else None

    def window_ok(self, i: int) -> bool:
        return False

    # ------------------------------------------------------------------ the caches' and the memory split's verbs
    def cache_state(self):
        return self.st

    def cost(self) -> CostModel:
        sec = sum(t.numel() * t.element_size() for t in self.st.sections().values())
        row = sum(t.numel() // t.shape[ax] * t.element_size() for _, t, ax in self.st.views())
        return CostModel(section_bytes=sec, view_bytes_per_token=row, parts={"recurrent": sec, "conv": 0},
                         prefill_tok_s=self.family.prefill_tok_s)

    def manifest(self):
        return self.family.manifest()

    def memory_parts(self) -> dict:
        """The dashboard's split (server/memsplit.py): the weights (each storage once), the views that are not paged
        (a paged tensor's size is its address range: its committed pages are the pool's figure), the sections."""
        from engine import kvpool as _kvp
        from engine.methods.serving.build import weights_bytes
        if self._weights is None:
            self._weights = weights_bytes([self.loaded] + [op.weights() for op in self.fn.model.ops()])
        kv = sum(int(t.numel() * t.element_size()) for _, t, _ in self.st.views() if not _kvp.paged(t))
        return {"weights": self._weights, "kv_pool": kv, "drafter_kv": 0,
                "gdn_state": sum(int(t.numel() * t.element_size()) for t in self.st.sections().values())}

    def resident_files(self) -> list:
        return []

    def draft_heads(self) -> dict:
        return self.heads

    def price_class(self, n: int) -> int:
        """The draft prices' context class of a round at context length `n`: the family's rule when it gives one,
        else the class its ops' context classes name (0 with none)."""
        if self.family.price_class is not None:
            return int(self.family.price_class(int(n), self.max_len))
        for op in self.fn.classed:
            return int(op.ctx_class(max(1, int(n)), self.max_len))
        return 0

    # ------------------------------------------------------------------ graphs
    def graph_count(self) -> int:
        """The graphs the slot keeps; no CUDA call."""
        return len(self.gc.graphs) if self.gc is not None else 0

    def graph_pools(self) -> set:
        out = set()
        for g in (self.gc.graphs.values() if self.gc is not None else ()):
            try:
                out.add(tuple(g.pool()))
            except (RuntimeError, AttributeError, TypeError):
                pass
        return out

    def drop_graphs(self) -> int:
        """Every graph of the slot reset at once; the passes capture them again at their next use. Returns the count."""
        self.settle()
        jgc = getattr(self.fn, "_joint_gc", None)
        if jgc is not None:
            jgc.drop()
        return self.gc.drop() if self.gc is not None else self.graph_set.drop([])

    # ------------------------------------------------------------------ lanes
    def side_slot(self, max_len: int, drafter0=None) -> tuple:
        """A side slot over the same runtime: its own state (paged under the owner the server names), graph set and
        row buffers; with slot 0's drafter, a drafter over slot 0's prices and corpus. Lanes take turns, or meet in
        one pass when the family declares it (`JointServing`)."""
        e2 = serving_class(self.family)(self.fn, max_len, self.family, self.cfg, lane=f"lane{next(_LANES)}")
        e2.loaded = self.loaded
        d2 = None
        if drafter0 is not None and hasattr(drafter0, "cut"):
            from engine.methods.mtp_drafter import NoHead
            name, head = self.family.head(e2) if self.family.head is not None else (None, NoHead())
            if name is not None:
                e2.heads[name] = head
            d2 = lane_drafter(e2, head, drafter0)
        return e2, d2

    def side_slot_bytes(self, max_len: int, paged: bool) -> tuple:
        """(bytes a token, constant bytes) a side slot takes at its build: its views a token unless paged; its
        sections, its row buffers at every width and the family's graph estimate."""
        return side_slot_bytes(self.cost(), paged, self.lane_bytes() + int(self.family.lane_graph_bytes))

    def lane_bytes(self) -> int:
        """A lane's row buffers at every width from 1 to the widest block: logits, picks, final rows, scratch."""
        m = self.fn.model
        h, sc = torch.empty(0, dtype=m.dtype).element_size(), m.scratch(self.max_len)
        return sum(M * (m.vocab * 4 + 16 + m.hidden * h) + scratch_bytes(sc, M) for M in range(1, m.block_rows + 1))

    # ------------------------------------------------------------------ internals
    def _key(self, M: int):
        return None if self.lane is None else (self.lane, M)

    def _block_at(self, block, start: int) -> list:
        """A block's work before its pass: the pending chain landed, the start checked, the pages committed. Its
        tokens on the host."""
        self._settle_chain()
        self._at(start)
        toks = [int(t) for t in block.view(-1).tolist()]
        self._ensure(start + len(toks))
        self.graph_set.used()
        return toks

    def _verified(self, rb: dict, M: int) -> torch.Tensor:
        """A block's work after its pass: its picks and final rows from its row buffers. Its logits [M, vocab]."""
        self.picks = rb["next"][:M]
        self._hidden = rb["hidden"][:M].unsqueeze(0)
        self.stats["verify_blocks"] += 1
        self.stats["verify_rows"] += M
        return rb["logits"][:M]

    def _captures(self) -> int:
        return int(getattr(self.gc, "captures", 0)) if self.gc is not None else 0

    def _settle_chain(self) -> None:
        if self._chain is not None:
            n, self._chain = self._chain, None
            self.commit_tree(list(range(n)))

    def _ensure(self, rows: int) -> None:
        ensure_rows(self.st.pages, int(rows) + CAPTURE_ROWS, self.max_len, floor=self._floor)

    def _cover(self, start: int, T: int):
        """The image context of a pass over rows [start, start + T) onto the state: None at or past the prompt (text
        rows), the context itself inside it, `_Covered` when the pass runs past it. Returns what the state holds."""
        mm = self._mm
        if mm is None or start >= int(mm.n):
            self.st.mm = None
        elif start + T <= int(mm.n):
            self.st.mm = mm
        else:
            self.st.mm = _Covered(mm, start + T, self.pos_delta)
        return self.st.mm

    def _at(self, start: int) -> None:
        if int(start) != self.st.length:
            raise ValueError(f"{self.family.label} forward at {start}, the state holds {self.st.length} rows")


class JointServing(Serving):
    """The object of a family that declares the joint pass (`caps.joint_verify`, D4b): the decoding slots' blocks in
    one pass over the shared runtime (`Runtime.verify_multi`: the steps that run once read their weights once, each
    lane's stateful cores on its own state), each lane's rows its lone `forward_tree`'s. With `caps.joint_plain` the
    server joins a slot's plain step to the round as a one-row block (row 0 its last token), kept by its
    `commit_tree([0])` as any block. A lane stages into its own row buffers (its lone verify's), so its picks, final
    rows and the commit read only its block, whatever passes ran between. The joint pass is eager (no graph); one lane
    alone is its lone `forward_tree`, graphs and all."""

    @staticmethod
    @torch.no_grad()
    def forward_tree_multi(items: list) -> list:
        """[(serving, block, parents, start)] of lanes over one runtime: each lane's logits [M, vocab], picks and
        final rows as its `forward_tree` leaves them; nothing kept until each lane's `commit_tree`."""
        if len(items) == 1:
            s, block, parents, start = items[0]
            return [s.forward_tree(block, parents, start)]
        order = sorted(range(len(items)), key=lambda idx: id(items[idx][0].st))
        if order != list(range(len(items))):
            res_s = JointServing.forward_tree_multi([items[idx] for idx in order])
            out_u = [None] * len(items)
            for pos_i, orig_i in enumerate(order):
                out_u[orig_i] = res_s[pos_i]
            return out_u
        rt = items[0][0].fn
        if any(s.fn is not rt for s, _, _, _ in items) or len({id(s.st) for s, _, _, _ in items}) != len(items):
            raise ValueError("a joint pass takes lanes of one runtime, each on its own state")
        jobs, keys, orig_ms = [], [], []
        for s, block, parents, start in items:
            toks = s._block_at(block, start)
            jobs.append((toks, [int(p) for p in parents], s.st))
            keys.append(s._key(len(toks)) or len(toks))
            orig_ms.append(len(toks))
        if getattr(rt, "_joint_graphs", False) and all(s.gc is not None for s, _, _, _ in items):
            from engine.methods import busy as busy_mod
            from engine.methods.passes import graphs as G
            jgc = getattr(rt, "_joint_gc", None)
            if jgc is None:
                jgc = rt._joint_gc = GraphCache(GraphSet(), warmups=0)
            jseen = rt.__dict__.setdefault("_joint_seen", {})
            k_max = max(orig_ms)
            # Pad short tail-drain lanes to k_max with dummy root-child leaves so every pass stays on uniform CUDA graphs!
            if any(m != k_max for m in orig_ms) and k_max * len(items) <= int(rt.model.block_rows):
                padded_jobs, padded_keys = [], []
                for (s, _, _, _), (toks, pars, st) in zip(items, jobs):
                    pad = k_max - len(toks)
                    if pad > 0:
                        toks = toks + [toks[0]] * pad
                        pars = pars + [0] * pad
                    padded_jobs.append((toks, pars, st))
                    padded_keys.append(s._key(k_max) or k_max)
                parts = [rt.stage(st, toks, parents, key) for (toks, parents, st), key in zip(padded_jobs, padded_keys)]
            else:
                parts = [rt.stage(st, toks, parents, key) for (toks, parents, st), key in zip(jobs, keys)]
            r0 = 0
            for p in parts:
                p.sl = slice(r0, r0 + p.M)
                r0 += p.M
            plan = rt.plans["row" if r0 == 1 else "block"]
            gk = G.key(plan, parts, False)
            uniform = all(p.M == parts[0].M for p in parts)
            n_lanes = len(parts)
            jseen[gk] = jseen.get(gk, 0) + 1
            # Run Round 1 eagerly (serves as warmup & keeps 165ms capture out of TTFT), capture on Round 2+.
            allow_cap = (gk in jgc.graphs) or (uniform and ((n_lanes in (2, 4, 8) and jseen[gk] >= 2) or jseen[gk] >= 12))
            if allow_cap:
                if gk in jgc.graphs:
                    jgc.graphs[gk] = jgc.graphs.pop(gk)
                elif len(jgc.graphs) >= 64:
                    old_k = next(iter(jgc.graphs))
                    old_g = jgc.graphs.pop(old_k)
                    try:
                        old_g.reset()
                    except Exception:  # noqa: BLE001
                        pass
                rt.rows(parts, graphs=jgc)
                busy_mod.busy()
                rt._sync()
            else:
                rt.rows(parts, graphs=None)
                busy_mod.busy()
                rt._sync()
            rbs = [p.rb for p in parts]
        else:
            rbs = rt.verify_multi(jobs, keys=keys)
        out = []
        for (s, _, _, _), orig_m, rb in zip(items, orig_ms, rbs):
            s.captured = False
            out.append(s._verified(rb, orig_m))
        return out

    @staticmethod
    @torch.no_grad()
    def commit_tree_multi(items: list) -> None:
        """[(serving, path)]: each lane's `commit_tree(path)`, in the order given."""
        for s, path in items:
            s.commit_tree(path)

    def _prefill_joint_ok(self, T: int, start: int) -> bool:
        """True when this slot can join a burst's joint prefill (`Runtime.prompts`)."""
        if not getattr(self.fn, "_joint_prefill", False):
            return False
        T, start = int(T), int(start)
        return (
            self._mm is None
            and 0 < T <= int(self.fn.model.chunk_rows)
            and start == self.kv.length
            and start + T <= self.max_len
        )

    @torch.no_grad()
    def _prefill_joint_prepare(self, T: int, start: int) -> None:
        """Per-slot setup before joining `_prefill_joint` (chain settled, position verified, KV pages committed)."""
        if hasattr(self, "_pre_committed"):
            self._pre_committed = None
        self._settle_chain()
        self._at(start)
        self._ensure(int(start) + int(T))
        self.graph_set.used()

    @staticmethod
    @torch.no_grad()
    def _prefill_joint(items: list) -> list:
        """[(serving, tokens, start)] of a prefill burst over one runtime (`Runtime.prompts`)."""
        if len(items) == 1:
            s, toks, start = items[0]
            return [s.forward(toks, start, last_only=True, prompt=True)]
        rt = items[0][0].fn
        if any(s.fn is not rt for s, _, _ in items) or len({id(s.st) for s, _, _ in items}) != len(items):
            raise ValueError("a joint prefill takes lanes of one runtime, each on its own state")
        jobs = []
        for s, toks, start in items:
            s._prefill_joint_prepare(int(toks.numel()), int(start))
            jobs.append((s.st, toks.view(-1)))
        outs = rt.prompts(jobs, head="last")
        res = []
        for (s, toks, _), lg in zip(items, outs):
            s._hidden = s.st.hidden.unsqueeze(0)
            s._last = s.st.hidden[-1:]
            s.stats["prefill_rows"] += int(toks.numel())
            res.append(lg.view(1, 1, -1))
        return res

    def joint_policy(self) -> dict:
        """The server's joint row cap: the runtime's widest block (a joint pass takes at most that many rows)."""
        pol = getattr(self.fn, "_joint_policy", None)
        if isinstance(pol, dict):
            return dict(pol)
        return {"max_rows": int(self.fn.model.block_rows)}


def serving_class(family) -> type:
    """The serving object a family's record builds: `JointServing` when it declares the joint pass, else `Serving`."""
    return JointServing if family.caps.joint_verify else Serving
