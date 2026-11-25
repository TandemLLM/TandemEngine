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
            self._hidden = rb["hidden"][:1].view(1, 1, -1)
            if self.heads:
                self._last = rb["hidden"][:1].clone()
            self.stats["decode_steps"] += 1
            return rb["logits"][:1].view(1, 1, -1)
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
        rt = items[0][0].fn
        if any(s.fn is not rt for s, _, _, _ in items) or len({id(s.st) for s, _, _, _ in items}) != len(items):
            raise ValueError("a joint pass takes lanes of one runtime, each on its own state")
        jobs, keys = [], []
        for s, block, parents, start in items:
            toks = s._block_at(block, start)
            jobs.append((toks, [int(p) for p in parents], s.st))
            keys.append(s._key(len(toks)) or len(toks))
        rbs = rt.verify_multi(jobs, keys=keys)
        out = []
        for (s, _, _, _), (toks, _, _), rb in zip(items, jobs, rbs):
            s.captured = False
            out.append(s._verified(rb, len(toks)))
        return out

    @staticmethod
    @torch.no_grad()
    def commit_tree_multi(items: list) -> None:
        """[(serving, path)]: each lane's `commit_tree(path)`, in the order given."""
        for s, path in items:
            s.commit_tree(path)

    def joint_policy(self) -> dict:
        """The server's joint row cap: the runtime's widest block (a joint pass takes at most that many rows)."""
        return {"max_rows": int(self.fn.model.block_rows)}


def serving_class(family) -> type:
    """The serving object a family's record builds: `JointServing` when it declares the joint pass, else `Serving`."""
    return JointServing if family.caps.joint_verify else Serving
