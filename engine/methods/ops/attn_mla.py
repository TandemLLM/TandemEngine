"""`attn.mla`: gated attention over one shared latent with a sink (ENG-500, R42; design 3.3, D52).

A row's query goes through a low-rank pair (q_a, normed, then q_b) and is turned; the row's latent (kv_a: the
rank-R latent, normed, and a rotary part, turned) is written to the lane's scratch; the row then attends over the
latents it reads: a window of the last W rows on a window layer, or the read list an indexer selects (`index.blocks`)
on a sparse layer. Its key half and value half absorb kv_b (the family's `attend`), the sink is one more logit, the
output is gated by sigmoid(linear_gate(x)), projected (o_proj) and normed. The kernels are the family's group,
handed in (D52), called in the family's order:

    group.norm(x, w, eps, out=None)              the row norm (in place where `out` is x's own slice)
    group.rot(x, cos, sin, d0)                   the rotary on interleaved pairs from channel d0, in place
    group.gather(by_slot, scratch, q, Lt, anc)   the latents at positions: committed from the state, the block's own
                                                 from its scratch rows
    group.attend(q, K, valid, layer) -> [M, heads, v]   the attention over a row's latents, the sink, the value half

    AttnMLA(layer, kind, gate, q_a, q_a_norm, q_b, kv_a, kv_a_norm, o_proj, post_norm, heads, qk, nope, rope, v,
            rank, eps, group, index=None, dtype=bf16)

The staged columns are the family's (`rope` by layer kind: cos and sin of each row; `Lt`, `anc`; a window layer's
`wsrc` (a row's window: ring rows or the block's) and `wval`). The projections are `linear`s on the family's rule.
State: a sparse layer's view "lat.<layer>" [rows, R + rope], a window layer's section "win.<layer>" [W, R + rope];
scratch "blat.<layer>" [rows, R + rope]. The row kernels are one program a row and head (R); the prompt pass's
attention is the family's chunk kernel, handed in with its landing.

The full kind (ENG-593): every earlier row is visible, and the op runs on the generic runtime. A block holds its rows
as `attn.gqa` does: their latents go into the view "lat.<layer>" [rows, R + rope] at the block's cache rows (the
staged "slot"), with no scratch, and a row reads the view in place. A row whose path is the block's first rows (a
chain: every served block) reads the range of cache rows 0 .. length + depth; any other row (a tree's branch: the
load-time self-check's) reads its list, the committed rows and then its path's cache rows ("lat_sel", `list_keys`
wide on every full layer: a longer list is refused on the host, never cut; 0, no list). Its commit step moves a path's
latents to their positions. The op absorbs kv_b itself, [heads * (nope + v), R]: the query's key half
(qa = q_nope W_k, [heads, nope, R]) and the value half after the attention ([heads, R, v]), each through `group.mm`.
Its group:

    group.norm, group.rot                        as above
    group.mm(a [B, I, K], b [NB, K, J]) -> fp32 [B, I, J]   every element its own sum (the absorbed halves)
    group.rows(qa, qr, lat, ctl, sel, sink, scale) -> [M, heads, R]   each row over its own keys: ctl int32 [M, 3]
                                                 (first, keys, reads its list), sel int32 [M, *] the list; the sink
                                                 fp32 [heads] one more logit; the weighted latents, the sink dropped

A group may also have the path members (ENG-605 D3; tools/k_mla_full.py `group`), and then a full layer reads with
them in every regime instead of `group.rows`:

    group.split(qa, qr, lat, ctl, anc, ns, sink, scale, bufs=) -> [M, heads, R]   each row over its committed keys and
                                                 its path: the staged "ctl" (keys, block start) and "anc" (the path's
                                                 cache rows by depth; None for a prompt chunk, whose rows read their
                                                 range in place), keys in fixed chunks, partials combined in order
    group.class_of(keys, cap) -> ns              the call's context class (programs a row spreads over, never a row's
                                                 bits): the op's `ctx_class`, in the runtime's classes and the graph key
    group.anc                                    the ancestors' width
    group.chunk_launch (optional)                the name of the program its `split` runs a prompt chunk's rows on
                                                 when that is not the rows' own ("split"): the prompt step's launches
                                                 record it, so the plan digest does (decode steps and blocks: "split")

With them a tree's rows read their path through "anc" at any length, so there is no list (`list_keys` must be 0).

and its options (each at today's meaning when not set): `kv_b` and `rope_table` (cos, sin [positions, rope / 2], read
at the staged "pos") are required; `sink` None is the finite FINITE_SINK, which no row's weight sees (a sink of -inf
makes exp(-inf + inf) for a row with no key); `scale` (default qk ** -0.5); `gate_form` "channel" (the gate as wide
as the output, bf16) or "head" (one value a head: its sigmoid in fp32 times the head's v values, rounded to the rows'
dtype); `q_a` with `q_a_norm` None (q_b reads the site's input) and `post_norm` None (no norm after o_proj);
`rope_from` (ENG-595 round 4 V6; `rope` names the rotary's width) "table" (each row's cos and sin read from the table at
its staged "pos") or "staged": a prompt chunk whose call staged its rows' cos and sin (`d["rope_cos"]`,
`d["rope_sin"]` [M, rope / 2] in the table's dtype: `embed.image_rows` for an image's rows and the text between images,
whose rotary is not the row's position) reads those, any other chunk, every decode step and every block reads the
table as "table" does (their rows are text). The kinds "window" and "sparse" refuse these options. A full layer's
prompt chunk is its rows on the same kernel (a range each).
"""

from __future__ import annotations

import torch

from engine.methods.ops.base import ROWS, Op, Props, Section, StateDecl, Step, View, check_regime, composite
from engine.methods.ops.registry import register

KINDS = ("window", "sparse", "full")
#: a full layer's gate: as wide as the output, or one value a head
GATE_FORMS = ("channel", "head")
#: the sink of a full layer with none: finite, so exp(sink - max) is 0 for every row (one key at least)
FINITE_SINK = -1e30
#: where a full layer's rows read their rotary: the table at "pos", or a prompt chunk's staged rows where it has them
ROPE_FROM = ("table", "staged")


def _list_bound(w, keys: int) -> None:
    """A block whose rows are not all a chain: its longest list (the committed rows and a path) within `keys`."""
    import numpy as np
    lst = np.arange(w.M) != w.depth
    if lst.any():
        far = int((w.length + w.depth + 1)[lst].max())
        if far > keys:
            raise ValueError(f"a block whose rows are not a chain at length {w.length}: a row reads {far} latents by "
                             f"its list, which holds {keys} (list_keys)")


class _LatCtl:
    """"lat_ctl": each row's read as (first, keys, reads its list): (0, length + depth + 1, 0) for a row at its
    depth's cache row (its path the block's first rows), else (0, length + depth + 1, 1)."""

    def __init__(self, keys: int):
        self.keys = int(keys)
        self.__qualname__ = f"mla_lat_ctl.{self.keys}"

    def __call__(self, w):
        import numpy as np
        _list_bound(w, self.keys)
        lst = (np.arange(w.M) != w.depth).astype(np.int64)
        return np.stack([np.zeros(w.M, dtype=np.int64), w.length + w.depth + 1, lst], 1).astype(np.int32)


class _LatSel:
    """"lat_sel": a list row's cache rows in order, the committed rows 0 .. length - 1 and its path's rows; the
    entries past them (and a range row's) are left as they are, never read."""

    def __init__(self, keys: int):
        self.keys = int(keys)
        self.__qualname__ = f"mla_lat_sel.{self.keys}"

    def __call__(self, view, w):
        import numpy as np
        if w.paths is None:
            return
        _list_bound(w, self.keys)
        L = w.length
        for i, pa in enumerate(w.paths):
            if pa[-1] != len(pa) - 1:
                view[i, :L] = np.arange(L)
                view[i, L:L + len(pa)] = L + np.asarray(pa)


@register
class AttnMLA(Op):
    name = "attn.mla"
    stateful = True

    def __init__(self, layer: int, kind: str, gate, q_a, q_a_norm, q_b, kv_a, kv_a_norm, o_proj, post_norm,
                 heads: int, qk: int, nope: int, rope: int, v: int, rank: int, eps: float, group, index=None,
                 window: int = 0, rope_key=None, dtype=torch.bfloat16, kv_b=None, rope_table=None, sink=None,
                 scale: float | None = None, gate_form: str = "channel", list_keys: int = 0, rope_from: str = "table"):
        if kind not in KINDS:
            raise ValueError(f"kind {kind!r}: one of {KINDS}")
        if kind == "full" and index is not None:
            raise ValueError("a full layer reads every earlier row: it has no indexer")
        if (kind == "sparse") != (index is not None):
            raise ValueError("a sparse layer reads what its indexer selects; a window layer has none")
        self.layer, self.kind, self.G, self.index = int(layer), kind, group, index
        self.gate, self.q_a, self.q_b, self.kv_a, self.o_proj = gate, q_a, q_b, kv_a, o_proj
        self.q_a_norm, self.kv_a_norm, self.post_norm = q_a_norm, kv_a_norm, post_norm
        self.heads, self.qk, self.nope, self.rope, self.v, self.R = int(heads), int(qk), int(nope), int(rope), int(v), int(rank)
        self.eps, self.window, self.rope_key, self.dtype = eps, int(window), rope_key if rope_key is not None else kind, dtype
        li = self.layer
        self.lat, self.win, self.blat = f"lat.{li}", f"win.{li}", f"blat.{li}"
        self.full = kind == "full"
        if self.full:
            self._full_init(kv_b, rope_table, sink, scale, gate_form, list_keys)
            if rope_from not in ROPE_FROM:
                raise ValueError(f"rope_from {rope_from!r}: one of {ROPE_FROM}")
            self.rope_from = rope_from
        elif (kv_b is not None or rope_table is not None or sink is not None or scale is not None
              or gate_form != "channel" or list_keys or rope_from != "table"):
            raise ValueError("kv_b, rope_table, sink, scale, gate_form, list_keys and rope_from are the full kind's "
                             "options")

    def _full_init(self, kv_b, rope_table, sink, scale, gate_form, list_keys) -> None:
        if gate_form not in GATE_FORMS:
            raise ValueError(f"gate_form {gate_form!r}: one of {GATE_FORMS}")
        if kv_b is None or rope_table is None:
            raise ValueError("a full layer absorbs kv_b itself and turns its rows by its rotary table: both are needed")
        if (self.q_a is None) != (self.q_a_norm is None):
            raise ValueError("q_a and q_a_norm come together (neither: q_b reads the site's input)")
        if self.window:
            raise ValueError("a full layer reads every earlier row: it has no window")
        if self.qk != self.nope + self.rope or int(list_keys) < 0:
            raise ValueError(f"qk {self.qk} = nope {self.nope} + rope {self.rope}; list_keys {list_keys} >= 0")
        H, R = self.heads, self.R
        w = kv_b.to(self.dtype)
        if tuple(w.shape) != (H * (self.nope + self.v), R):
            raise ValueError(f"kv_b {tuple(w.shape)}: [heads * (nope + v), rank] = [{H * (self.nope + self.v)}, {R}]")
        w = w.view(H, self.nope + self.v, R)
        #: the absorbed halves: the query's key half [heads, nope, R], the value half [heads, R, v]
        self.wk = w[:, :self.nope].contiguous()
        self.wv = w[:, self.nope:].transpose(1, 2).contiguous()
        cos, sin = rope_table
        if cos.shape != sin.shape or cos.dim() != 2 or 2 * cos.shape[1] != self.rope:
            raise ValueError(f"the rotary table: cos and sin [positions, {self.rope // 2}]")
        self.cos, self.sin = cos, sin
        self.learned_sink = sink is not None
        self.sink = (sink.float().reshape(-1).contiguous() if sink is not None else
                     torch.full((H,), FINITE_SINK, dtype=torch.float32, device=w.device))
        if self.sink.numel() != H:
            raise ValueError(f"a sink a head: {self.sink.numel()} for {H} heads")
        self.scale_set = scale is not None
        self.scale = float(scale) if scale is not None else self.qk ** -0.5
        self.gate_form, self.list_keys = gate_form, int(list_keys)
        # only a full layer commits on the runtime (it finds committers by the attribute)
        self.commit_step = self._full_commit
        #: the group's path members (`split`, `class_of`, `anc`): every row through `group.split`, a context class
        self.split = hasattr(self.G, "split")
        if self.split:
            if not (hasattr(self.G, "class_of") and hasattr(self.G, "anc")):
                raise ValueError("a group with `split` gives its class (`class_of`) and its ancestors' width (`anc`)")
            if self.list_keys:
                raise ValueError("a group with `split` reads a tree's paths through `anc`: list_keys must be 0")
            # the runtime finds classed ops by the attribute
            self.cls_key = "mla"
            self.ctx_class = self._ctx_class

    def _ctx_class(self, rows: int, cap: int) -> int:
        return int(self.G.class_of(rows, cap))

    def _options(self) -> dict:
        """A full layer's options set (not at their default), as the plan digest records them."""
        out = {}
        if self.learned_sink:
            out["sink"] = "learned"
        if self.scale_set:
            out["scale"] = self.scale
        if self.gate_form != "channel":
            out["gate_form"] = self.gate_form
        if self.q_a is None:
            out["q"] = "direct"
        if self.post_norm is None:
            out["post_norm"] = False
        if self.list_keys:
            out["list_keys"] = self.list_keys
        if getattr(self, "split", False):
            out["paths"] = "anc"
        if self.rope_from != "table":
            out["rope"] = self.rope_from
        return out

    def weights(self) -> dict:
        out = {"q_a_norm": self.q_a_norm, "kv_a_norm": self.kv_a_norm, "post_norm": self.post_norm}
        for tag, op in (("gate", self.gate), ("q_a", self.q_a), ("q_b", self.q_b), ("kv_a", self.kv_a),
                        ("o_proj", self.o_proj), ("index", self.index)):
            if op is not None:
                out.update({f"{tag}.{k}": v for k, v in op.weights().items()})
        if self.full:
            out = {k: t for k, t in out.items() if t is not None}
            out.update({"kv_b.k": self.wk, "kv_b.v": self.wv})
            if self.learned_sink:
                out["sink"] = self.sink
        return out

    def state(self, cap: int) -> StateDecl:
        if self.full:
            return StateDecl(views=(View(self.lat, (ROWS, self.R + self.rope), self.dtype),))
        w = self.R + self.rope
        own = (StateDecl(views=(View(self.lat, (ROWS, w), self.dtype),)) if self.kind == "sparse" else
               StateDecl(sections=(Section(self.win, (self.window, w), self.dtype),)))
        own = own + StateDecl(scratch=((self.blat, (ROWS, w), self.dtype),))
        return own + self.index.state(cap) if self.index is not None else own

    def columns(self) -> tuple:
        """A full layer's: "pos" (its rotary), "slot" (where its latents go), "lat_ctl" and, with a list, "lat_sel"."""
        if not self.full:
            return ()
        if self.split:
            return ("pos", "slot", "ctl", "anc")
        return ("pos", "slot", "lat_ctl") + (("lat_sel",) if self.list_keys else ())

    def column(self, name: str):
        if not self.full:
            return None
        from engine.methods.passes import stage
        if self.split:
            # "ctl" the standard one; "anc" as wide as the group's kernel takes (attn.gqa's rule)
            if name != "anc":
                return None
            return stage.Column("anc", stage.INT32, int(self.G.anc), stage.anc_fill, partial=True, rows_only=True)
        if name == "lat_ctl":
            return stage.Column("lat_ctl", stage.INT32, 3, _LatCtl(self.list_keys))
        if name == "lat_sel":
            return stage.Column("lat_sel", stage.INT32, self.list_keys, _LatSel(self.list_keys), partial=True,
                                rows_only=True)
        return None

    def _full_commit(self) -> Step:
        """A moved path's latents to their positions (the view's token axis is 0); a path that is the block's first
        rows is in place already."""
        def run(cctx):
            if not cctx.moved:
                return
            t = cctx.state[self.lat]
            t.index_copy_(0, cctx.d["dst"], t.index_select(0, cctx.d["src"]))
        return Step(self.name, f"{self.name}.commit", run, Props(True, "R", True), stateful=True, lanes="each",
                    launches=("index_copy",), scalars={"layer": self.layer, "kind": self.kind})

    def _gated(self, o, g):
        """o [M, heads, v] times the gate's sigmoid -> [M, heads * v]; off a device a row at a time (a CPU's vector
        math may round a value by where it sits in the vector)."""
        def rows(o_, g_):
            if self.gate_form == "head":
                return (o_.float() * torch.sigmoid(g_.float()).unsqueeze(-1)).to(o_.dtype).reshape(o_.shape[0], -1)
            return o_.reshape(o_.shape[0], -1) * torch.sigmoid(g_)
        if o.is_cuda:
            return rows(o, g)
        return torch.cat([rows(o[i:i + 1], g[i:i + 1]) for i in range(o.shape[0])])

    def _full_bind(self, regime: str, device, rows) -> Step:
        """A full layer's steps in every regime: a lane's rows (a decode step, a block, a prompt chunk) write their
        latents at their cache rows, then each reads its keys by the staged "lat_ctl" (a chunk's rows: ranges)."""
        def one(op):
            return None if op is None else op.bind(regime, device, rows)[0]
        gate_s, qa_s, qb_s, kva_s, o_s = (one(op) for op in (self.gate, self.q_a, self.q_b, self.kv_a, self.o_proj))
        G, R, eps, H, nope = self.G, self.R, self.eps, self.heads, self.nope
        listed = regime != "chunk" and self.list_keys > 0
        split, chunk = self.split, regime == "chunk"
        staged = chunk and self.rope_from == "staged"

        def _split_rows(p, d, M, qa, qr, lat):
            """The path members' read: a block's rows by "ctl" and "anc" in the runtime's class with the row buffers'
            partials; a prompt chunk's rows their ranges in place, in the class of its last row's keys, its partials
            made for the call."""
            st = p.state
            if chunk:
                ns = G.class_of(max(int(st.length), int(getattr(p, "start", 0) or 0)) + M, st.cap)
                return G.split(qa, qr, lat, d["ctl"], None, ns, self.sink, self.scale, bufs=None)
            ns = p.cls.get(self.cls_key) if getattr(p, "cls", None) else None
            if ns is None:
                ns = G.class_of(st.length + M, st.cap)
            return G.split(qa, qr, lat, d["ctl"], d["anc"], ns, self.sink, self.scale,
                           bufs=p.rb.setdefault("mla", {}))

        def lane(ctx, p, x):
            st, d = p.state, p.d
            M = x.shape[0]
            gate = gate_s(ctx, x)
            qin = x if qa_s is None else G.norm(qa_s(ctx, x), self.q_a_norm, eps)
            q = qb_s(ctx, qin).contiguous().view(M, H, self.qk)
            ckv = kva_s(ctx, x).contiguous()
            if staged and "rope_cos" in d:
                cos, sin = d["rope_cos"], d["rope_sin"]
            else:
                cos, sin = self.cos[d["pos"]], self.sin[d["pos"]]
            G.rot(q, cos, sin, nope)
            G.norm(ckv[:, :R], self.kv_a_norm, eps, out=ckv[:, :R])
            G.rot(ckv.view(M, 1, R + self.rope), cos, sin, R)
            lat = st[self.lat]
            lat.index_copy_(0, d["slot"], ckv.to(lat.dtype))
            qa = G.mm(q[..., :nope].reshape(M * H, 1, nope), self.wk).view(M, H, R).to(self.dtype)
            if split:
                mix = _split_rows(p, d, M, qa, q[..., nope:], lat)
            else:
                # no list: a chunk's rows read ranges, and with list_keys 0 staging refuses a row that is not a chain's
                sel =d["lat_sel"] if listed else torch.zeros(M, 1, dtype=torch.int32, device=x.device)
                mix = G.rows(qa, q[..., nope:], lat, d["lat_ctl"], sel, self.sink, self.scale)
            o = G.mm(mix.reshape(M * H, 1, R), self.wv).view(M, H, self.v).to(self.dtype)
            y = o_s(ctx, self._gated(o, gate))
            return y if self.post_norm is None else G.norm(y, self.post_norm, eps)

        def core_fn(ctx, x):
            if len(ctx.parts) == 1:
                return lane(ctx, ctx.parts[0], x)
            return torch.cat([lane(ctx, p, x[p.sl]) for p in ctx.parts])
        subs = tuple(s for s in (gate_s, qa_s, qb_s, kva_s, o_s) if s is not None)
        props = Props(True, "R", False)
        for s in subs:
            props = props.weakest(s.props)
        core = Step(self.name, f"{self.name}.core/{regime}", core_fn, props, stateful=True, lanes="each",
                    launches=("norm", "rot", "index_copy", "mm")
                    + (((getattr(G, "chunk_launch", "split") if chunk else "split"), "combine") if split else ("rows",))
                    + ("mm", "sigmoid_mul"),
                    scalars={"kind": self.kind, "heads": H, "qk": self.qk, "nope": nope, "rope": self.rope,
                             "v": self.v, "rank": R, "eps": eps, **self._options()}, subs=subs)
        return composite(self.name, f"{self.name}/{regime}", core, (core,), stateful=True, scalars={"layer": self.layer})

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        if self.full:
            return [self._full_bind(regime, device, rows)]

        def one(op):
            return op.bind(regime, device, rows)[0]
        gate_s, qa_s, qb_s, kva_s, o_s = one(self.gate), one(self.q_a), one(self.q_b), one(self.kv_a), one(self.o_proj)
        keys_s = self.index.keys(regime, device) if self.index is not None else None
        sel_s = self.index.select(regime, device, rows) if self.index is not None else None
        G, R, eps, li = self.G, self.R, self.eps, self.layer

        def lane(ctx, p, x):
            st, c, sl = p.state, p.d, p.sl
            M = x.shape[0]
            gate = gate_s(ctx, x)
            qres = G.norm(qa_s(ctx, x), self.q_a_norm, eps)
            q = qb_s(ctx, qres).contiguous().view(M, self.heads, self.qk)
            ckv = kva_s(ctx, x).contiguous()
            cos, sin = c["rope"][self.rope_key]
            G.rot(q, cos, sin, self.nope)
            G.norm(ckv[:, :R], self.kv_a_norm, eps, out=ckv[:, :R])
            G.rot(ckv.view(M, 1, R + self.rope), cos, sin, R)
            st[self.blat][sl] = ckv
            if self.kind == "sparse":
                keys_s(ctx, x, p)
                pq, valid = sel_s(ctx, x, qres, cos, sin, p)
                Kr = G.gather(st[self.lat], st[self.blat], pq, c["Lt"], c["anc"])
            else:
                Kr, valid = torch.cat((st[self.win], st[self.blat]))[c["wsrc"]], c["wval"]
            y = G.attend(q, Kr, valid, li).reshape(M, -1) * torch.sigmoid(gate)
            return G.norm(o_s(ctx, y), self.post_norm, eps)

        def core_fn(ctx, x):
            if len(ctx.parts) == 1:
                return lane(ctx, ctx.parts[0], x)
            return torch.cat([lane(ctx, p, x[p.sl]) for p in ctx.parts])
        core = Step(self.name, f"{self.name}.core/{regime}", core_fn, Props(True, "R", False), stateful=True,
                    lanes="each", launches=("norm", "rot", "gather", "attend"),
                    scalars={"kind": self.kind, "heads": self.heads, "qk": self.qk, "nope": self.nope, "rope": self.rope,
                             "v": self.v, "rank": R, "eps": eps},
                    subs=tuple(s for s in (gate_s, qa_s, qb_s, kva_s, keys_s, sel_s, o_s) if s is not None))
        return [composite(self.name, f"{self.name}/{regime}", core, (core,), stateful=True,
                          scalars={"layer": li})]
