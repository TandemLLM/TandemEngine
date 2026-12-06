"""Unit tests for unconditional in-`<think>` EOS ban (`engine/grammar.py` `InThinkBan` + `server/app.py`).

Runs on CPU with zero GPU/Triton dependencies:
    python tests/test_in_think_ban.py
    pytest -v tests/test_in_think_ban.py
"""

from __future__ import annotations

import io
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from engine import grammar as G  # noqa: E402
from engine.penalty import PenaltySpec, PenaltyState  # noqa: E402
from server import app as srv_app  # noqa: E402

EOS = 96
EOS2 = 95
THINK_OPEN = 89
THINK_END = 90
VOCAB = 97


def test_in_think_ban_standalone_single_chain_tree_and_rollback():
    ban = G.InThinkBan((EOS, EOS2, THINK_END, -1, 999), think_end=THINK_END, in_think=True)
    assert ban.ban_ids == (EOS2, EOS, 999) and THINK_END not in ban.ban_ids
    assert ban.key() == ("in_think_ban", THINK_END, (EOS2, EOS, 999))

    # Multi-turn prompt containing a prior `</think>` must still start inside thinking.
    ban.seed([1, THINK_END, 2, THINK_OPEN])
    assert ban.thinking

    # apply_single masks all banned EOS ids while keeping think_end and normal tokens unmasked.
    row = torch.zeros(VOCAB)
    ban.apply_single(row)
    assert not torch.isfinite(row[EOS]) and not torch.isfinite(row[EOS2])
    assert torch.isfinite(row[THINK_END]) and torch.isfinite(row[5])

    # apply_chain: rows before `</think>` ban EOS; rows immediately after allow EOS.
    lg = torch.zeros(4, VOCAB)
    ban.apply_chain(lg, [5, THINK_END, 7])
    for r in (0, 1):
        assert not torch.isfinite(lg[r, EOS]) and not torch.isfinite(lg[r, EOS2])
        assert torch.isfinite(lg[r, THINK_END]) and torch.isfinite(lg[r, 5])
    for r in (2, 3):
        assert torch.isfinite(lg[r, EOS]) and torch.isfinite(lg[r, EOS2])
    # Rollback safety: evaluating a draft chain never mutates committed state.
    assert ban.thinking

    # apply_tree: anchor (0), non-close child (1), grandchild of non-close (4) stay banned;
    # close child (2, tok=THINK_END) and its child (3) allow EOS immediately.
    tree = type("T", (), {"parents": [-1, 0, 0, 2, 1], "tokens": [1, 5, THINK_END, 8, 8]})()
    tlg = torch.zeros(5, VOCAB)
    ban.apply_tree(tlg, tree)
    for r in (0, 1, 4):
        assert not torch.isfinite(tlg[r, EOS]) and not torch.isfinite(tlg[r, EOS2])
        assert torch.isfinite(tlg[r, THINK_END])
    for r in (2, 3):
        assert torch.isfinite(tlg[r, EOS]) and torch.isfinite(tlg[r, EOS2])
    assert ban.thinking

    # Partial commit without `</think>` keeps EOS banned (rollback of rejected `</think>` draft).
    ban.commit([5, 6])
    assert ban.thinking
    row2 = torch.zeros(VOCAB)
    ban.apply_single(row2)
    assert not torch.isfinite(row2[EOS])

    # Committing `</think>` immediately flips thinking=False and allows EOS across all sites.
    ban.commit([THINK_END])
    assert not ban.thinking
    row3 = torch.zeros(VOCAB)
    ban.apply_single(row3)
    assert torch.isfinite(row3[EOS]) and torch.isfinite(row3[EOS2])
    lg2 = torch.zeros(3, VOCAB)
    ban.apply_chain(lg2, [5, 6])
    assert torch.isfinite(lg2[:, EOS]).all() and torch.isfinite(lg2[:, EOS2]).all()
    tlg2 = torch.zeros(5, VOCAB)
    ban.apply_tree(tlg2, tree)
    assert torch.isfinite(tlg2[:, EOS]).all() and torch.isfinite(tlg2[:, EOS2]).all()

    # Re-seeding resets thinking=in_think for reuse.
    ban.seed([1, 2])
    assert ban.thinking


def test_in_think_ban_logit_chain_with_penalty_state():
    ps = PenaltyState(PenaltySpec(rep=1.2, bias={EOS: 50.0, 5: 3.0}), VOCAB, "cpu")
    ban = G.InThinkBan((EOS,), think_end=THINK_END, in_think=True)
    chain = G.LogitChain([ps, ban])
    chain.seed([1, 2])
    chain.mask = False
    assert ps.mask is False and ban.mask is False
    chain.mask = True
    assert ps.mask is True and ban.mask is True

    # Even with +50 logit_bias on EOS, InThinkBan runs after PenaltyState and masks EOS to -inf.
    row = torch.zeros(VOCAB)
    chain.apply_single(row)
    assert not torch.isfinite(row[EOS])
    assert row[5].item() == 3.0 and row[THINK_END].item() == 0.0

    # Chain crossing `</think>`: row 0 & 1 keep EOS=-inf, row 2 gets +50 bias on EOS.
    lg = torch.zeros(3, VOCAB)
    chain.apply_chain(lg, [5, THINK_END])
    assert not torch.isfinite(lg[0, EOS]) and not torch.isfinite(lg[1, EOS])
    assert lg[2, EOS].item() == 50.0

    # After committing `</think>`, single step allows EOS with its +50 bias.
    chain.commit([5, THINK_END])
    row2 = torch.zeros(VOCAB)
    chain.apply_single(row2)
    assert row2[EOS].item() == 50.0


def test_in_think_ban_blocks_premature_eos_and_allows_after_close_in_decode_loop():
    """End-to-end greedy decode check: a model whose top logit is EOS inside `<think>` is forced
    to pick `</think>` instead of terminating early, and then allowed to emit EOS immediately after."""
    ban = G.InThinkBan((EOS, EOS2), think_end=THINK_END, in_think=True)
    ban.seed([1, 2, THINK_OPEN])

    # Step 0 (inside think): logits prefer EOS (10.0) > THINK_END (4.0) > token 7 (1.0)
    logits0 = torch.full((VOCAB,), -5.0)
    logits0[EOS] = 10.0
    logits0[EOS2] = 9.0
    logits0[THINK_END] = 4.0
    logits0[7] = 1.0
    ban.apply_single(logits0)
    tok0 = int(logits0.argmax())
    assert tok0 == THINK_END, tok0
    ban.commit([tok0])

    # Step 1 (immediately after `</think>`): EOS (10.0) is now allowed and wins cleanly.
    logits1 = torch.full((VOCAB,), -5.0)
    logits1[EOS] = 10.0
    logits1[7] = 1.0
    ban.apply_single(logits1)
    tok1 = int(logits1.argmax())
    assert tok1 == EOS, tok1


def test_in_think_ban_handler_unconditional_attachment():
    class _ThinkTok:
        unk_token_id = 0
        eos_token_id = EOS
        _sp = {"<think>": THINK_OPEN, "</think>": THINK_END, "<|im_end|>": EOS}

        def convert_tokens_to_ids(self, s):
            return self._sp.get(s, -1)

        def __call__(self, text, add_special_tokens=False, return_tensors=None):
            ids = self.encode(text, add_special_tokens=add_special_tokens)
            return type("R", (), {"input_ids": torch.tensor([ids]) if return_tensors else ids})()

        def encode(self, text, add_special_tokens=False):
            out, i = [], 0
            while i < len(text):
                hit = next((k for k in self._sp if text.startswith(k, i)), None)
                if hit is not None:
                    out.append(self._sp[hit])
                    i += len(hit)
                else:
                    out.append(1 + (ord(text[i]) % 80))
                    i += 1
            return out

        def apply_chat_template(self, messages, add_generation_prompt=True, return_tensors=None,
                                return_dict=False, tools=None, enable_thinking=True, **kw):
            tail = "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
            text = "user:" + str(messages[-1]["content"]) + "\nassistant:" + tail
            return {"input_ids": torch.tensor([self.encode(text)])}

        def decode(self, seq, skip_special_tokens=True):
            inv = {v: k for k, v in self._sp.items()}
            parts = []
            for t in seq:
                t = int(t)
                if t in inv:
                    if not (skip_special_tokens and t == EOS):
                        parts.append(inv[t])
                else:
                    parts.append("a")
            return "".join(parts)

    class _Eng:
        cfg = type("C", (), {"vocab_size": VOCAB})()

    srv_app.STATE.clear()
    srv_app.STATE.update(
        engine=_Eng(), drafter=None, k=1, tree=False, sampled_tree=False,
        relax=srv_app.Relax(1.0, 1), verbose=False, state_store=None, prefix_cache=False,
        prefix_chunk=0, session_cache=False, tok=_ThinkTok(), device="cpu",
        max_len=4096, default_max_tokens=128, pen_spec=PenaltySpec(), model="t",
        cfg_eos=EOS, think_budget=0, think_stall=False, reasoning_format="tags",
        request_timeout=0.0, max_queue=8, queue_timeout=5.0, pattern_stop=None,
        response_cache=None, suffix_store=None, reasoning_effort="low",
    )
    # Build tiny Vocab so structured-output Constraint path can also be verified
    tb = [None] * VOCAB
    for i in range(1, 81):
        tb[i] = bytes([32 + i])
    srv_app.STATE["grammar_vocab"] = G.Vocab(tb, VOCAB)

    seen = []
    real_gen = srv_app.generate_stream

    def _spy(prompt, *a, **kw):
        seen.append(kw.get("pen"))
        return iter([THINK_END, 5, EOS])

    class _Req(srv_app.Handler):
        def __init__(self, body):
            raw = json.dumps(body).encode()
            self.rfile, self.wfile = io.BytesIO(raw), io.BytesIO()
            self.headers = {"Content-Length": str(len(raw))}
            self.path, self.command, self.request_version = "/v1/chat/completions", "POST", "HTTP/1.1"
            self.requestline, self.client_address = "POST /v1/chat/completions", ("127.0.0.1", 0)
            self.close_connection = True

    srv_app.generate_stream = _spy
    try:
        # 1) Unconstrained request with thinking on -> standalone InThinkBan
        r1 = _Req({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16})
        r1.do_POST()
        assert r1.wfile.getvalue().startswith(b"HTTP/1.1 200")
        assert len(seen) == 1 and isinstance(seen[-1], G.InThinkBan), seen[-1]
        assert seen[-1].think_end == THINK_END and seen[-1].ban_ids == (EOS,) and seen[-1].in_think

        # 2) Unconstrained + logit_bias -> LogitChain([PenaltyState, InThinkBan])
        r2 = _Req({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16,
                   "logit_bias": {"5": 1.5}})
        r2.do_POST()
        assert r2.wfile.getvalue().startswith(b"HTTP/1.1 200")
        assert len(seen) == 2 and isinstance(seen[-1], G.LogitChain) and len(seen[-1].procs) == 2, seen[-1]
        assert isinstance(seen[-1].procs[0], PenaltyState) and isinstance(seen[-1].procs[1], G.InThinkBan)

        # 3) Thinking off -> no InThinkBan attached
        r3 = _Req({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16,
                   "chat_template_kwargs": {"enable_thinking": False}})
        r3.do_POST()
        assert r3.wfile.getvalue().startswith(b"HTTP/1.1 200")
        assert len(seen) == 3 and seen[-1] is None, seen[-1]

        # 4) Active grammar constraint with thinking on -> Constraint handles ban_in_think alone (no duplicate InThinkBan)
        r4 = _Req({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16,
                   "structured_outputs": {"regex": "a+"}})
        r4.do_POST()
        assert r4.wfile.getvalue().startswith(b"HTTP/1.1 200"), r4.wfile.getvalue()[:200]
        assert len(seen) == 4 and isinstance(seen[-1], G.Constraint), seen[-1]
        assert seen[-1].ban_in_think == frozenset({EOS}), seen[-1].ban_in_think
    finally:
        srv_app.generate_stream = real_gen


def test_in_think_ban_recomputing_resume_preserves_closed_state():
    """After KV-pool `PoolFull` give-way and `_recomputing` resume (`cur = prompt + produced`),
    `_keep_pen(pen)` suppresses the one-shot `seed(cur)` so an already-closed `</think>` does NOT
    re-ban EOS; subsequent fresh runs (`n_choices > 1`) still reset cleanly on `seed()`."""
    from engine import kvpool

    # 1) Direct `_keep_pen` on standalone InThinkBan and LogitChain([PenaltyState, InThinkBan])
    for make_pen in (
        lambda: G.InThinkBan((EOS, EOS2), think_end=THINK_END, in_think=True),
        lambda: G.LogitChain([PenaltyState(PenaltySpec(bias={5: 2.0}), VOCAB, "cpu"),
                              G.InThinkBan((EOS, EOS2), think_end=THINK_END, in_think=True)]),
    ):
        pen = make_pen()
        ban = pen.procs[-1] if isinstance(pen, G.LogitChain) else pen
        pen.seed([1, 2, THINK_OPEN])
        assert ban.thinking
        pen.commit([5, THINK_END, 7])
        assert not ban.thinking

        # Resume after PoolFull: `_keep_pen` suppresses the single `seed(prompt + produced)` call
        srv_app._keep_pen(pen)
        pen.seed([1, 2, THINK_OPEN, 5, THINK_END, 7])
        assert not ban.thinking, "recompute resume must NOT re-enter thinking after </think>"
        row = torch.zeros(VOCAB)
        pen.apply_single(row)
        assert torch.isfinite(row[EOS]) and torch.isfinite(row[EOS2]), "EOS must stay allowed after resume"

        # Next fresh generation (`n_choices > 1` or reuse): `seed()` is restored and resets cleanly
        pen.seed([1, 2, THINK_OPEN])
        assert ban.thinking
        row2 = torch.zeros(VOCAB)
        pen.apply_single(row2)
        assert not torch.isfinite(row2[EOS])

    # 2) Full `Handler._recomputing` flow with real `kvpool.PoolFull` after `</think>` was emitted
    pen = G.InThinkBan((EOS,), think_end=THINK_END, in_think=True)
    prompt = torch.tensor([1, 2, THINK_OPEN], dtype=torch.long)
    calls = []

    def fake_make(cur, left):
        calls.append((cur.tolist(), left))
        pen.seed(cur.tolist())
        if len(calls) == 1:
            # First run emits reasoning, closes `</think>`, emits one answer token, then hits PoolFull
            for tok in (5, THINK_END, 7):
                pen.commit([tok])
                yield tok
            raise kvpool.PoolFull("full")
        # Resumed run: EOS must NOT be masked!
        row = torch.zeros(VOCAB)
        pen.apply_single(row)
        assert torch.isfinite(row[EOS]), "EOS was erroneously re-banned after _recomputing resume"
        pen.commit([EOS])
        yield EOS

    class _Adm:
        def release(self, cid): pass
        def first(self, cid, t): pass
        def hold(self, cid, t): pass

    class _Pool:
        admission = _Adm()
        def running(self): return 2

    class _FakeHandler:
        _mem_refusal = None
        def _par_admit(self, *a, **k): return True

    real_give = srv_app._kv_give_back_own
    srv_app._kv_give_back_own = lambda: 0
    try:
        out = list(srv_app.Handler._recomputing(
            _FakeHandler(), _Pool(), "c1", None, False, prompt, 16, None, fake_make, pen=pen,
        ))
    finally:
        srv_app._kv_give_back_own = real_give
    assert out == [5, THINK_END, 7, EOS] and len(calls) == 2
    assert calls[1] == ([1, 2, THINK_OPEN, 5, THINK_END, 7], 13)


def test_in_think_ban_active_flag_and_eng_picks_fastpath():
    ban = G.InThinkBan((EOS,), think_end=THINK_END, in_think=True)
    assert ban.active and srv_app._pen_active(ban)
    assert not srv_app._pen_active(None)

    # Chained with PenaltyState stays active even after `</think>` closes
    ps = PenaltyState(PenaltySpec(bias={5: 1.0}), VOCAB, "cpu")
    chain_with_pen = G.LogitChain([ps, G.InThinkBan((EOS,), think_end=THINK_END, in_think=True)])
    assert chain_with_pen.active and srv_app._pen_active(chain_with_pen)

    # Standalone InThinkBan and InThinkBan-only LogitChain turn inactive once `</think>` commits,
    # restoring the CUDA-graphed `eng.picks` argmax fast-path for the answer phase.
    chain_only_ban = G.LogitChain([G.InThinkBan((EOS,), think_end=THINK_END, in_think=True)])
    assert chain_only_ban.active
    ban.commit([THINK_END])
    chain_only_ban.commit([THINK_END])
    chain_with_pen.commit([THINK_END])
    assert not ban.active and not srv_app._pen_active(ban)
    assert not chain_only_ban.active and not srv_app._pen_active(chain_only_ban)
    assert chain_with_pen.active and srv_app._pen_active(chain_with_pen)


if __name__ == "__main__":
    import scriptmode
    scriptmode.run(globals())
