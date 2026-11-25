"""ENG-607 round 4 D5a: the lookup's price file and its corpus for a family on the generic serving object
(engine/methods/staircut.py `measure_prices`, `price_doc`, `PriceModel.from_doc`; engine/methods/serving/build.py
`price_path`, `prices`, `corpus_text`, `lookup_drafter`), on LingSante's tiny model (tests/families/lingsante.py)
and its host kernel group, in today's description and in window C's flip (MLA "split", SHARED "bank", STORED "tile").

  1  the document: a class its lowest context's prices, never falling with more rows; the plain step; `step_ms` the
     lowest class's last row; the file's own check refuses a count that is not ms     test_the_price_document
  2  the measurement through the object's verbs: one record a context, keyed by the object's `price_class`; contexts
     that do not rise, that grow into the next one, or whose last block leaves its class are refused; afterwards the
     object's next step equals a cold read of the same text to the bit (the measurement commits the text as served)
                                                                          test_the_measurement_before_and_after_the_flip
  3  `prices` writes the file `lookup_drafter` reads (`price_path`, the line it replaced); the load-time self-check
     must pass first                                                       test_the_file_is_the_one_the_cut_reads
  4  E4 on the CPU: with that price file and a corpus store in the model's tokenizer (its fingerprint), the lookup's
     drafted answers equal plain greedy answers token for token and every committed row's logits to the bit
     (largest log-probability gap 0), with drafts accepted, before and after the flip
                                                                          test_drafted_equals_plain_with_prices_and_corpus
  5  with LINGSANTE_CORPUS (a CORPUS folder holding the store built for the pack's tokenizer): the store records the
     pack's pinned tokenizer, `server.setup.corpus.pick` names it, the engine's loader takes it under that
     fingerprint, a lookup in it continues its own text, and `corpus_text` leaves its marks out
                                                                          test_the_built_store_for_the_pack

CPU, no Triton. Run: [LINGSANTE_CORPUS=<dir>] python tests/test_lookup_prices.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from engine.methods.passes.runtime import Runtime  # noqa: E402
from engine.methods.serving import build as B  # noqa: E402
from engine.methods.serving.serving import Serving  # noqa: E402
from engine.methods.staircut import PriceModel, measure_prices, price_doc  # noqa: E402
from engine.models.lingsante import describe as D  # noqa: E402
from engine.tokfp import fingerprint  # noqa: E402
from families import lingsante as FL  # noqa: E402

ML = 256
BEFORE = {"mla": "rows", "shared": "dense", "stored": "gemv"}
AFTER = {"mla": "split", "shared": "bank", "stored": "tile"}
#: the pack's tokenizer.json (tests/test_lingsante_serving.py PINNED)
PACK_TOKENIZER = "fb7864e20c56d0b76b9de42a845b2f072b33739552c180e9d6180860610904db"
_RT: dict = {}


def _text(n: int, seed: int = 0) -> list:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1, FL.VOCAB - 1, (n,), generator=g).tolist()


def _rt(form: dict) -> Runtime:
    key = tuple(sorted(form.items()))
    if key not in _RT:
        _RT[key] = Runtime(D.describe(FL.config(), FL.loaded(), "cpu", ML, **form), "cpu", ML)
    return _RT[key]


def _fam(form: dict, **over):
    return FL.family(describe=lambda L, max_len: D.describe(FL.config(), L, "cpu", max_len, **form), **over)


def _srv(form: dict, fam=None) -> Serving:
    return Serving(_rt(form), ML, fam or _fam(form), FL.config())


# ------------------------------------------------------------------ 1
def test_the_price_document():
    recs = [{"context": 100, "class": 4, "chain_ms": {1: 5.0, 2: 6.0, 3: 5.5, 4: 7.25}, "plain_ms": 4.5},
            {"context": 120, "class": 4, "chain_ms": {1: 9.0, 2: 9.0, 3: 9.0, 4: 9.0}, "plain_ms": 9.0},
            {"context": 900, "class": 8, "chain_ms": {1: 8.0, 2: 7.0, 3: 9.0, 4: 10.0}, "plain_ms": 7.5}]
    doc = price_doc(recs, "a note")
    assert doc["4"] == {"chain": {"1": 5.0, "2": 6.0, "3": 6.0, "4": 7.25}, "plain": {"1": 4.5}}, doc["4"]
    assert doc["8"]["chain"] == {"1": 8.0, "2": 8.0, "3": 9.0, "4": 10.0} and doc["8"]["plain"] == {"1": 7.5}
    assert doc["step_ms"] == 1.25 and doc["measured"] == "a note"
    pm = PriceModel.from_doc(doc)
    assert pm.prices(4, "chain", 4) == [0.0, 5.0, 6.0, 6.0, 7.25]
    assert pm.prior(1, "plain", 6) == 4.5 and pm.prior(1, "plain", 1000) == 7.5 and pm.prior(1, "plain", 0) == 4.5
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "f.json")
        with open(p, "w") as f:
            json.dump(doc, f)
        got = PriceModel.load(p, log=lambda *a: None)
        assert got.table == pm.table and got.step == pm.step == 1.25
    for bad in (0.0, -1.0, 20_000.0):
        try:
            PriceModel.from_doc({"0": {"chain": {"1": bad}}})
        except ValueError:
            continue
        raise AssertionError(f"{bad} ms taken")
    try:
        price_doc([], "")
    except ValueError:
        pass
    else:
        raise AssertionError("an empty measurement priced")
    return "monotone chains, the lowest context a class, step_ms 1.25, refusals"


# ------------------------------------------------------------------ 2
def _refused(fn, what: str) -> None:
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"{what} was not refused")


def _measure(form: dict) -> str:
    text = _text(240)
    srv = _srv(form)
    recs = measure_prices(srv, text, [20, 110], rows=6, reps=4, skip=1)
    assert [r["context"] for r in recs] == [20, 110]
    assert all(r["class"] == srv.price_class(r["context"]) for r in recs)
    assert recs[0]["end"] == 20 + 6 * 4 + 4 and recs[1]["end"] == 110 + 6 * 4 + 4
    for r in recs:
        assert sorted(r["chain_ms"]) == list(range(1, 7)) and r["plain_ms"] > 0
        assert all(r["chain_ms"][m] == r["verify_ms"][m] + r["commit_ms"][m] for m in range(1, 7))
    L = recs[-1]["end"]
    # the measurement committed text[:L] as served: the next step equals a cold read of it
    nxt = srv.forward(torch.tensor(text[L:L + 1]), start=L)
    cold = _srv(form)
    cold.forward(torch.tensor(text[:L]), start=0)
    ref = cold.forward(torch.tensor(text[L:L + 1]), start=L)
    assert torch.equal(nxt, ref), "the step after the measurement against a cold read"
    # refusals
    _refused(lambda: measure_prices(_srv(form), text, [110, 20], rows=2, reps=2, skip=1), "falling contexts")
    _refused(lambda: measure_prices(_srv(form), text, [20, 30], rows=6, reps=4, skip=1), "a context growing into the next")
    _refused(lambda: measure_prices(_srv(form), text, [20], rows=2, reps=1, skip=1), "no rep measured")
    _refused(lambda: measure_prices(_srv(form), text[:40], [20], rows=6, reps=4, skip=1), "a text too short")
    bordered = _fam(form, price_class=lambda n, cap: 0 if n < 64 else 64)
    _refused(lambda: measure_prices(_srv(form, bordered), text, [40], rows=6, reps=4, skip=1),
             "a block leaving its class")
    two = measure_prices(_srv(form, bordered), text, [20, 100], rows=4, reps=3, skip=1)
    assert [r["class"] for r in two] == [0, 64]
    doc = price_doc(two, "")
    assert sorted(k for k in doc if k.isdigit()) == ["0", "64"]
    return f"{form['mla']}: classes {[r['class'] for r in recs]}, ends {[r['end'] for r in recs]}, step equals cold"


def test_the_measurement_before_and_after_the_flip():
    return "; ".join(_measure(f) for f in (BEFORE, AFTER))


# ------------------------------------------------------------------ 3, 4
def _tokenizer_folder(d: str) -> str:
    """A checkpoint folder with a tokenizer.json of its own (its fingerprint keys the corpus store)."""
    from tokenizers import Tokenizer, models
    os.makedirs(d, exist_ok=True)
    Tokenizer(models.WordLevel(vocab={f"t{i}": i for i in range(FL.VOCAB)}, unk_token="t0")).save(
        os.path.join(d, "tokenizer.json"))
    return d


def test_the_file_is_the_one_the_cut_reads():
    real = B.ROOT
    with tempfile.TemporaryDirectory() as d:
        B.ROOT = d
        try:
            fam = _fam(BEFORE)
            path = _tokenizer_folder(os.path.join(d, "lingsante-pack"))
            doc, recs, info = B.prices(fam, path, ML, _text(240), [20, 110], rows=4, reps=3, skip=1, note="n",
                                       log=lambda *a: None, device="cpu")
            want = os.path.join(d, "ops", "prices", D.MODEL_ID, f"{D.MODEL_ID}-lingsante-pack.cpu.json")
            assert info["out"] == want == B.price_path(fam, path, "cpu") and os.path.isfile(want), info["out"]
            srv, _ = B.build(fam, path, ML, check=False, log=None)
            dr = B.lookup_drafter(srv, fam, path, None, log=lambda *a: None)
            assert dr.cut.prices.table == PriceModel.from_doc(doc).table and dr.cut.prices.step == doc["step_ms"]
            assert info["self_check"]["ok"] and info["rows"] == 4
            # a build whose load-time self-check failed is not priced (and nothing is written)
            real_build = B.build

            def failed(*a, **k):
                srv, info = real_build(*a, **k)
                return srv, {**info, "self_check": {**info["self_check"], "ok": False}}
            B.build = failed
            try:
                B.prices(fam, path, ML, _text(240), [20], rows=2, reps=2, skip=1, log=lambda *a: None,
                         device="cpu", out=os.path.join(d, "no.json"))
            except RuntimeError:
                assert not os.path.exists(os.path.join(d, "no.json"))
            else:
                raise AssertionError("a failed self-check was priced")
            finally:
                B.build = real_build
        finally:
            B.ROOT = real
    return f"{os.path.relpath(want, d)}: the cut's table is the file's; classes {[k for k in doc if k.isdigit()]}"


def _plain(s, prompt: list, n: int) -> tuple:
    s.restart()
    lg = s.forward(torch.tensor(prompt), start=0)
    out, rows = [int(lg[0, 0].argmax())], [lg[0, 0].clone()]
    while len(out) < n:
        lg = s.forward(torch.tensor([out[-1]]), start=len(prompt) + len(out) - 1)
        rows.append(lg[0, 0].clone())
        out.append(int(lg[0, 0].argmax()))
    return out, rows


def _drafted(s, d, prompt: list, n: int) -> tuple:
    """The server's round on one lane (tests/test_serving_generic.py `_drafted`), each committed token's logits row
    kept: the verify's row on the path, a plain step's row."""
    s.restart()
    d.reset()
    d.prime(list(prompt))
    lg = s.forward(torch.tensor(prompt), start=0)
    d.sync(list(prompt), s.hidden_post_norm[0], 0)
    pos, tok = len(prompt), int(lg[0, 0].argmax())
    out, rows, ctx, acc = [tok], [lg[0, 0].clone()], list(prompt) + [tok], 0
    d.observe([tok])
    while len(out) < n:
        tree = d.propose_tree(ctx, min(8, n - len(out)))
        if tree is None or tree.n_draft == 0:
            lg = s.forward(torch.tensor([tok]), start=pos)
            d.sync([tok], s.hidden_post_norm[0], pos)
            pos, tok = pos + 1, int(lg[0, 0].argmax())
            out.append(tok)
            rows.append(lg[0, 0].clone())
            ctx.append(tok)
            d.observe([tok])
            continue
        lgs = s.forward_tree(torch.tensor(tree.tokens), tree.parents, start=pos)
        picks = s.picks.tolist()
        path, node = [0], 0
        while True:
            nxt = [c for c in range(len(tree.tokens)) if tree.parents[c] == node and tree.tokens[c] == picks[node]]
            if not nxt:
                break
            node = nxt[0]
            path.append(node)
        new = [int(tree.tokens[i]) for i in path[1:]] + [int(picks[node])]
        s.commit_tree(path)
        d.sync([int(tree.tokens[i]) for i in path], s.hidden_post_norm[0, torch.tensor(path)], pos)
        pos += len(path)
        acc += len(path) - 1
        out += new
        rows += [lgs[i].clone() for i in path]
        ctx += new
        d.observe(new)
        tok = out[-1]
    return out[:n], rows[:n], acc


def _e4(form: dict, d: str) -> str:
    from tools.build_corpus import DOC_SEP, build_suffix_array, write_store
    fam = _fam(form)
    path = _tokenizer_folder(os.path.join(d, f"pack-{form['mla']}"))
    prompts = [_text(14, 10 + i) for i in range(4)]
    plain = [_plain(_srv(form, fam), p, 40) for p in prompts]
    # the store: each plain answer behind its prompt's tail (a copy ask), and unrelated text
    toks = []
    for p, (out, _) in zip(prompts, plain):
        toks += p[-6:] + out + [DOC_SEP]
    toks += _text(300, 99) + [DOC_SEP]
    toks = np.array(toks, dtype=np.int32)
    store = os.path.join(d, f"corpus-{form['mla']}")
    write_store(store, toks, build_suffix_array(toks, 8), {"max_order": 8, "tokenizer_sha256": fingerprint(path)})
    B.prices(fam, path, ML, _text(240), [20, 110], rows=8, reps=3, skip=1, log=lambda *a: None, device="cpu")
    srv, info = B.build(fam, path, ML, log=None)
    assert info["self_check"]["ok"]
    dr = B.lookup_drafter(srv, fam, path, store, log=lambda *a: None)
    assert dr.ngram.corpus is not None and dr.cut.prices.table, "the store and the price file are read"
    accepted, gap = 0, 0.0
    for p, (want, want_rows) in zip(prompts, plain):
        got, rows, acc = _drafted(srv, dr, p, 40)
        assert got == want, (got, want)
        assert all(torch.equal(a, b) for a, b in zip(rows, want_rows)), "a committed row's logits"
        gap = max(gap, max(float((torch.log_softmax(a.double(), -1)[t] - torch.log_softmax(b.double(), -1)[t]).abs())
                           for a, b, t in zip(rows, want_rows, want)))
        accepted += acc
    assert gap == 0.0 and accepted > 0, (gap, accepted)
    return f"{form['mla']}: {len(prompts)} of {len(prompts)} equal, {accepted} drafted tokens accepted, gap {gap}"


def test_drafted_equals_plain_with_prices_and_corpus():
    real = B.ROOT
    with tempfile.TemporaryDirectory() as d:
        B.ROOT = d
        try:
            return "; ".join(_e4(f, d) for f in (BEFORE, AFTER))
        finally:
            B.ROOT = real


# ------------------------------------------------------------------ 5
def test_the_built_store_for_the_pack():
    corpus = os.environ.get("LINGSANTE_CORPUS")
    if not corpus:
        return "skipped: LINGSANTE_CORPUS names no CORPUS folder"
    from engine.drafters.ngram import NgramDrafter
    from server.setup import corpus as lc
    store = lc.store_dir(corpus, PACK_TOKENIZER)
    with open(os.path.join(store, "meta.json")) as f:
        meta = json.load(f)
    assert meta["tokenizer_sha256"] == PACK_TOKENIZER and meta["max_order"] == 8
    assert lc.pick(corpus, PACK_TOKENIZER) == store and not lc.needs_build(corpus, PACK_TOKENIZER)[0]
    ng = NgramDrafter(corpus_path=store, tokenizer_sha=PACK_TOKENIZER, min_order=3, max_depth=16, min_corpus_order=8)
    assert ng.corpus is not None and ng.corpus.n == meta["n_tokens"]
    toks = np.load(os.path.join(store, "tokens.npy"), mmap_mode="r")
    seps = int((np.asarray(toks) >= meta["doc_sep"]).sum())
    text = B.corpus_text(store, 1 << 21)
    head = [int(t) for t in np.asarray(toks[:1 << 22]) if t < meta["doc_sep"]][:1 << 21]
    assert len(text) == 1 << 21 and text == head and max(text) < meta["doc_sep"]
    # a lookup in the store continues its own text: 8 tokens of context from inside its first document
    ctx, want = text[1000:1008], text[1008:1012]
    n, at = ng.corpus.lookup(ctx, 8)
    assert n == 8 and want in [ng.corpus.continuation(p, 4) for p in at], (n, want)
    chain = ng.propose(text[1000:1016], 4)
    other = NgramDrafter(corpus_path=store, tokenizer_sha="0" * 64, min_order=3, max_depth=16, min_corpus_order=8)
    assert other.corpus is None, "a store of another tokenizer was read"
    return (f"{meta['n_tokens']:,} tokens ({seps:,} document marks) under {os.path.basename(store)}, picked; another "
            f"tokenizer's engine skips it; a lookup at 1000 finds its own continuation; a proposal {chain}")


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted((k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)):
        try:
            print(f"PASS {name}: {fn()}", flush=True)
        except Exception as exc:                                    # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"FAIL {name}: {type(exc).__name__}: {exc}", flush=True)
            fails += 1
    print(f"{fails} failed")
    sys.exit(1 if fails else 0)
