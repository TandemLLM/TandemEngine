"""ENG-603: LingSante-3.1-air-VL's serving data (engine/models/lingsante/spec.py) against the pack's own tokenizer and
chat template.

Without the pack's files: the spec, and a turn's calls in the template's own arg-key form (a newline after the name,
before each tag and before the closer) read by the server's parser, whole and streamed. With LINGSANTE_TOKENIZER (a
directory with the pack's tokenizer.json, tokenizer_config.json, chat_template.jinja and generation_config.json; the
files are pinned by sha256 below):

  1  the files are the pinned ones; the stop ids are 156892 and 156895, the server's stop set is both, and every
     turn the template writes ends with 156895                            test_the_packs_files_and_stop_ids
  2  a conversation with tools, an earlier turn's reasoning and calls, the results, a later system message and a
     new question: the server's prompt (the request's checks, build_prompt, with and without the segment cache)
     equals apply_chat_template on the vendor's messages token for token, in both thinking modes, with the
     reasoning sent back as `reasoning_content` and as tags in the content; the template's default
     `preserve_thinking` (true) is the one in force, and a client's own value reaches the template
                                                                          test_the_servers_prompt_is_the_templates
  3  a turn as the model writes it (the template's own form): the server's probe of the next prompt finds the whole
     turn in it, and the turn as the server hands it out, sent back, renders as the vendor's messages do, in both
     modes and both reasoning formats, over two turns and the next question; thinking off, a turn of two calls
     comes back with two newlines before its first call (`OFF_CALLS_GAP`, the server's split)
                                                                          test_a_turn_sent_back_is_the_next_prompt
  4  a budget's forced close is `</think>` alone, the next text is the answer; a close as the first token ends the
     block with nothing counted                                           test_the_close_is_one_token
  5  the calls as the model's ids: the server's decode keeps the tags; read whole and streamed
                                                                          test_the_models_call_ids_read_as_arg_key

CPU. Run: LINGSANTE_TOKENIZER=<dir> python tests/test_lingsante_serving.py
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.models.adapter import EffortSpec, PromptSpec, ReasoningSpec, ServeSpec  # noqa: E402
from engine.models.lingsante.spec import SPEC  # noqa: E402
from server.api import toolformats  # noqa: E402
from server.api.toolcall import ToolCallBuffer, parse_tool_calls  # noqa: E402

DIR = os.environ.get("LINGSANTE_TOKENIZER")
#: the pack's files at 0xBakeer/TandemLLM-LingSante-3.1-air-VL-EXL3-4.05@1de63c93, each equal to the release's
#: (inclusionAI/LingSante-3.1-air-VL@1f398c93)
PINNED = {
    "tokenizer.json": "fb7864e20c56d0b76b9de42a845b2f072b33739552c180e9d6180860610904db",
    "tokenizer_config.json": "d02c33b42bb4c7ed9105c9e9bf8c86015f891495d94e80226d45fc1d6c4fb2ed",
    "chat_template.jinja": "fd66bf8be84867216333138a6bc64deb8f88e57c9e4d0ff34aba12b37e0e3658",
    "generation_config.json": "cb4256a3513dc362a0c36a454fe20f716873cf462adcd5ac394f43aec165c395",
}
SKIP = (None if DIR and all(os.path.isfile(os.path.join(DIR, f)) for f in PINNED)
        else "skipped: LINGSANTE_TOKENIZER names no directory with the pack's tokenizer, template and generation")

EOT, ROLE_END, OPEN, CLOSE = 156892, 156895, 156903, 156904
TOOLS = [{"type": "function", "function": {"name": "write_file", "parameters": {"type": "object", "properties": {
    "path": {"type": "string"}, "content": {"type": "string"}, "n": {"type": "integer"}},
    "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}}}]
TYPES = {"write_file": {"path": frozenset({"string"}), "content": frozenset({"string"}), "n": frozenset({"integer"})},
         "get_time": {}}
ARGS = {"path": "a.txt", "content": "line 1\nline <2>", "n": 3}
WANT = [("write_file", ARGS), ("get_time", {})]
#: the two calls as the template writes them (its tool-call loop) and as the model is taught to write them
CALL = ("<tool_call>write_file\n<arg_key>path</arg_key>\n<arg_value>a.txt</arg_value>\n<arg_key>content</arg_key>\n"
        "<arg_value>line 1\nline <2></arg_value>\n<arg_key>n</arg_key>\n<arg_value>3</arg_value>\n</tool_call>\n"
        "<tool_call>get_time\n</tool_call>")
R1 = "The user wants a file written and the time. I write it, then ask the clock."
R2 = "Both calls returned: the file is written and it is noon."
A2 = "Done. It is 12:00."
SYSTEM2 = "From now on answer in German."


def _conversation(form: str, thinking: bool = True) -> list:
    """The conversation in the vendor's form (`vendor`: arguments as objects, the reasoning as `reasoning_content`),
    as an OpenAI client sends it back (`client`: arguments as JSON text, call ids) or as one that keeps the
    reasoning as tags in the content (`tags`). Thinking off: the model's turns hold no reasoning."""
    r1, r2 = (R1, R2) if thinking else ("", "")

    def call(i, name, args):
        if form == "vendor":
            return {"type": "function", "function": {"name": name, "arguments": args}}
        return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}

    def turn(r, content, calls=None):
        m = {"role": "assistant", "content": content}
        if form == "tags" and r:
            m["content"] = f"<think>{r}</think>{content}"
        elif r:
            m["reasoning_content"] = r
        if calls:
            m["tool_calls"] = calls
        return m

    tool = (lambda i, text: {"role": "tool", "tool_call_id": f"c{i}", "content": text}) if form != "vendor" else \
        (lambda i, text: {"role": "tool", "content": text})
    return [{"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Write a.txt, then tell me the time."},
            turn(r1, "", [call(1, "write_file", ARGS), call(2, "get_time", {})]),
            tool(1, "ok"), tool(2, "12:00"),
            turn(r2, A2),
            {"role": "system", "content": SYSTEM2},
            {"role": "user", "content": "Danke. Und jetzt?"}]


def _calls(calls) -> list:
    return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls]


def _read_text(text: str) -> str:
    """The calls in `text` read by the server's parser, whole and streamed in pieces of 1, 2, 5 and all characters."""
    fmt = toolformats.get(SPEC.tool_format)
    content, calls = parse_tool_calls(fmt.rewrite("Writing it.\n" + text, eos=True), eos=True, types=TYPES)
    assert _calls(calls) == WANT and content.strip() == "Writing it.", (calls, content)
    for size in (1, 2, 5, len(text)):
        b = ToolCallBuffer(names=["write_file", "get_time"], types=TYPES, fmt=fmt)
        out = ""
        for i in range(0, len(text), size):
            out += "".join(b.feed(text[i:i + size]))
            b.drain_deltas()
        left, _ = b.finish(eos=True)
        assert _calls(b.calls) == WANT and not (out + left).strip(), (size, b.calls, out, left)
    return f"{len(calls)} calls"


def test_the_spec():
    assert SPEC.tool_format == "argkey" and SPEC.call_wrapper == () and SPEC.side_slots
    assert SPEC.reasoning == ReasoningSpec(close="</think>") and not SPEC.reasoning.opens_itself
    assert SPEC.reasoning.off_note is None and SPEC.reasoning.effort == EffortSpec()
    assert SPEC.prompt == PromptSpec(system_first=False) and SPEC != ServeSpec()
    assert toolformats.get(SPEC.tool_format).name == "argkey"
    own = (SPEC.tool_format, SPEC.reasoning.opens_itself, SPEC.prompt.system_first, SPEC.side_slots)
    assert own == ("argkey", False, False, True), own      # tests/test_modelspec.py's own-spec entry, once registered
    return f"own spec {own}, close {SPEC.reasoning.close!r}"


def test_the_templates_call_form_reads_as_arg_key():
    return _read_text(CALL) + " in the template's form, whole and streamed in pieces of 1, 2, 5 and all characters"


# ------------------------------------------------------------------ with the pack's files

def _tok():
    from transformers import AutoTokenizer
    with contextlib.redirect_stderr(io.StringIO()):
        return AutoTokenizer.from_pretrained(DIR)


def _ids(enc) -> list:
    return list(enc["input_ids"] if hasattr(enc, "keys") else enc)


def _ref(tok, msgs, **kw) -> list:
    return _ids(tok.apply_chat_template(msgs, add_generation_prompt=True, **kw))


def _server(tok, segments: bool):
    """The server's module state with the fake engine (the request path's own code), the pack's tokenizer, its
    generation config's stop ids and this family's spec."""
    from server import app, fake_engine
    from server.tokcache import SegmentCache
    a = app.parser().parse_args(["--fake-engine", "--fake-tps", "200000", "--max-len", "65536"])
    app.STATE.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        fake_engine.load(app, a)
    app.STATE.update(tok=tok, spec=SPEC, segments=SegmentCache(tok) if segments else None,
                     cfg_eos=json.load(open(os.path.join(DIR, "generation_config.json"))).get("eos_token_id"))
    return app


def _served(app, body: dict, whole: bool = False) -> list:
    """The prompt ids the server builds for `body`, after the request's own checks (the handler's order)."""
    from server import compat
    body = copy.deepcopy(body)
    compat.request_shape(body, True, system_first=app._spec().prompt.system_first)
    client = app.thinking_mod.read(body, app._effort_caps())
    if whole:
        ids, kind, _ = app.build_prompt(body, client)
        assert kind == "chat"
        return [int(t) for t in ids.tolist()]
    return list(app.build_prompt(body, client, count="ids"))


def test_the_packs_files_and_stop_ids():
    if SKIP:
        return SKIP
    for f, sha in PINNED.items():
        got = hashlib.sha256(open(os.path.join(DIR, f), "rb").read()).hexdigest()
        assert got == sha, (f, got)
    tok = _tok()
    gen = json.load(open(os.path.join(DIR, "generation_config.json")))
    assert gen["eos_token_id"] == [EOT, ROLE_END], gen
    assert tok.convert_ids_to_tokens([EOT, ROLE_END]) == ["<|endoftext|>", "<|role_end|>"]
    assert tok.eos_token_id == ROLE_END and tok.convert_tokens_to_ids(["<think>", "</think>"]) == [OPEN, CLOSE]
    app = _server(tok, False)
    assert app.eos_ids({}) == {EOT, ROLE_END}, app.eos_ids({})
    msgs = _conversation("vendor")
    ids = _ids(tok.apply_chat_template(msgs, tools=TOOLS, enable_thinking=True))
    # one end a turn: the system turn, each message but the two tool results (one observation turn) and the second
    # system message (its own turn)
    assert ids.count(ROLE_END) == len(msgs) - 1 and ids[-1] == ROLE_END and EOT not in ids, ids.count(ROLE_END)
    return f"pinned files; stop ids {sorted(app.eos_ids({}))}; {ids.count(ROLE_END)} turns, each ends {ROLE_END}"


def test_the_servers_prompt_is_the_templates():
    if SKIP:
        return SKIP
    tok = _tok()
    seen = []
    for thinking in (True, False):
        want = _ref(tok, _conversation("vendor", thinking), tools=TOOLS, enable_thinking=thinking)
        text = tok.decode(want, skip_special_tokens=False)
        assert (want[-1] == OPEN and want[-2] != CLOSE) if thinking else want[-2:] == [OPEN, CLOSE], want[-3:]
        assert ("detailed thinking on" if thinking else "detailed thinking off") in text
        assert f"<role>SYSTEM</role>{SYSTEM2}<|role_end|>" in text, "the later system message, in place"
        if thinking:
            assert f"<think>{R1}</think><tool_call>" in text and f"<think>{R2}</think>{A2}" in text, text
        # the template's default keeps the earlier turns' reasoning; false drops it before the last question
        dropped = _ref(tok, _conversation("vendor", thinking), tools=TOOLS, enable_thinking=thinking,
                       preserve_thinking=False)
        assert (dropped != want) == thinking and R1 not in tok.decode(dropped)
        for segments in (False, True):
            app = _server(tok, segments)
            for form in ("client", "tags"):
                if form == "tags" and not thinking:
                    continue
                body = {"messages": _conversation(form, thinking), "tools": TOOLS,
                        "chat_template_kwargs": {"enable_thinking": thinking}}
                got = _served(app, body)
                assert got == want, (thinking, segments, form, _first_diff(tok, got, want))
                assert _served(app, body, whole=True) == want, (thinking, segments, form, "the tensor path")
                # the template has no effort levels: an effort word changes nothing
                for effort in ("low", "xhigh"):
                    assert _served(app, dict(body, reasoning_effort=effort)) == want, effort
                # a client's own preserve_thinking reaches the template
                off = dict(body, chat_template_kwargs={"enable_thinking": thinking, "preserve_thinking": False})
                assert _served(app, off) == dropped, (thinking, segments, form, "preserve_thinking false")
                seen.append(f"{'on' if thinking else 'off'}/{'seg' if segments else 'whole'}/{form}")
        # thinking off by the request's own word (no chat_template_kwargs) is the same prompt
        if not thinking:
            app = _server(tok, False)
            assert _served(app, {"messages": _conversation("client", False), "tools": TOOLS,
                                 "reasoning_effort": "none"}) == want
    return f"{len(seen)} renders equal to apply_chat_template: {', '.join(seen)}"


def _first_diff(tok, a: list, b: list) -> str:
    i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
    lo = max(0, i - 8)
    return f"at {i} of {len(a)}/{len(b)}: {tok.decode(a[lo:i + 8])!r} vs {tok.decode(b[lo:i + 8])!r}"


def _generated(tok, msgs: list, k: int, thinking: bool) -> list:
    """The ids of the model's turn `msgs[k]` as the template writes it: the render through it, past the render of
    what came before with the generation prompt."""
    before = tok.apply_chat_template(msgs[:k], tools=TOOLS, enable_thinking=thinking, add_generation_prompt=True,
                                     tokenize=False)
    through = tok.apply_chat_template(msgs[:k + 1], tools=TOOLS, enable_thinking=thinking, tokenize=False)
    assert through.startswith(before) and through.endswith("<|role_end|>"), (before[-40:], through[-80:])
    return list(tok(through[len(before):], add_special_tokens=False).input_ids)


def _reply(app, tok, body: dict, client, prompt: list, gen: list, fmt: str) -> dict:
    """The model's turn as the client gets it back, built as the server's own probe builds it (server/app.py
    `_next_rows`): the text through the first `</think>`, the calls parsed from the rest (typed by the request's
    schemas, as the handler reads them), the split in `fmt`."""
    from server import compat
    from server.stream import off_full, opens_think, split_full
    in_think = opens_think(tok.decode(prompt[-8:], skip_special_tokens=False))
    text = tok.decode(gen, skip_special_tokens=True)
    head, answer = app._reasoning_head(text, in_think)
    calls = []
    if body.get("tools") and compat.tool_choice(body)[0] != "none":
        ended = bool(gen) and gen[-1] in app.eos_ids(body)
        answer, calls = parse_tool_calls(app.rewrite_native(answer, app._tool_format(), eos=ended), eos=ended,
                                         types=app.schema_types(body["tools"]))
    off_mode = bool(client.off) and not in_think
    moved = off_full(head + answer, fmt) if off_mode else None
    content, reasoning = moved if moved is not None else split_full(
        head + answer, fmt, in_think=in_think, self_open=SPEC.reasoning.opens_itself or off_mode)
    m = {"role": "assistant", "content": content or ""}
    if calls:
        m["tool_calls"] = [dict(c, id=f"c{i + 1}") for i, c in enumerate(calls)]
    if reasoning:
        m["reasoning_content"] = reasoning
    return m


def _vendor(msgs: list) -> list:
    """Messages a client sends, in the vendor's form: a call's arguments as an object, no ids."""
    out = []
    for m in copy.deepcopy(msgs):
        m.pop("tool_call_id", None)
        if m.get("tool_calls"):
            m["tool_calls"] = [{"type": "function", "function": {"name": c["function"]["name"],
                                                                 "arguments": json.loads(c["function"]["arguments"])}}
                               for c in m["tool_calls"]]
        out.append(m)
    return out


#: thinking off, a turn of two calls: the server's split (server/stream.py `split_full`, the text as is when the
#: prompt opened no block) hands the newline between the calls out as the content; the template writes that content
#: and then a newline before the first call (`loop.first and content`), so the copy holds two newlines the model did
#: not write, at the prompt's end. Shared server behaviour, not this family's data; the end anchor parts there
OFF_CALLS_GAP = 2


def test_a_turn_sent_back_is_the_next_prompt():
    """Each model turn of the conversation, as the template writes it, after the server's prompt for it, in both
    thinking modes and in the two reasoning formats a client sends back (`reasoning_content`; `tags`, the server's
    default, the reasoning in the content):

      - the turn as the server hands it out (reasoning, content, typed calls), sent back with what follows, gives a
        next prompt equal to apply_chat_template's of the same messages, and to the vendor's conversation where the
        handed-out turn is the vendor's
      - the server's own probe of the next prompt (`_next_rows`, what the end anchor is kept by) finds the whole turn
        in it, and the next prompt holds the turn's ids where the model wrote them; one exception, `OFF_CALLS_GAP`"""
    if SKIP:
        return SKIP
    from server import compat
    tok = _tok()
    app = _server(tok, True)
    out = []
    for thinking in (True, False):
        vendor, client = _conversation("vendor", thinking), _conversation("client", thinking)
        for fmt in (("reasoning_content", "tags") if thinking else ("reasoning_content",)):
            sent, prev, gap, drift = [], None, 0, 0  # what the client sends back; the last prompt and turn
            for k in (2, 5, len(vendor)):            # the two model turns, then the next question
                body = {"messages": sent + copy.deepcopy(client[len(sent):k]), "tools": TOOLS,
                        "chat_template_kwargs": {"enable_thinking": thinking}}
                prompt = _served(app, body)
                want = _ref(tok, _vendor(body["messages"]), tools=TOOLS, enable_thinking=thinking)
                assert prompt == want, (thinking, fmt, k, _first_diff(tok, prompt, want))
                if not drift:                        # every handed-out turn so far is the vendor's
                    assert prompt == _ref(tok, vendor[:k], tools=TOOLS, enable_thinking=thinking), (thinking, fmt, k)
                if prev is not None:
                    p0, g0 = prev
                    assert prompt[:len(p0)] == p0, (thinking, fmt, k, "the turn's prompt moved")
                    if gap:
                        assert tok.decode(prompt[len(p0):len(p0) + gap]) == "\n" * gap, (thinking, k, "the gap")
                    assert prompt[len(p0) + gap:len(p0) + gap + len(g0)] == g0, (thinking, fmt, k, "the turn moved")
                if k == len(vendor):
                    break
                gen = _generated(tok, vendor, k, thinking)
                assert gen[-1] == ROLE_END and ROLE_END in app.eos_ids(body), "the turn ends on a stop id"
                body_c = copy.deepcopy(body)
                compat.request_shape(body_c, True, system_first=app._spec().prompt.system_first)
                cl = app.thinking_mod.read(body_c, app._effort_caps())
                pos, why = app._next_rows((body_c, cl, 0, fmt), prompt + gen, len(prompt))
                msg = _reply(app, tok, body_c, cl, prompt, gen, fmt)
                gap = OFF_CALLS_GAP if not thinking and len(msg.get("tool_calls", [])) > 1 else 0
                drift += gap
                if gap:
                    assert msg["content"] == "\n" and (pos, why) == (len(prompt), "it parts at the prompt end"), \
                        (msg["content"], pos, why)
                else:
                    assert (pos, why) == (len(prompt) + len(gen), "it holds the whole answer"), \
                        (thinking, fmt, k, pos, why)
                    if fmt == "reasoning_content":
                        assert msg["content"] == vendor[k]["content"], (msg, vendor[k])
                if fmt == "reasoning_content":
                    assert msg.get("reasoning_content", "") == vendor[k].get("reasoning_content", ""), (msg, vendor[k])
                assert _calls(msg.get("tool_calls", [])) == [(c["function"]["name"], c["function"]["arguments"])
                                                            for c in vendor[k].get("tool_calls", [])], msg
                sent, prev = body["messages"] + [msg], (prompt, gen)
                out.append(f"{'on' if thinking else 'off'}/{fmt}/{k}: {len(gen)}{f' +{gap} newlines' if gap else ''}")
    return "the turn stands in the next prompt (mode/format/turn: ids): " + ", ".join(out)


def test_the_close_is_one_token():
    if SKIP:
        return SKIP
    from engine.spec import ThinkBudget
    from server.stream import Detokenizer, Reasoning
    tok = _tok()
    prompt = _ref(tok, [{"role": "user", "content": "What is 2 + 2?"}], enable_thinking=True)
    assert prompt[-1] == OPEN
    tb = ThinkBudget(tok, 4, phrase=SPEC.reasoning.close).start(prompt)
    assert tb.inside and list(tb.close_ids) == [CLOSE], tb.close_ids
    reasoning, answer = "The user asks for 2 + 2. That is", "2 + 2 = 4."
    r = tok(reasoning, add_special_tokens=False).input_ids
    tb.observe(r)
    tb.observe(list(tb.close_ids))
    assert tb.done and not tb.inside
    a = tok(answer, add_special_tokens=False).input_ids
    split = Reasoning("reasoning_content", in_think=True)
    det = Detokenizer(lambda s: tok.decode(s, skip_special_tokens=True))
    ids, out = [], []
    for t in r + [CLOSE] + a + [ROLE_END]:
        ids.append(t)
        out += split.push(det.push(ids))
    out += split.push(det.flush(ids)) + split.finish()
    got = {f: "".join(t for k, t in out if k == f) for f in ("reasoning", "content")}
    assert got == {"reasoning": reasoning, "content": answer}, got
    # SRV-955: a close as the model's first token ends the block with nothing counted
    tb = ThinkBudget(tok, 1, phrase=SPEC.reasoning.close).start(prompt)
    assert tb.closes_in([CLOSE]) and not tb.closes_in(a)
    tb.observe([CLOSE])
    tb.observe(a + [ROLE_END])
    assert tb.done and tb.n == 0 and not tb.hit
    return f"forced close {[CLOSE]} ({SPEC.reasoning.close}); a first-token close counted 0"


def test_the_models_call_ids_read_as_arg_key():
    """The two calls in the template's form as the model's ids: the server's decode (`skip_special_tokens=True`)
    keeps the tags, and the text reads as the calls whole and streamed a token, two and five tokens at a time."""
    if SKIP:
        return SKIP
    tok = _tok()
    ids = tok(CALL, add_special_tokens=False).input_ids
    tags = tok.convert_tokens_to_ids(["<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>",
                                      "</arg_value>"])
    assert ids[0] == tags[0] and ids[-1] == tags[1] and all(t in ids for t in tags), ids
    assert tok.decode(ids, skip_special_tokens=True) == CALL
    _read_text(tok.decode(ids, skip_special_tokens=True))
    fmt = toolformats.get(SPEC.tool_format)
    for size in (1, 2, 5, len(ids)):
        b = ToolCallBuffer(names=["write_file", "get_time"], types=TYPES, fmt=fmt)
        out, sent = "", ""
        for i in range(size, len(ids) + size, size):
            now = tok.decode(ids[:i], skip_special_tokens=True)
            out += "".join(b.feed(now[len(sent):]))
            sent = now
            b.drain_deltas()
        left, _ = b.finish(eos=True)
        assert _calls(b.calls) == WANT and not (out + left).strip(), (size, b.calls, out, left)
    return f"{len(ids)} ids, the six tags one id each; two calls whole and streamed in 1, 2, 5 and all ids"


if __name__ == "__main__":
    fails = 0
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        try:
            print(f"  {name:<56} ok   {fn() or ''}")
        except AssertionError as e:
            fails += 1
            print(f"  {name:<56} FAIL {e}")
    print(f"{len(tests) - fails} passed" + (f", {fails} FAILED" if fails else ""))
    sys.exit(1 if fails else 0)
