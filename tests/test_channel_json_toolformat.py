"""Unit & contract tests for `channel_json` ToolFormat and Inkling 2 thinking/text channel translation."""

from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from engine.models.inkling2.tokenizer import translate_channel_text  # noqa: E402
from server.api import toolformats  # noqa: E402
from server.api.toolcall import ToolCallBuffer, call_format, diagnose, parse_tool_calls  # noqa: E402
from server.api.toolformats.channel_json import (  # noqa: E402
    ChannelJsonCalls,
    INVOKE_TAG,
    MSG_CLOSE,
    MSG_OPEN,
    channel_json_calls,
    rewrite_channel_json,
)
from server.stream import Reasoning  # noqa: E402

SAMPLE = (
    f"Sure."
    f"{MSG_OPEN}write_file{INVOKE_TAG}"
    f'{{"name": "write_file", "args": {{"path": "/a b.txt", "content": "hi\\n  there", "n": 3}}}}'
    f"{MSG_CLOSE}"
    f"{MSG_OPEN}get_time{INVOKE_TAG}"
    f'{{"name": "get_time", "args": {{}}}}'
    f"{MSG_CLOSE}"
)


def test_discovery_and_rewrite():
    fmt = toolformats.get("channel_json")
    assert fmt.name == "channel_json" and fmt.joins_documents is True
    rew = fmt.rewrite(SAMPLE, eos=True)
    content, calls = parse_tool_calls(rew, eos=True)
    assert content == "Sure.", content
    assert [c["function"]["name"] for c in calls] == ["write_file", "get_time"]
    assert json.loads(calls[0]["function"]["arguments"]) == {"path": "/a b.txt", "content": "hi\n  there", "n": 3}
    assert json.loads(calls[1]["function"]["arguments"]) == {}


def test_stream_rewriter_piece_invariance():
    want = rewrite_channel_json(SAMPLE, eos=True)
    for size in (1, 2, 5, 13, len(SAMPLE)):
        rw = ChannelJsonCalls()
        got = "".join(rw.feed(SAMPLE[i:i + size]) for i in range(0, len(SAMPLE), size)) + rw.finish(eos=True)
        assert got == want, (size, got, want)


def test_malformed_and_incomplete_fallback():
    bad = f"{MSG_OPEN}write_file{INVOKE_TAG}{{not json{MSG_CLOSE}"
    assert channel_json_calls("write_file", "{not json") is None
    assert rewrite_channel_json(bad, eos=True) == bad
    open_only = f"{MSG_OPEN}write_file{INVOKE_TAG}{{\"name\": \"write_file\""
    assert rewrite_channel_json(open_only, eos=False) == open_only
    # Non-tool channel headers pass through cleanly without getting stuck
    thinking = "<|message_model|><|content_thinking|>plan<|end_message|><|message_model|><|content_text|>Hello"
    rw = ChannelJsonCalls()
    out = "".join(rw.feed(thinking[i:i + 3]) for i in range(0, len(thinking), 3)) + rw.finish(eos=True)
    assert out == thinking, out


def test_toolcall_buffer_and_metadata():
    fmt = toolformats.get("channel_json")
    for size in (1, 2, 7, len(SAMPLE)):
        rw = fmt.stream_rewriter()
        buf = ToolCallBuffer(names=["write_file", "get_time"], fmt="channel_json")
        out_txt = ""
        for i in range(0, len(SAMPLE), size):
            out_txt += "".join(buf.feed(rw.feed(SAMPLE[i:i + size])))
        out_txt += "".join(buf.feed(rw.finish(eos=True)))
        left, _ = buf.finish(eos=True)
        out_txt += left
        assert out_txt == "Sure.", (size, out_txt)
        assert [c["function"]["name"] for c in buf.calls] == ["write_file", "get_time"]

    line = call_format("channel_json", "read", "filePath")
    assert "read" in line and "filePath" in line and "NAME" not in line and "KEY" not in line
    assert fmt.open_call_name(f"write_file{INVOKE_TAG}{{\"name\": \"write_file\"") == "write_file"
    assert "malformed" in diagnose(f"write_file{INVOKE_TAG}{{bad", "channel_json")

    # Open buffer inspection, drop_open, cut, and monotonic _close_scan for ArgLoopGuard
    rw = ChannelJsonCalls()
    assert rw.open_len() is None and rw.open_text() is None and rw.drop_open() is False
    assert rw.feed("Prefix " + MSG_OPEN + "bash" + INVOKE_TAG + '{"name":"bash","args":{"command":"') == "Prefix "
    assert rw.open_len() == len("bash" + INVOKE_TAG + '{"name":"bash","args":{"command":"')
    assert rw.open_text().startswith("bash" + INVOKE_TAG)
    assert fmt.open_call_name(rw.open_text()) == "bash"
    prev_scan = rw._close_scan
    for _ in range(10):
        assert rw.feed("orb.mesh.position.x = orb.mesh.position.x;\n") == ""
        assert rw._close_scan >= prev_scan
        prev_scan = rw._close_scan
    assert rw._close_scan > 300
    assert rw.drop_open() is True
    assert rw.open_len() is None and rw.open_text() is None and rw._close_scan == 0
    assert rw.finish(eos=False) == ""
    rw.feed(MSG_OPEN + "bash" + INVOKE_TAG + '{"name":"bash"')
    rw.cut()
    assert rw.open_len() is None and rw.finish(eos=False) == ""


def test_channel_reasoning_translation():
    raw = (
        "<|message_model|><|content_thinking|>step 1\nstep 2<|end_message|>"
        "<|message_model|><|content_text|>Answer!<|end_message|><|content_model_end_sampling|>"
    )
    tr = translate_channel_text(raw)
    assert tr == "<think>step 1\nstep 2</think>Answer!", tr
    r = Reasoning("reasoning_content", in_think=False, self_open=True)
    events = r.push(tr) + r.finish()
    assert "".join(t for k, t in events if k == "reasoning") == "step 1\nstep 2"
    assert "".join(t for k, t in events if k == "content") == "Answer!"


def test_inkling2_stateful_detokenizer_and_think_budget():
    """End-to-end streaming + batch + ThinkBudget regression for all Inkling 2 channel interleavings."""
    from types import SimpleNamespace
    from engine.models.inkling2.tokenizer import (
        CONTENT_TEXT,
        CONTENT_THINK,
        END_MSG,
        END_SAMPLE,
        INVOKE_TAG as TOK_INVOKE,
        MSG_MODEL,
        Inkling2Tokenizer,
    )
    from engine.spec import ThinkBudget

    SPECIAL = {
        MSG_MODEL: 200001,
        CONTENT_TEXT: 200004,
        END_SAMPLE: 200006,
        CONTENT_THINK: 200008,
        END_MSG: 200010,
        TOK_INVOKE: 200049,
    }
    ID_TO_STR = {v: k for k, v in SPECIAL.items()}
    NEXT_ID = 10

    class _FakeHF:
        all_special_ids = list(SPECIAL.values())
        all_special_tokens = list(SPECIAL.keys())
        unk_token_id = None

        def __init__(self):
            self.s2i = dict(SPECIAL)
            self.i2s = dict(ID_TO_STR)
            self.nxt = NEXT_ID

        def _intern(self, tok_str: str) -> int:
            if tok_str not in self.s2i:
                self.s2i[tok_str] = self.nxt
                self.i2s[self.nxt] = tok_str
                self.nxt += 1
            return self.s2i[tok_str]

        def convert_tokens_to_ids(self, t):
            return self.s2i.get(t)

        def encode(self, text: str, add_special_tokens: bool = False):
            # Split around special tags; keep remaining chunks as small pieces
            out = []
            i = 0
            while i < len(text):
                matched = None
                for tag in SPECIAL:
                    if text.startswith(tag, i):
                        matched = tag
                        break
                if matched is not None:
                    out.append(SPECIAL[matched])
                    i += len(matched)
                else:
                    nxt = len(text)
                    for tag in SPECIAL:
                        p = text.find(tag, i)
                        if p >= 0 and p < nxt:
                            nxt = p
                    chunk = text[i:nxt]
                    for j in range(0, len(chunk), 4):
                        out.append(self._intern(chunk[j:j + 4]))
                    i = nxt
            return out

        def __call__(self, text: str, add_special_tokens: bool = False):
            return SimpleNamespace(input_ids=self.encode(text, add_special_tokens=add_special_tokens))

        def decode(self, ids, skip_special_tokens: bool = False):
            out = []
            for tid in ids:
                s = self.i2s.get(int(tid), "")
                if skip_special_tokens and int(tid) in SPECIAL.values():
                    continue
                out.append(s)
            return "".join(out)

    tok = Inkling2Tokenizer(_FakeHF())

    def run_stream(raw_text: str, fmt_mode: str = "tags"):
        ids = tok.encode(raw_text, add_special_tokens=False)
        det = tok.make_detokenizer(skip_special_tokens=True)
        split = Reasoning(fmt_mode, in_think=False, self_open=True)
        rw = ChannelJsonCalls()
        tbuf = ToolCallBuffer(names=["glob", "read_file"], fmt="channel_json")
        reasoning_parts, content_parts = [], []
        for k in range(1, len(ids) + 1):
            piece = det.push(ids[:k])
            for field, text in split.push(piece):
                if field in ("reasoning", "tagged"):
                    reasoning_parts.append(text)
                else:
                    for c in tbuf.feed(rw.feed(text)):
                        content_parts.append(c)
        tail = det.flush(ids)
        for field, text in split.push(tail) + split.finish():
            if field in ("reasoning", "tagged"):
                reasoning_parts.append(text)
            else:
                for c in tbuf.feed(rw.feed(text)):
                    content_parts.append(c)
        for c in tbuf.feed(rw.finish(eos=True)):
            content_parts.append(c)
        left, _ = tbuf.finish(eos=True)
        if left:
            content_parts.append(left)
        return ids, tok.decode(ids, skip_special_tokens=True), "".join(reasoning_parts), "".join(content_parts), tbuf.calls

    # Case 1: Thinking -> single tool call -> EOS (exact chat 01M8J3PVS572VA4F3KV1ED66PA repro)
    raw1 = (
        f"{MSG_MODEL}{CONTENT_THINK}Need to list files.{END_MSG}"
        f"{MSG_MODEL}glob{TOK_INVOKE}"
        '{"name":"glob","args":{"path":"/workspace","pattern":"*"}}'
        f"{END_MSG}{END_SAMPLE}"
    )
    for fm in ("tags", "reasoning_content"):
        ids1, batch1, r1, c1, calls1 = run_stream(raw1, fm)
        assert len(calls1) == 1 and calls1[0]["function"]["name"] == "glob", (fm, calls1, c1, r1)
        assert json.loads(calls1[0]["function"]["arguments"]) == {"path": "/workspace", "pattern": "*"}
        assert c1 == "" and "</think>" not in c1 and MSG_MODEL not in c1, (fm, c1)
        assert "Need to list files." in r1, (fm, r1)
        assert batch1 == (
            "<think>Need to list files.</think>"
            f"{MSG_MODEL}glob{TOK_INVOKE}"
            '{"name":"glob","args":{"path":"/workspace","pattern":"*"}}'
            f"{END_MSG}"
        ), batch1
        # ThinkBudget MUST close on `<|end_message|>` after thinking so SP2/E1 does NOT think inside=True!
        tb = ThinkBudget(tok, 8192, phrase=f"{END_MSG}{MSG_MODEL}{CONTENT_TEXT}").start([])
        tb.observe(ids1)
        assert tb.inside is False and tb.done is True and tb.n > 0, (tb.inside, tb.done, tb.n)

    # Case 2: Thinking -> tool call -> text -> EOS (MUST NOT turn tool <|end_message|> into </think>!)
    raw2 = (
        f"{MSG_MODEL}{CONTENT_THINK}Checking workspace.{END_MSG}"
        f"{MSG_MODEL}glob{TOK_INVOKE}"
        '{"name":"glob","args":{"path":"/workspace","pattern":"*"}}'
        f"{END_MSG}"
        f"{MSG_MODEL}{CONTENT_TEXT}I'll check the workspace first.{END_MSG}{END_SAMPLE}"
    )
    _, _, r2, c2, calls2 = run_stream(raw2, "reasoning_content")
    assert len(calls2) == 1 and calls2[0]["function"]["name"] == "glob", (calls2, c2)
    assert c2 == "I'll check the workspace first." and "</think>" not in c2 and MSG_MODEL not in c2, repr(c2)
    assert r2 == "Checking workspace.", repr(r2)

    # Case 3: Thinking -> parallel tool calls -> EOS
    raw3 = (
        f"{MSG_MODEL}{CONTENT_THINK}Check two things.{END_MSG}"
        f"{MSG_MODEL}glob{TOK_INVOKE}" + '{"name":"glob","args":{"path":"/a"}}' + f"{END_MSG}"
        f"{MSG_MODEL}read_file{TOK_INVOKE}" + '{"name":"read_file","args":{"path":"/a/x.py"}}' + f"{END_MSG}{END_SAMPLE}"
    )
    _, _, r3, c3, calls3 = run_stream(raw3, "reasoning_content")
    assert [c["function"]["name"] for c in calls3] == ["glob", "read_file"], calls3
    assert c3 == "" and r3 == "Check two things."

    # Case 4: Effort=none (no thinking) -> tool call -> EOS
    raw4 = f"{MSG_MODEL}glob{TOK_INVOKE}" + '{"name":"glob","args":{"path":"."}}' + f"{END_MSG}{END_SAMPLE}"
    _, _, r4, c4, calls4 = run_stream(raw4, "reasoning_content")
    assert [c["function"]["name"] for c in calls4] == ["glob"] and r4 == "" and c4 == ""

    # Case 5: Raw constrained JSON (no channel tags)
    raw5 = '{"answer": 42}' + END_SAMPLE
    _, _, r5, c5, calls5 = run_stream(raw5, "reasoning_content")
    assert json.loads(c5) == {"answer": 42} and calls5 == [] and r5 == ""

    # Case 6: Prompt-opened think (`in_think=True`) -> ThinkBudget end_text is single-token `<|end_message|>`
    # and detokenizing with `in_think=True` isolates ONLY post-reasoning tool calls / answer (no leaked thought).
    prompt_open = tok.encode(f"{MSG_MODEL}{CONTENT_THINK}")
    gen6 = tok.encode(
        f"Plan step.{END_MSG}"
        f"{MSG_MODEL}glob{TOK_INVOKE}"
        '{"name":"glob","args":{"path":"/workspace"}}'
        f"{END_MSG}{END_SAMPLE}"
    )
    tb6 = ThinkBudget(tok, 8192, phrase=f"{END_MSG}{MSG_MODEL}{CONTENT_TEXT}").start(prompt_open)
    assert tb6.inside is True and tb6.end_id == SPECIAL[END_MSG] and len(tb6.end_text) == 1
    tb6.observe(gen6)
    assert tb6.inside is False and tb6.done is True
    det6 = tok.make_detokenizer(skip_special_tokens=True, in_think=True).flush(gen6)
    assert det6.startswith("Plan step.</think>")
    post_think = det6[det6.rfind("</think>") + len("</think>"):]
    rw6 = rewrite_channel_json(post_think, eos=True)
    _, parsed6 = parse_tool_calls(rw6, eos=True)
    assert len(parsed6) == 1 and parsed6[0]["function"]["name"] == "glob"
    assert "Plan step" not in post_think


if __name__ == "__main__":
    test_discovery_and_rewrite()
    test_stream_rewriter_piece_invariance()
    test_malformed_and_incomplete_fallback()
    test_toolcall_buffer_and_metadata()
    test_channel_reasoning_translation()
    test_inkling2_stateful_detokenizer_and_think_budget()
    print("test_channel_json_toolformat: all passed")
