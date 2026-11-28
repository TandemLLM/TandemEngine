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


if __name__ == "__main__":
    test_discovery_and_rewrite()
    test_stream_rewriter_piece_invariance()
    test_malformed_and_incomplete_fallback()
    test_toolcall_buffer_and_metadata()
    test_channel_reasoning_translation()
    print("test_channel_json_toolformat: all passed")
