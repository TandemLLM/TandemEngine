"""Unit and contract tests for `xml_attr` ToolFormat (`server/api/toolformats/xml_attr.py`)."""

from __future__ import annotations

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from engine import grammar  # noqa: E402
from server.api import toolformats  # noqa: E402
from server.api.toolcall import ToolCallBuffer, parse_tool_calls, schema_types  # noqa: E402
from server.api.toolformats.xml_attr import XmlAttrCalls, rewrite_xml_attr  # noqa: E402

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "n": {"type": "integer"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

SAMPLE = (
    'Let me update that.\n'
    '<function name="write_file">'
    '<param name="path">/tmp/demo.py</param>'
    '<param name="content"><![CDATA[def f(x):\n'
    '    # tricky </param> and </function> inside CDATA\n'
    '    return x < 10 and x > 0\n'
    ']]></param>'
    '<param name="n">7</param>'
    '</function>'
    '<function name="get_time"></function>'
)


def test_discovery_and_cdata_rewrite():
    fmt = toolformats.get("xml_attr")
    assert fmt.name == "xml_attr" and fmt.joins_documents is True
    rew = fmt.rewrite(SAMPLE, eos=True)
    content, calls = parse_tool_calls(rew, eos=True, types=schema_types(TOOLS))
    assert content == "Let me update that.\n", repr(content)
    assert [c["function"]["name"] for c in calls] == ["write_file", "get_time"]
    args0 = json.loads(calls[0]["function"]["arguments"])
    assert args0["path"] == "/tmp/demo.py"
    assert "</function>" in args0["content"] and "</param>" in args0["content"]
    assert args0["n"] == 7
    assert json.loads(calls[1]["function"]["arguments"]) == {}


def test_stream_rewriter_piece_invariance():
    want = rewrite_xml_attr(SAMPLE, eos=True)
    for size in (1, 2, 3, 5, 11, 29, len(SAMPLE)):
        rw = XmlAttrCalls()
        got = "".join(rw.feed(SAMPLE[i:i + size]) for i in range(0, len(SAMPLE), size)) + rw.finish(eos=True)
        assert got == want, (size, got, want)
        assert rw.blocks == 2 and rw.bad == 0


def test_prose_angle_brackets_and_non_attr_function_tag():
    prose = "Use <function=legacy> or <function> or a < b safely."
    rw = XmlAttrCalls()
    got = "".join(rw.feed(c) for c in prose) + rw.finish(eos=True)
    assert got == prose
    assert rw.blocks == 0 and rw.bad == 0


def test_open_call_name_and_drop_open():
    rw = XmlAttrCalls()
    out = rw.feed('Before.<function name="write_file"><param name="path">/a')
    assert out == "Before."
    assert rw.open_len() is not None and rw.open_len() > 0
    assert toolformats.get("xml_attr").open_call_name(rw.open_text()) == "write_file"
    assert rw.drop_open() is True
    assert rw.open_len() is None
    assert rw.finish(eos=True) == ""


def test_render_roundtrip_and_forced_regex():
    fmt = toolformats.get("xml_attr")
    rendered = fmt.render("write_file", {"path": "/tmp/x.py", "content": "a < b\nc & d", "n": 4})
    assert "<![CDATA[" in rendered
    content, calls = parse_tool_calls(fmt.rewrite(rendered, eos=True), eos=True, types=schema_types(TOOLS))
    assert content == ""
    assert len(calls) == 1
    assert json.loads(calls[0]["function"]["arguments"]) == {"path": "/tmp/x.py", "content": "a < b\nc & d", "n": 4}

    pat, typed = fmt.forced_regex(TOOLS, ["write_file", "get_time"], many=True, grammar=grammar)
    assert "n" in typed["write_file"]
    assert re.fullmatch(pat, rendered) is not None
    assert re.fullmatch(pat, fmt.render("get_time", {})) is not None
    assert re.fullmatch(pat, rendered + "\n" + fmt.render("get_time", {})) is not None


def test_toolcall_buffer_streaming_integration():
    fmt = toolformats.get("xml_attr")
    buf = ToolCallBuffer(names=["write_file", "get_time"], types=schema_types(TOOLS), fmt=fmt)
    rw = fmt.stream_rewriter()
    emitted = []
    for i in range(0, len(SAMPLE), 4):
        piece = rw.feed(SAMPLE[i:i + 4])
        if piece:
            emitted.extend(buf.feed(piece))
    tail = rw.finish(eos=True)
    if tail:
        emitted.extend(buf.feed(tail))
    end_text, _ = buf.finish(eos=True)
    emitted.append(end_text)
    assert "".join(emitted) == "Let me update that.\n"
    assert [c["function"]["name"] for c in buf.calls] == ["write_file", "get_time"]


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
