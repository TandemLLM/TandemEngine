"""Model-neutral channel-tagged JSON tool-call format (`channel_json`).

Models in this format emit calls as:

    <|message_model|>{fn}<|content_invoke_tool_json|>{"name": "{fn}", "args": {...}}<|end_message|>

Rewrites complete blocks into `server/api/toolcall.py`'s `<tool_call>[{"name": ..., "arguments": {...}}]</tool_call>`
JSON tier in both batch (`rewrite`) and streaming (`stream_rewriter`) paths, preserving malformed or incomplete blocks
as literal text (honest fallback) and releasing non-tool channel messages immediately.
"""

from __future__ import annotations

import json
import re

from server.api.toolcall import CLOSE, OPEN
from server.api.toolformats import ToolFormat, register

MSG_OPEN = "<|message_model|>"
INVOKE_TAG = "<|content_invoke_tool_json|>"
MSG_CLOSE = "<|end_message|>"
MARKERS = (MSG_OPEN, INVOKE_TAG, MSG_CLOSE)

_NON_TOOL_CHANNELS = ("<|content_thinking|>", "<|content_text|>", "<|content_model_end_sampling|>")


def channel_json_calls(author: str, body: str) -> list[dict] | None:
    """Parse one `channel_json` inner payload (`author`, `body` after INVOKE_TAG) -> [{'name', 'arguments'}] | None."""
    raw = body.strip()
    if not raw:
        return None
    try:
        obj = json.loads(raw)
    except ValueError:
        return None
    if isinstance(obj, list):
        items = obj
    elif isinstance(obj, dict):
        items = [obj]
    else:
        return None
    out = []
    fallback_name = author.strip()
    for it in items:
        if not isinstance(it, dict):
            return None
        name = it.get("name") or fallback_name
        if not isinstance(name, str) or not name.strip():
            return None
        if "args" in it:
            args = it["args"]
        elif "arguments" in it:
            args = it["arguments"]
        elif "name" not in it and fallback_name:
            args = it
        else:
            args = {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return None
        if not isinstance(args, dict):
            return None
        out.append({"name": name.strip(), "arguments": args})
    return out or None


def channel_json_block(author: str, body: str) -> str | None:
    calls = channel_json_calls(author, body)
    if calls is None:
        return None
    return OPEN + json.dumps(calls, ensure_ascii=False) + CLOSE


def _pending_prefix_len(buf: str, tag: str) -> int:
    for n in range(min(len(tag) - 1, len(buf)), 0, -1):
        if tag.startswith(buf[-n:]):
            return n
    return 0


class ChannelJsonCalls:
    """Incremental rewriter for `<|message_model|>{fn}<|content_invoke_tool_json|>{json}<|end_message|>`."""

    def __init__(self):
        self._buf = ""
        self._state = "idle"      # "idle" | "header" | "body"
        self._author = ""
        self._close_scan = 0
        self.blocks = 0
        self.bad = 0

    def feed(self, piece: str) -> str:
        self._buf += piece
        out: list[str] = []
        while True:
            if self._state == "idle":
                i = self._buf.find(MSG_OPEN)
                if i < 0:
                    k = len(self._buf) - _pending_prefix_len(self._buf, MSG_OPEN)
                    if k > 0:
                        out.append(self._buf[:k])
                        self._buf = self._buf[k:]
                    return "".join(out)
                if i > 0:
                    out.append(self._buf[:i])
                self._buf = self._buf[i + len(MSG_OPEN):]
                self._state = "header"
                continue

            if self._state == "header":
                idx = self._buf.find(INVOKE_TAG)
                end_msg = self._buf.find(MSG_CLOSE)
                # Non-tool channel message (thinking / text) -> release header immediately without buffering body.
                if any(self._buf.startswith(tag) for tag in _NON_TOOL_CHANNELS):
                    out.append(MSG_OPEN + self._buf)
                    self._buf = ""
                    self._state = "idle"
                    return "".join(out)
                if end_msg >= 0 and (idx < 0 or end_msg < idx):
                    out.append(MSG_OPEN + self._buf[:end_msg + len(MSG_CLOSE)])
                    self._buf = self._buf[end_msg + len(MSG_CLOSE):]
                    self._state = "idle"
                    continue
                if idx < 0:
                    # Wait if the tail might still become <|content_invoke_tool_json|> or a non-tool channel header.
                    if "<|" in self._buf and not _pending_prefix_len(self._buf, INVOKE_TAG) and \
                            not any(tag.startswith(self._buf) for tag in _NON_TOOL_CHANNELS):
                        # Another `<|...|>` tag before INVOKE_TAG means it is not a tool invocation.
                        lt = self._buf.find("<|")
                        rt = self._buf.find("|>", lt + 2)
                        if rt >= 0:
                            out.append(MSG_OPEN + self._buf)
                            self._buf = ""
                            self._state = "idle"
                            return "".join(out)
                    return "".join(out)
                self._author = self._buf[:idx]
                self._buf = self._buf[idx + len(INVOKE_TAG):]
                self._close_scan = 0
                self._state = "body"
                continue

            # self._state == "body"
            j = self._buf.find(MSG_CLOSE, self._close_scan)
            if j < 0:
                self._close_scan = max(0, len(self._buf) - (len(MSG_CLOSE) - 1))
                return "".join(out)
            out.append(self._close(self._author, self._buf[:j], closed=True))
            self._buf = self._buf[j + len(MSG_CLOSE):]
            self._author = ""
            self._close_scan = 0
            self._state = "idle"

    def open_len(self) -> int | None:
        """O(1) character length of the open tool-call block (`author + INVOKE_TAG + body`), or None."""
        if self._state == "body":
            return len(self._author) + len(INVOKE_TAG) + len(self._buf)
        return None

    def open_text(self) -> str | None:
        """Open tool-call block text (`author + INVOKE_TAG + body`) for `ArgLoopGuard` / narrator, or None."""
        if self._state == "body":
            return self._author + INVOKE_TAG + self._buf
        return None

    def drop_open(self) -> bool:
        """Discard the currently open tool-call block so `finish()` will not flush raw markup."""
        if self._state != "body":
            return False
        self._buf, self._author, self._close_scan, self._state = "", "", 0, "idle"
        return True

    def cut(self) -> None:
        """Reset any buffered partial or open block (SP3 regeneration cut)."""
        self._buf, self._author, self._close_scan, self._state = "", "", 0, "idle"

    def _close(self, author: str, body: str, closed: bool) -> str:
        got = channel_json_block(author, body)
        if got is None:
            self.bad += 1
            return MSG_OPEN + author + INVOKE_TAG + body + (MSG_CLOSE if closed else "")
        self.blocks += 1
        return got

    def finish(self, eos: bool = False) -> str:
        buf, state, author = self._buf, self._state, self._author
        self._buf, self._state, self._author, self._close_scan = "", "idle", "", 0
        if state == "idle":
            return buf
        if state == "header":
            return MSG_OPEN + buf
        if eos:
            return self._close(author, buf, closed=False)
        self.bad += 1
        return MSG_OPEN + author + INVOKE_TAG + buf


def rewrite_channel_json(text: str, eos: bool = False) -> str:
    p = ChannelJsonCalls()
    return p.feed(text) + p.finish(eos=eos)


class ChannelJsonFormat(ToolFormat):
    name = "channel_json"
    markers = MARKERS
    joins_documents = True

    def rewrite(self, text: str, eos: bool = False) -> str:
        return rewrite_channel_json(text, eos=eos)

    def stream_rewriter(self):
        return ChannelJsonCalls()

    def render(self, name: str, args: dict) -> str:
        payload = json.dumps({"name": name, "args": args}, ensure_ascii=False)
        return f"{MSG_OPEN}{name}{INVOKE_TAG}{payload}{MSG_CLOSE}"

    def forced_render(self, name: str, args: dict) -> str:
        return self.render(name, args)

    def diagnose(self, inner: str) -> str | None:
        if INVOKE_TAG in inner:
            author, body = inner.split(INVOKE_TAG, 1)
        else:
            return f"the block has no {INVOKE_TAG} separator"
        raw = body.strip()
        if not raw:
            return "the tool invocation body is empty"
        try:
            obj = json.loads(raw)
        except ValueError:
            return "the tool invocation JSON payload is malformed"
        if isinstance(obj, dict):
            if not (obj.get("name") or author.strip()):
                return "the tool invocation has no tool name"
            args = obj.get("args", obj.get("arguments", {}))
            if not isinstance(args, dict):
                return "the tool invocation args must be a JSON object"
        return "the tool invocation does not match the channel JSON format"

    def example(self, name: str, key: str | None = None) -> str:
        arg_obj = json.dumps({key: "..."} if key else {})
        return f"{MSG_OPEN}{name}{INVOKE_TAG}{{\"name\": {json.dumps(name)}, \"args\": {arg_obj}}}{MSG_CLOSE}"

    def open_call_name(self, open_text: str) -> str | None:
        if not open_text:
            return None
        if INVOKE_TAG in open_text:
            author, body = open_text.split(INVOKE_TAG, 1)
            if author.strip():
                return author.strip()
            m = re.search(r'"name"\s*:\s*"([^"]+)"', body)
            return m.group(1) if m else None
        m = re.search(r'"name"\s*:\s*"([^"]+)"', open_text)
        if m:
            return m.group(1)
        m2 = re.match(r"\s*([^\s<]+)", open_text)
        return m2.group(1) if m2 else None

    def forced_regex(self, tools: list[dict], allowed: list[str], many: bool, grammar):
        ws = grammar._S
        by_name = {}
        for t in tools:
            fn = t.get("function") if isinstance(t, dict) else None
            if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                by_name[fn["name"]] = fn.get("parameters") or {}
        calls, typed = [], {}
        open_rx = grammar.literal(MSG_OPEN)
        invoke_rx = grammar.literal(INVOKE_TAG)
        close_rx = grammar.literal(MSG_CLOSE)
        for name in allowed:
            schema = by_name.get(name, {})
            props = schema.get("properties") if isinstance(schema, dict) else None
            if isinstance(props, dict):
                for k, ps in props.items():
                    if not isinstance(ps, dict):
                        continue
                    t = ps.get("type")
                    if "enum" in ps and all(isinstance(v, str) for v in ps["enum"]):
                        continue
                    if t == "string" or not (t or "enum" in ps or "anyOf" in ps or "oneOf" in ps or "const" in ps):
                        continue
                    typed.setdefault(name, set()).add(k)
            args_rx = grammar.schema_regex(schema) if isinstance(schema, dict) and props else r"\{[^}]*\}"
            payload = (rf'\{{{ws}"name"{ws}:{ws}"{grammar.literal(name)}"{ws},'
                       rf'{ws}"args"{ws}:{ws}{args_rx}{ws}\}}')
            calls.append(f"{open_rx}{grammar.literal(name)}{invoke_rx}{payload}{close_rx}")
        one = "(?:" + "|".join(calls) + ")"
        return (f"{ws}(?:{one}{ws})+" if many else f"{ws}{one}{ws}"), typed


FORMAT = register(ChannelJsonFormat())
