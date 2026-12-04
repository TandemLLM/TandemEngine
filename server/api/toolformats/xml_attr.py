"""Model-neutral XML attribute + CDATA tool-call format (`xml_attr`).

Models in this format emit calls directly without an outer `<tool_call>` wrapper:

    <function name="write_file"><param name="path">/tmp/a.py</param><param name="content"><![CDATA[
    def f(x):
        return x < 10 and x > 0
    ]]></param></function>

Rewrites complete blocks into `server/api/toolcall.py`'s `<tool_call>[{"name": ..., "arguments": {...}}]</tool_call>`
JSON tier in both batch (`rewrite`) and streaming (`stream_rewriter`) paths. CDATA sections (`<![CDATA[...]]>`) are
tracked while scanning so literal `</param>` or `</function>` inside a CDATA payload never terminate the call early.
Malformed or cut blocks are released as literal text (honest fallback).
"""

from __future__ import annotations

import json
import re

from server.api.toolcall import CLOSE, OPEN
from server.api.toolformats import ToolFormat, register

FUNC_PREFIX = "<function"
FUNC_CLOSE = "</function>"
PARAM_OPEN_RE = re.compile(r'<param\s+name\s*=\s*"([^"]+)"\s*>')
FUNC_OPEN_RE = re.compile(r'<function\s+name\s*=\s*"([^"]+)"\s*(/?)>')
PARAM_CLOSE = "</param>"
CDATA_OPEN = "<![CDATA["
CDATA_CLOSE = "]]>"

MARKERS = (FUNC_PREFIX, FUNC_CLOSE, "<param", PARAM_CLOSE)


def _pending_prefix_len(buf: str, tag: str) -> int:
    for n in range(min(len(tag) - 1, len(buf)), 0, -1):
        if tag.startswith(buf[-n:]):
            return n
    return 0


def _find_outside_cdata(text: str, needle: str, start: int = 0) -> int:
    """Return index of `needle` at or after `start` outside `<![CDATA[...]]>`, or -1 (also if inside open CDATA)."""
    pos = start
    n = len(text)
    while pos < n:
        cd = text.find(CDATA_OPEN, pos)
        nd = text.find(needle, pos)
        if nd < 0:
            return -1
        if cd < 0 or nd < cd:
            return nd
        end_cd = text.find(CDATA_CLOSE, cd + len(CDATA_OPEN))
        if end_cd < 0:
            return -1
        pos = end_cd + len(CDATA_CLOSE)
    return -1


def _unwrap_cdata(raw: str) -> str:
    """Unwrap a single `<![CDATA[...]]>` wrapper if it spans the parameter value (or concatenated CDATA segments)."""
    if CDATA_OPEN not in raw:
        return raw
    s = raw.strip()
    if s.startswith(CDATA_OPEN) and s.endswith(CDATA_CLOSE):
        # Single CDATA spanning the whole value (common path in chat_template.jinja).
        end_first = s.find(CDATA_CLOSE, len(CDATA_OPEN))
        if end_first == len(s) - len(CDATA_CLOSE):
            return s[len(CDATA_OPEN):-len(CDATA_CLOSE)]
    # Multiple/embedded CDATA blocks inside one param: splice out the markers verbatim.
    out: list[str] = []
    pos = 0
    while pos < len(raw):
        i = raw.find(CDATA_OPEN, pos)
        if i < 0:
            out.append(raw[pos:])
            break
        out.append(raw[pos:i])
        j = raw.find(CDATA_CLOSE, i + len(CDATA_OPEN))
        if j < 0:
            out.append(raw[i:])
            break
        out.append(raw[i + len(CDATA_OPEN):j])
        pos = j + len(CDATA_CLOSE)
    return "".join(out)


def xml_attr_call(name: str, body: str) -> dict | None:
    """Parse inner `<param name="k">v</param>` entries of one `<function name="...">...</function>` -> call dict | None."""
    fn = name.strip()
    if not fn:
        return None
    params: dict[str, str] = {}
    pos = 0
    n = len(body)
    while pos < n:
        # Skip inter-param whitespace
        while pos < n and body[pos].isspace():
            pos += 1
        if pos >= n:
            break
        m = PARAM_OPEN_RE.match(body, pos)
        if not m:
            return None
        key = m.group(1)
        val_start = m.end()
        val_end = _find_outside_cdata(body, PARAM_CLOSE, val_start)
        if val_end < 0:
            return None
        params[key] = _unwrap_cdata(body[val_start:val_end])
        pos = val_end + len(PARAM_CLOSE)
    return {"name": fn, "arguments": params}


def xml_attr_block(name: str, body: str) -> str | None:
    call = xml_attr_call(name, body)
    if call is None:
        return None
    return OPEN + json.dumps([call], ensure_ascii=False) + CLOSE


class XmlAttrCalls:
    """Incremental rewriter for `<function name="..."><param name="...">...</param></function>` blocks."""

    def __init__(self):
        self._buf = ""
        self._state = "idle"      # "idle" | "header" | "body"
        self._raw_open = ""
        self._name = ""
        self.blocks = 0
        self.bad = 0

    def feed(self, piece: str) -> str:
        self._buf += piece
        out: list[str] = []
        while True:
            if self._state == "idle":
                i = self._buf.find(FUNC_PREFIX)
                if i < 0:
                    k = len(self._buf) - _pending_prefix_len(self._buf, FUNC_PREFIX)
                    if k > 0:
                        out.append(self._buf[:k])
                        self._buf = self._buf[k:]
                    return "".join(out)
                if i > 0:
                    out.append(self._buf[:i])
                self._buf = self._buf[i:]
                self._state = "header"
                continue

            if self._state == "header":
                # Wait until we see '>' or confirm this cannot match `<function name="...">`
                gt = self._buf.find(">")
                if gt < 0:
                    # If we already have chars right after `<function` that aren't whitespace, it's not this format.
                    if len(self._buf) > len(FUNC_PREFIX) and not self._buf[len(FUNC_PREFIX)].isspace():
                        out.append(self._buf[:len(FUNC_PREFIX)])
                        self._buf = self._buf[len(FUNC_PREFIX):]
                        self._state = "idle"
                        continue
                    return "".join(out)
                head = self._buf[:gt + 1]
                m = FUNC_OPEN_RE.fullmatch(head)
                if not m:
                    # Not a valid `<function name="...">` opener (e.g. `<function=foo>` or prose `<function>`).
                    out.append(head)
                    self._buf = self._buf[gt + 1:]
                    self._state = "idle"
                    continue
                self._name = m.group(1)
                self._raw_open = head
                self._buf = self._buf[gt + 1:]
                if m.group(2) == "/":
                    # Self-closing `<function name="foo"/>`
                    out.append(self._close(self._name, "", self._raw_open, closed=True, self_closing=True))
                    self._name = ""
                    self._raw_open = ""
                    self._state = "idle"
                    continue
                self._state = "body"
                continue

            # self._state == "body"
            j = _find_outside_cdata(self._buf, FUNC_CLOSE, 0)
            if j < 0:
                return "".join(out)
            out.append(self._close(self._name, self._buf[:j], self._raw_open, closed=True))
            self._buf = self._buf[j + len(FUNC_CLOSE):]
            self._name = ""
            self._raw_open = ""
            self._state = "idle"

    def open_len(self) -> int | None:
        if self._state == "body":
            return len(self._raw_open) + len(self._buf)
        return None

    def open_text(self) -> str | None:
        if self._state == "body":
            return self._raw_open + self._buf
        return None

    def drop_open(self) -> bool:
        if self._state != "body":
            return False
        self._buf, self._name, self._raw_open, self._state = "", "", "", "idle"
        return True

    def cut(self) -> None:
        self._buf, self._name, self._raw_open, self._state = "", "", "", "idle"

    def _close(self, name: str, body: str, raw_open: str, closed: bool, self_closing: bool = False) -> str:
        got = xml_attr_block(name, body)
        if got is None:
            self.bad += 1
            return raw_open + body + ("" if self_closing or not closed else FUNC_CLOSE)
        self.blocks += 1
        return got

    def finish(self, eos: bool = False) -> str:
        buf, state, name, raw_open = self._buf, self._state, self._name, self._raw_open
        self._buf, self._state, self._name, self._raw_open = "", "idle", "", ""
        if state == "idle":
            return buf
        if state == "header":
            return buf
        if eos:
            return self._close(name, buf, raw_open, closed=False)
        self.bad += 1
        return raw_open + buf


def rewrite_xml_attr(text: str, eos: bool = False) -> str:
    p = XmlAttrCalls()
    return p.feed(text) + p.finish(eos=eos)


def _render_param(k: str, v) -> str:
    val_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    if "<" in val_str or "&" in val_str or "\n" in val_str:
        val_str = f"{CDATA_OPEN}{val_str}{CDATA_CLOSE}"
    return f'<param name="{k}">{val_str}</param>'


def _value_regex(schema: dict, text: str, grammar) -> tuple[str, bool]:
    t = schema.get("type") if isinstance(schema, dict) else None
    if isinstance(schema, dict) and "enum" in schema and all(isinstance(v, str) for v in schema["enum"]):
        return "(?:" + "|".join(grammar.literal(v) for v in schema["enum"]) + ")", False
    if t == "string" or not isinstance(schema, dict) or not (t or "enum" in schema or "anyOf" in schema
                                                             or "oneOf" in schema or "const" in schema):
        if isinstance(schema, dict) and t == "string" and "pattern" in schema:
            return f"(?:{schema['pattern']})", False
        return text, False
    return grammar.schema_regex(schema), True


def forced_regex(tools: list[dict], allowed: list[str], many: bool = True, *,
                 grammar) -> tuple[str, dict[str, set[str]]]:
    """Constrained-decoding regex for `tool_choice` required/named in `<function name="..."><param name="...">` form.

    Uses compact `grammar.avoiding("</param>")` directly (which matches both plain values and `<![CDATA[...]]>`
    payloads without blowing up DFA state count when joined with a `response_format` JSON schema constraint).
    """
    val_text = grammar.avoiding(PARAM_CLOSE)
    ws = grammar._S
    by_name = {}
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            by_name[fn["name"]] = fn.get("parameters") or {}
    calls, typed = [], {}
    for name in allowed:
        params = by_name.get(name, {})
        props = params.get("properties") if isinstance(params, dict) else None
        if not props:
            body = rf'(?:{ws}<param name="[^"<>]+">{val_text}</param>)*'
        else:
            required = set(params.get("required", []))
            members = []
            for k in props:
                value, is_json = _value_regex(props[k], val_text, grammar)
                if is_json:
                    typed.setdefault(name, set()).add(k)
                m = rf'{ws}<param name="{grammar.literal(k)}">{value}</param>'
                members.append(m if k in required else f"(?:{m})?")
            body = "".join(members)
        calls.append(rf'<function name="{grammar.literal(name)}">{body}{ws}</function>')
    one = "(?:" + "|".join(calls) + ")"
    return (f"{ws}(?:{one}{ws})+" if many else f"{ws}{one}{ws}"), typed


class XmlAttrFormat(ToolFormat):
    name = "xml_attr"
    markers = MARKERS
    joins_documents = True

    def rewrite(self, text: str, eos: bool = False) -> str:
        return rewrite_xml_attr(text, eos=eos)

    def stream_rewriter(self):
        return XmlAttrCalls()

    def render(self, name: str, args: dict) -> str:
        params = "".join(_render_param(k, v) for k, v in args.items())
        return f'<function name="{name}">{params}</function>'

    def forced_render(self, name: str, args: dict) -> str:
        return self.render(name, args)

    def diagnose(self, inner: str) -> str | None:
        m = FUNC_OPEN_RE.search(inner or "")
        if not m:
            return 'the block has no <function name="..."> opener'
        rest = inner[m.end():]
        if FUNC_CLOSE in rest:
            rest = rest[:_find_outside_cdata(rest, FUNC_CLOSE, 0)]
        if xml_attr_call(m.group(1), rest) is None:
            return 'a parameter is missing its <param name="..."> opener or </param> closer'
        return None

    def example(self, name: str, key: str | None = None) -> str:
        arg = f'<param name="{key}">...</param>' if key else ""
        return f'<function name="{name}">{arg}</function>'

    def forced_regex(self, tools: list[dict], allowed: list[str], many: bool, grammar):
        return forced_regex(tools, allowed, many=many, grammar=grammar)

    def open_call_name(self, open_text: str) -> str | None:
        if not open_text:
            return None
        m = FUNC_OPEN_RE.search(open_text)
        if m:
            return m.group(1)
        m2 = re.match(r'\s+name\s*=\s*"([^"]+)"\s*/?>', open_text)
        return m2.group(1) if m2 else super().open_call_name(open_text)


FORMAT = register(XmlAttrFormat())
