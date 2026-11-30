"""Tokenizer wrapper translating Inkling 2 channel tags into `<think>` / `</think>` for server/stream.py."""

from __future__ import annotations

import json

from server.stream import CLOSE_THINK, OPEN_THINK, REPLACEMENT

THINK_OPEN = "<|message_model|><|content_thinking|>"
TEXT_OPEN = "<|message_model|><|content_text|>"
MSG_USER = "<|message_user|>"
MSG_MODEL = "<|message_model|>"
MSG_TOOL = "<|message_tool|>"
CONTENT_THINK = "<|content_thinking|>"
CONTENT_TEXT = "<|content_text|>"
INVOKE_TAG = "<|content_invoke_tool_json|>"
END_MSG = "<|end_message|>"
END_SAMPLE = "<|content_model_end_sampling|>"
_KEEP_SPECIAL = {OPEN_THINK, CLOSE_THINK, MSG_MODEL, INVOKE_TAG, END_MSG}


def _stable_utf8(text: str) -> str:
    i = len(text)
    while i and text[i - 1] == REPLACEMENT:
        i -= 1
    return text[:i]


def translate_channel_text(text: str) -> str:
    """Scan Inkling 2 channel blocks cleanly into `<think>...</think>`, answer text, and raw tool-call blocks.

    Tool-call blocks (`<|message_model|>{fn}<|content_invoke_tool_json|>{json}<|end_message|>`) always keep
    their opening `<|message_model|>`, `<|content_invoke_tool_json|>`, and closing `<|end_message|>` intact
    for `channel_json`, even when immediately followed by `<|message_model|><|content_text|>` or EOS.
    """
    if not text:
        return text
    out: list[str] = []
    i = 0
    n = len(text)
    state = "idle"  # "idle" | "thinking" | "text" | "tool"
    while i < n:
        if text.startswith(END_SAMPLE, i):
            i += len(END_SAMPLE)
            state = "idle"
            continue
        if text.startswith(MSG_MODEL, i):
            if state == "thinking":
                out.append(CLOSE_THINK)
            elif state == "tool":
                out.append(END_MSG)
            i += len(MSG_MODEL)
            if text.startswith(CONTENT_THINK, i):
                i += len(CONTENT_THINK)
                out.append(OPEN_THINK)
                state = "thinking"
            elif text.startswith(CONTENT_TEXT, i):
                i += len(CONTENT_TEXT)
                state = "text"
            elif text.startswith(END_SAMPLE, i):
                i += len(END_SAMPLE)
                state = "idle"
            else:
                out.append(MSG_MODEL)
                state = "tool"
            continue
        if text.startswith(END_MSG, i):
            i += len(END_MSG)
            if state == "thinking":
                out.append(CLOSE_THINK)
            elif state == "tool":
                out.append(END_MSG)
            state = "idle"
            continue
        # Advance to the next channel tag boundary.
        nxt = n
        for tag in (MSG_MODEL, END_MSG, END_SAMPLE):
            pos = text.find(tag, i)
            if pos >= 0 and pos < nxt:
                nxt = pos
        out.append(text[i:nxt])
        i = nxt
    return "".join(out)


class Inkling2Detokenizer:
    """Stateful token-level incremental detokenizer implementing `server/stream.py`'s `Detokenizer` interface.

    Tracks Inkling 2's active channel (`idle` | `header` | `thinking` | `text` | `tool`) directly over token IDs,
    so `<|end_message|>` closes `<think>` with `</think>`, closes tool calls with literal `<|end_message|>`, and
    strips cleanly after `<|content_text|>` regardless of streaming chunk boundaries.
    """

    def __init__(self, tok, special_ids: dict[str, int | None], skip_special_tokens: bool = True,
                 in_think: bool = False):
        self._tok = tok
        self._skip = bool(skip_special_tokens)
        self._id_msg = special_ids.get("msg")
        self._id_think = special_ids.get("think")
        self._id_text = special_ids.get("text")
        self._id_invoke = special_ids.get("invoke")
        self._id_end = special_ids.get("end")
        self._id_eos = special_ids.get("eos")
        self._idx = 0
        self._init_state = "thinking" if in_think else "idle"
        self._state = self._init_state
        self._utf8_ids: list[int] = []
        self._utf8_sent = 0

    def _drain_utf8(self, flush: bool = False) -> str:
        if not self._utf8_ids:
            return ""
        raw = self._tok.decode(self._utf8_ids, skip_special_tokens=self._skip)
        if flush:
            piece = raw[self._utf8_sent:]
            self._utf8_ids.clear()
            self._utf8_sent = 0
            return piece
        stable = _stable_utf8(raw)
        piece = stable[self._utf8_sent:]
        if len(stable) == len(raw):
            self._utf8_ids.clear()
            self._utf8_sent = 0
        else:
            self._utf8_sent = len(stable)
        return piece

    def push(self, ids: list[int]) -> str:
        out: list[str] = []
        if len(ids) < self._idx:
            # Defensive reset if caller supplies a fresh sequence.
            self._idx = 0
            self._state = self._init_state
            self._utf8_ids.clear()
            self._utf8_sent = 0
        for raw_t in ids[self._idx:]:
            t = int(raw_t)
            st = self._state
            if st == "header":
                if t == self._id_think:
                    self._state = "thinking"
                    out.append(OPEN_THINK)
                elif t == self._id_text:
                    self._state = "text"
                elif t == self._id_eos or t == self._id_end:
                    self._state = "idle"
                elif t == self._id_msg:
                    self._state = "header"
                else:
                    self._state = "tool"
                    out.append(MSG_MODEL)
                    if t == self._id_invoke:
                        out.append(INVOKE_TAG)
                    else:
                        self._utf8_ids.append(t)
                continue

            if st == "thinking":
                if t == self._id_end:
                    out.append(self._drain_utf8(flush=True))
                    out.append(CLOSE_THINK)
                    self._state = "idle"
                elif t == self._id_eos:
                    out.append(self._drain_utf8(flush=True))
                    self._state = "idle"
                elif t == self._id_msg:
                    out.append(self._drain_utf8(flush=True))
                    out.append(CLOSE_THINK)
                    self._state = "header"
                else:
                    self._utf8_ids.append(t)
                continue

            if st == "tool":
                if t == self._id_invoke:
                    out.append(self._drain_utf8(flush=True))
                    out.append(INVOKE_TAG)
                elif t == self._id_end:
                    out.append(self._drain_utf8(flush=True))
                    out.append(END_MSG)
                    self._state = "idle"
                elif t == self._id_eos:
                    out.append(self._drain_utf8(flush=True))
                    self._state = "idle"
                elif t == self._id_msg:
                    out.append(self._drain_utf8(flush=True))
                    out.append(END_MSG)
                    self._state = "header"
                else:
                    self._utf8_ids.append(t)
                continue

            if st == "text":
                if t == self._id_end or t == self._id_eos:
                    out.append(self._drain_utf8(flush=True))
                    self._state = "idle"
                elif t == self._id_msg:
                    out.append(self._drain_utf8(flush=True))
                    self._state = "header"
                else:
                    self._utf8_ids.append(t)
                continue

            # st == "idle"
            if t == self._id_msg:
                out.append(self._drain_utf8(flush=True))
                self._state = "header"
            elif t == self._id_end or t == self._id_eos:
                out.append(self._drain_utf8(flush=True))
            elif t == self._id_think:
                out.append(self._drain_utf8(flush=True))
                out.append(OPEN_THINK)
                self._state = "thinking"
            elif t == self._id_text:
                out.append(self._drain_utf8(flush=True))
                self._state = "text"
            elif t == self._id_invoke:
                out.append(self._drain_utf8(flush=True))
                out.append(INVOKE_TAG)
                self._state = "tool"
            else:
                self._utf8_ids.append(t)
        self._idx = len(ids)
        tail = self._drain_utf8(flush=False)
        if tail:
            out.append(tail)
        return "".join(out)

    def flush(self, ids: list[int]) -> str:
        piece = self.push(ids)
        tail = self._drain_utf8(flush=True)
        if self._state == "header":
            self._state = "idle"
            if not self._skip:
                tail += MSG_MODEL
        return piece + tail


class Inkling2Tokenizer:
    """Delegates to the HF tokenizer while translating Inkling 2 thinking/text channel tags on encode/decode."""

    def __init__(self, tok):
        self._tok = tok
        self._channel_ids = self._resolve_channel_ids(tok)
        self._has_channel_ids = all(self._channel_ids[k] is not None for k in ("msg", "think", "text", "invoke", "end"))

    @staticmethod
    def _resolve_channel_ids(tok) -> dict[str, int | None]:
        fn = getattr(tok, "convert_tokens_to_ids", None)
        unk = getattr(tok, "unk_token_id", None)
        if not callable(fn):
            return {"user": None, "tool": None, "msg": None, "think": None, "text": None, "invoke": None, "end": None, "eos": None}

        def one(tag: str) -> int | None:
            try:
                tid = fn(tag)
            except Exception:
                return None
            if not isinstance(tid, int) or tid < 0 or (unk is not None and tid == unk):
                return None
            return tid

        return {
            "user": one(MSG_USER),
            "tool": one(MSG_TOOL),
            "msg": one(MSG_MODEL),
            "think": one(CONTENT_THINK),
            "text": one(CONTENT_TEXT),
            "invoke": one(INVOKE_TAG),
            "end": one(END_MSG),
            "eos": one(END_SAMPLE),
        }

    def template_marks(self):
        """User-turn marks `(user_open_id, user_role_ids, turn_end_id)` for server `_marks_of`.

        User turns in the chat template are `<|message_user|><|content_text|>...<|end_message|>`.
        """
        u = self._channel_ids.get("user")
        t = self._channel_ids.get("text")
        e = self._channel_ids.get("end")
        if u is None or t is None or e is None:
            return None
        return (int(u), [int(t)], int(e))

    def assistant_end_id(self) -> int | None:
        """Assistant turn terminator token id (`<|content_model_end_sampling|>`)."""
        eos = self._channel_ids.get("eos")
        return int(eos) if eos is not None else None

    def think_marks(self) -> tuple[bytes, bytes] | None:
        """Native `(think_open_bytes, think_end_bytes)` for end-anchor reasoning alignment."""
        if not self._has_channel_ids:
            return None
        return (CONTENT_THINK.encode(), END_MSG.encode())

    def conductor_templates(self) -> dict[str, str] | None:
        """Native channel templates for Conductor SP2/SP3/SP4 prompt splices."""
        if not self._has_channel_ids or self._channel_ids.get("user") is None:
            return None
        tool_open = MSG_TOOL if self._channel_ids.get("tool") is not None else MSG_USER
        end_turn = END_MSG + (END_SAMPLE if self._channel_ids.get("eos") is not None else "")
        return {
            "turn_start": MSG_MODEL,
            "turn_end": END_MSG,
            "think_open": THINK_OPEN,
            "think_off": TEXT_OPEN,
            "think_close": CLOSE_THINK,
            "hidden_turn": f"{end_turn}{MSG_USER}{CONTENT_TEXT}{{text}}{END_MSG}{TEXT_OPEN}",
            "regen_turn": f"{end_turn}{tool_open}{CONTENT_TEXT}{{text}}{END_MSG}{TEXT_OPEN}",
            "image_tag": "<|content_image|>",
            "note_turn": f"{MSG_USER}{CONTENT_TEXT}{{text}}{END_MSG}",
        }

    def __getattr__(self, name: str):
        return getattr(self._tok, name)

    def __len__(self) -> int:
        return len(self._tok)

    def make_detokenizer(self, skip_special_tokens: bool = True, in_think: bool = False) -> Inkling2Detokenizer:
        return Inkling2Detokenizer(
            self._tok, self._channel_ids, skip_special_tokens=skip_special_tokens, in_think=in_think
        )

    @staticmethod
    def _canonical_messages(messages):
        """Parse stringified OpenAI tool_call JSON arguments into dicts for `chat_template.jinja`."""
        if not isinstance(messages, (list, tuple)):
            return messages
        out = None
        for idx, msg in enumerate(messages):
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                if out is not None:
                    out.append(msg)
                continue
            tcs = msg.get("tool_calls")
            if not isinstance(tcs, list):
                if out is not None:
                    out.append(msg)
                continue
            new_tcs = None
            for j, tc in enumerate(tcs):
                fn = tc.get("function") if isinstance(tc, dict) else None
                args = fn.get("arguments") if isinstance(fn, dict) else None
                if isinstance(args, str):
                    if new_tcs is None:
                        new_tcs = list(tcs[:j])
                    raw = args.strip()
                    try:
                        parsed = json.loads(raw) if raw else {}
                    except ValueError:
                        parsed = args
                    if isinstance(parsed, dict):
                        new_tcs.append({**tc, "function": {**fn, "arguments": parsed}})
                    else:
                        new_tcs.append(tc)
                elif new_tcs is not None:
                    new_tcs.append(tc)
            if new_tcs is not None:
                if out is None:
                    out = list(messages[:idx])
                out.append({**msg, "tool_calls": new_tcs})
            elif out is not None:
                out.append(msg)
        return out if out is not None else messages

    @staticmethod
    def _to_native_tags(text: str) -> str:
        # Inkling-2's template enforces effort natively (`Thinking effort level: 0`); injecting `<think></think>`
        # after `<|end_message|>` traps the model inside `<|content_text|>` and prevents `<|content_invoke_tool_json|>`.
        if text == OPEN_THINK + CLOSE_THINK:
            return ""
        # Standalone `</think>` (used by ThinkBudget.end_text) closes thinking on `<|end_message|>` regardless of
        # whether the next channel is `<|content_text|>` or `<|content_invoke_tool_json|>`.
        if text == CLOSE_THINK:
            return END_MSG
        if OPEN_THINK in text:
            text = text.replace(OPEN_THINK, THINK_OPEN)
        if CLOSE_THINK in text:
            text = text.replace(CLOSE_THINK, END_MSG + TEXT_OPEN)
        return text

    def __call__(self, *args, **kwargs):
        if args and isinstance(args[0], str):
            args = (self._to_native_tags(args[0]),) + args[1:]
        elif "text" in kwargs and isinstance(kwargs["text"], str):
            kwargs = {**kwargs, "text": self._to_native_tags(kwargs["text"])}
        return self._tok(*args, **kwargs)

    def apply_chat_template(self, messages, *args, **kwargs):
        kw = dict(kwargs)
        if kw.get("enable_thinking") is False or kw.get("reasoning_effort") == "off":
            kw["reasoning_effort"] = "none"
        elif kw.get("reasoning_effort") is None and kw.get("enable_thinking") is True:
            kw["reasoning_effort"] = "medium"
        kw.pop("enable_thinking", None)
        gen_prompt = bool(kw.get("add_generation_prompt")) and not bool(kw.get("continue_final_message"))
        open_think = gen_prompt and kw.get("reasoning_effort") != "none"
        open_text = gen_prompt and kw.get("reasoning_effort") == "none" and not kw.get("tools")
        res = self._tok.apply_chat_template(self._canonical_messages(messages), *args, **kw)
        if not open_think and not open_text:
            return res
        tag_str = THINK_OPEN if open_think else TEXT_OPEN
        if isinstance(res, str):
            return res if res.endswith(tag_str) else (res + tag_str)
        id_msg = self._channel_ids.get("msg")
        id_ch = self._channel_ids.get("think" if open_think else "text")
        if id_msg is None or id_ch is None:
            return res
        suffix = [id_msg, id_ch]
        if isinstance(res, list):
            return res if res[-2:] == suffix else (res + suffix)
        import torch
        if hasattr(res, "get") and "input_ids" in res:
            ids = res["input_ids"]
            if torch.is_tensor(ids):
                tail = ids[..., -2:].tolist()
                if tail != suffix and (ids.dim() < 2 or tail[0] != suffix):
                    suf = torch.tensor(suffix, dtype=ids.dtype, device=ids.device)
                    if ids.dim() == 2:
                        suf = suf.unsqueeze(0).expand(ids.shape[0], -1)
                    res["input_ids"] = torch.cat([ids, suf], dim=-1)
                    if "attention_mask" in res and torch.is_tensor(res["attention_mask"]):
                        am = res["attention_mask"]
                        ones = torch.ones((*am.shape[:-1], 2), dtype=am.dtype, device=am.device)
                        res["attention_mask"] = torch.cat([am, ones], dim=-1)
            elif isinstance(ids, list):
                if ids[-2:] != suffix:
                    res["input_ids"] = ids + suffix
                    if "attention_mask" in res and isinstance(res["attention_mask"], list):
                        res["attention_mask"] = res["attention_mask"] + [1, 1]
            return res
        if torch.is_tensor(res):
            tail = res[..., -2:].tolist()
            if tail != suffix and (res.dim() < 2 or tail[0] != suffix):
                suf = torch.tensor(suffix, dtype=res.dtype, device=res.device)
                if res.dim() == 2:
                    suf = suf.unsqueeze(0).expand(res.shape[0], -1)
                return torch.cat([res, suf], dim=-1)
        return res

    def encode(self, text, *args, **kwargs):
        if isinstance(text, str):
            text = self._to_native_tags(text)
        return self._tok.encode(text, *args, **kwargs)

    def decode(self, ids, skip_special_tokens: bool = False, **kwargs) -> str:
        if self._has_channel_ids and not kwargs:
            if isinstance(ids, int):
                seq = [ids]
            elif hasattr(ids, "tolist"):
                raw_list = ids.tolist()
                seq = [raw_list] if isinstance(raw_list, int) else list(raw_list)
            else:
                seq = list(ids)
            if len(seq) == 1 and not skip_special_tokens:
                return self._tok.decode(seq, skip_special_tokens=False)
            det = self.make_detokenizer(skip_special_tokens=skip_special_tokens)
            return det.flush(seq)
        raw = self._tok.decode(ids, skip_special_tokens=False, **kwargs)
        translated = translate_channel_text(raw)
        if skip_special_tokens:
            for st in getattr(self._tok, "all_special_tokens", ()):
                if st not in _KEEP_SPECIAL:
                    translated = translated.replace(st, "")
        return translated

    def batch_decode(self, sequences, skip_special_tokens: bool = False, **kwargs) -> list[str]:
        return [self.decode(seq, skip_special_tokens=skip_special_tokens, **kwargs) for seq in sequences]


def load_tokenizer(path: str) -> Inkling2Tokenizer:
    from transformers import AutoTokenizer
    return Inkling2Tokenizer(AutoTokenizer.from_pretrained(path))
