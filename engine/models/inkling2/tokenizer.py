"""Tokenizer wrapper translating Inkling 2 channel tags into `<think>` / `</think>` for server/stream.py."""

from __future__ import annotations

import json
import re

from server.stream import CLOSE_THINK, OPEN_THINK

THINK_OPEN = "<|message_model|><|content_thinking|>"
TEXT_OPEN = "<|message_model|><|content_text|>"
MSG_MODEL = "<|message_model|>"
INVOKE_TAG = "<|content_invoke_tool_json|>"
END_MSG = "<|end_message|>"
END_SAMPLE = "<|content_model_end_sampling|>"
_KEEP_SPECIAL = {OPEN_THINK, CLOSE_THINK, MSG_MODEL, INVOKE_TAG, END_MSG}

_THINK_RE = re.compile(re.escape(THINK_OPEN) + r"(.*?)" + re.escape(END_MSG), re.S)


def translate_channel_text(text: str) -> str:
    """Map `<|message_model|><|content_thinking|>...<|end_message|>` and `<|content_text|>` to stream tags,
    leaving `<|content_invoke_tool_json|>` channel calls intact for `channel_json`."""
    if not text:
        return text
    out = _THINK_RE.sub(lambda m: f"{OPEN_THINK}{m.group(1)}{CLOSE_THINK}", text)
    # Remove end-of-sampling closing sequence when not part of a tool call.
    idx_end_sample = out.find(END_SAMPLE)
    while idx_end_sample >= 0:
        if out.endswith(END_MSG + END_SAMPLE, 0, idx_end_sample + len(END_SAMPLE)):
            before_end = idx_end_sample - len(END_MSG)
            inv_before = out.rfind(INVOKE_TAG, 0, before_end)
            msg_before = out.rfind(MSG_MODEL, 0, before_end)
            if inv_before < 0 or (msg_before > inv_before):
                out = out[:before_end] + out[idx_end_sample + len(END_SAMPLE):]
                idx_end_sample = out.find(END_SAMPLE)
                continue
        out = out.replace(END_SAMPLE, "", 1)
        idx_end_sample = out.find(END_SAMPLE)

    # Streaming prefix cases where <|message_model|><|content_thinking|> opened cleanly.
    if THINK_OPEN in out:
        idx = out.find(THINK_OPEN)
        out = out[:idx] + OPEN_THINK + out[idx + len(THINK_OPEN):]
        invoke_idx = out.find(INVOKE_TAG, idx)
        msg_open_idx = out.find(MSG_MODEL, idx)
        bound = min(x for x in (invoke_idx, msg_open_idx, len(out)) if x >= 0)
        end_idx = out.find(END_MSG, idx, bound)
        if end_idx >= 0:
            out = out[:end_idx] + CLOSE_THINK + out[end_idx + len(END_MSG):]

    # Streaming transition when Detokenizer starts a new window at <|end_message|> after thinking:
    # `<|end_message|><|message_model|><|content_text|>` closes thinking cleanly into answer text.
    out = out.replace(END_MSG + TEXT_OPEN, CLOSE_THINK)
    out = out.replace(TEXT_OPEN, "")

    # Complete streaming thinking->tool transition: `<|end_message|><|message_model|>tool_name...`
    # when not already inside a tool-call payload.
    t_idx = out.find(END_MSG + MSG_MODEL)
    while t_idx >= 0 and (t_idx + len(END_MSG) + len(MSG_MODEL)) < len(out):
        inv_before = out.rfind(INVOKE_TAG, 0, t_idx)
        close_before = out.rfind(END_MSG, 0, t_idx)
        if inv_before < 0 or close_before > inv_before:
            out = out[:t_idx] + CLOSE_THINK + out[t_idx + len(END_MSG):]
            t_idx = out.find(END_MSG + MSG_MODEL, t_idx + len(CLOSE_THINK) + len(MSG_MODEL))
        else:
            t_idx = out.find(END_MSG + MSG_MODEL, t_idx + len(END_MSG) + len(MSG_MODEL))

    # Hold back unfinished channel boundaries at window end using U+FFFD so Detokenizer defers 1-2 tokens.
    if out.endswith(END_MSG + MSG_MODEL):
        out = out[:-len(END_MSG + MSG_MODEL)] + "\ufffd"
    elif out.endswith(MSG_MODEL):
        out = out[:-len(MSG_MODEL)] + "\ufffd"
    elif out.endswith(END_MSG) and INVOKE_TAG not in out:
        out = out[:-len(END_MSG)] + "\ufffd"

    # Strip orphan <|end_message|> only when not inside/carrying a channel tool call.
    if INVOKE_TAG not in out and MSG_MODEL not in out:
        out = out.replace(END_MSG, "")
    return out


class Inkling2Tokenizer:
    """Delegates to the HF tokenizer while translating Inkling 2 thinking/text channel tags on encode/decode."""

    def __init__(self, tok):
        self._tok = tok

    def __getattr__(self, name: str):
        return getattr(self._tok, name)

    def __len__(self) -> int:
        return len(self._tok)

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
        return self._tok.apply_chat_template(self._canonical_messages(messages), *args, **kw)

    def encode(self, text, *args, **kwargs):
        if isinstance(text, str):
            text = self._to_native_tags(text)
        return self._tok.encode(text, *args, **kwargs)

    def decode(self, ids, skip_special_tokens: bool = False, **kwargs) -> str:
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
