"""Tokenizer wrapper translating Inkling 2 channel tags into `<think>` / `</think>` for server/stream.py."""

from __future__ import annotations

import re

from server.stream import CLOSE_THINK, OPEN_THINK

THINK_OPEN = "<|message_model|><|content_thinking|>"
TEXT_OPEN = "<|message_model|><|content_text|>"
END_MSG = "<|end_message|>"
END_SAMPLE = "<|content_model_end_sampling|>"

_THINK_RE = re.compile(re.escape(THINK_OPEN) + r"(.*?)" + re.escape(END_MSG), re.S)


def translate_channel_text(text: str) -> str:
    """Map `<|message_model|><|content_thinking|>...<|end_message|>` and `<|content_text|>` to stream tags,
    leaving `<|content_invoke_tool_json|>` channel calls intact for `channel_json`."""
    if not text:
        return text
    out = _THINK_RE.sub(lambda m: f"{OPEN_THINK}{m.group(1)}{CLOSE_THINK}", text)
    # Streaming prefix cases where <|end_message|> has not arrived yet or closes cleanly later.
    if THINK_OPEN in out:
        idx = out.find(THINK_OPEN)
        out = out[:idx] + OPEN_THINK + out[idx + len(THINK_OPEN):]
        # Only convert the thinking block's own <|end_message|>, never a later tool call's <|end_message|>
        invoke_idx = out.find("<|content_invoke_tool_json|>", idx)
        msg_open_idx = out.find("<|message_model|>", idx)
        bound = min(x for x in (invoke_idx, msg_open_idx, len(out)) if x >= 0)
        end_idx = out.find(END_MSG, idx, bound)
        if end_idx >= 0:
            out = out[:end_idx] + CLOSE_THINK + out[end_idx + len(END_MSG):]
    out = out.replace(TEXT_OPEN, "")
    out = out.replace(END_SAMPLE, "")
    # Strip orphan <|end_message|> only when not inside/ending an invoke_tool_json call.
    if "<|content_invoke_tool_json|>" not in out:
        out = out.replace(END_MSG, "")
    return out


class Inkling2Tokenizer:
    """Delegates to the HF tokenizer while translating Inkling 2 thinking/text channel tags on decode."""

    def __init__(self, tok):
        self._tok = tok

    def __getattr__(self, name: str):
        return getattr(self._tok, name)

    def __call__(self, *args, **kwargs):
        return self._tok(*args, **kwargs)

    def apply_chat_template(self, *args, **kwargs):
        return self._tok.apply_chat_template(*args, **kwargs)

    def encode(self, *args, **kwargs):
        return self._tok.encode(*args, **kwargs)

    def decode(self, ids, skip_special_tokens: bool = False, **kwargs) -> str:
        raw = self._tok.decode(ids, skip_special_tokens=False, **kwargs)
        translated = translate_channel_text(raw)
        if skip_special_tokens:
            for st in getattr(self._tok, "all_special_tokens", ()):
                if st not in (OPEN_THINK, CLOSE_THINK):
                    translated = translated.replace(st, "")
        return translated

    def batch_decode(self, sequences, skip_special_tokens: bool = False, **kwargs) -> list[str]:
        return [self.decode(seq, skip_special_tokens=skip_special_tokens, **kwargs) for seq in sequences]


def load_tokenizer(path: str) -> Inkling2Tokenizer:
    from transformers import AutoTokenizer
    return Inkling2Tokenizer(AutoTokenizer.from_pretrained(path))
