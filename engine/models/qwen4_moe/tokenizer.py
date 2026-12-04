"""Tokenizer wrapper for `Qwen/Qwen4-35B-A3B` preserving structural XML tool & reasoning tags.

In Qwen4's tokenizer (`Qwen4Tokenizer` tiktoken backend and `tokenizer-compat/` Hugging Face
fast tokenizer), `<think>`, `</think>`, `<tool_call>`, and `</tool_call>` are marked
`"special": true`. Plain `decode(ids, skip_special_tokens=True)` strips those tags and breaks
downstream XML tool-call and reasoning extraction.

This wrapper:
1. Prefers the native `Qwen4Tokenizer` (`trust_remote_code=True`) when `tiktoken` is available,
   and falls back cleanly to `<path>/tokenizer-compat/` (or standard `AutoTokenizer`) when
   `tiktoken` is not installed.
2. Keeps `<think>`, `</think>`, `<tool_call>`, and `</tool_call>` when `skip_special_tokens=True`
   while stripping turn/control/media/mask special tokens (`<|im_start|>`, `<|im_end|>`,
   `<|endoftext|>`, `<|MASK|>`, `<|vision_start|>`, etc.).
3. Normalizes `tool_calls[].function.arguments` from JSON strings to dicts and sanitizes
   `(enable_thinking, reasoning_effort)` kwargs so the Qwen4 Jinja template never raises on
   OpenAI-format tool histories or `'medium'` / conflicting thinking combinations.
"""

from __future__ import annotations

import inspect
import json
import os

from server.stream import CLOSE_THINK, OPEN_THINK, Detokenizer

KEEP_SPECIAL_TAGS = frozenset((
    "<tool_call>",
    "</tool_call>",
    OPEN_THINK,
    CLOSE_THINK,
))

_EFFORT_MAP = {
    "off": "off",
    "none": "off",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
}

_CTRL_TOKENS = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|audio_pad|>",
    "<|MASK|>",
    "<tool_response>",
    "</tool_response>",
)


class Qwen4TokenizerWrapper:
    """Thin proxy around Qwen4's tokenizer keeping structural tool/thinking tags under `skip_special_tokens=True`."""

    def __init__(self, tok):
        self._tok = tok
        drop_ids: set[int] = set()
        for st, sid in zip(getattr(tok, "all_special_tokens", ()), getattr(tok, "all_special_ids", ())):
            if st not in KEEP_SPECIAL_TAGS and sid is not None:
                drop_ids.add(int(sid))
        atd = getattr(tok, "added_tokens_decoder", None)
        if isinstance(atd, dict):
            for sid, obj in atd.items():
                content = getattr(obj, "content", None)
                is_sp = bool(getattr(obj, "special", False))
                if is_sp and content not in KEEP_SPECIAL_TAGS:
                    drop_ids.add(int(sid))
        eos_id = getattr(tok, "eos_token_id", None)
        if isinstance(eos_id, int):
            drop_ids.add(int(eos_id))
        elif isinstance(eos_id, (list, tuple)):
            for eid in eos_id:
                if isinstance(eid, int):
                    drop_ids.add(int(eid))
        get_vocab = getattr(tok, "get_vocab", None)
        if callable(get_vocab):
            vocab = get_vocab()
            for ctrl in _CTRL_TOKENS:
                cid = vocab.get(ctrl)
                if cid is not None:
                    drop_ids.add(int(cid))
            # Never strip preserved structural tags even if listed in eos/special sets.
            for keep in KEEP_SPECIAL_TAGS:
                kid = vocab.get(keep)
                if kid is not None:
                    drop_ids.discard(int(kid))
        self._drop_special_ids = frozenset(drop_ids)
        # Native `Qwen4Tokenizer.apply_chat_template` rejects any unknown kwarg (such as `tool_choice`
        # forwarded by the server). Inspect its named parameters once so extra kwargs are dropped cleanly.
        self._strict_template_params: frozenset[str] | None = None
        if type(tok).__name__ == "Qwen4Tokenizer":
            try:
                sig = inspect.signature(tok.apply_chat_template)
                self._strict_template_params = frozenset(
                    name for name, p in sig.parameters.items()
                    if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
                )
            except (TypeError, ValueError):
                self._strict_template_params = None

    def __getattr__(self, name: str):
        return getattr(self._tok, name)

    def __len__(self) -> int:
        return len(self._tok)

    def __call__(self, *args, **kwargs):
        return self._tok(*args, **kwargs)

    @staticmethod
    def _normalize_messages(messages):
        if not isinstance(messages, list):
            return messages
        out = []
        changed = False
        for m in messages:
            if not isinstance(m, dict) or not m.get("tool_calls"):
                out.append(m)
                continue
            tcs = []
            m_changed = False
            for tc in m["tool_calls"]:
                if not isinstance(tc, dict):
                    tcs.append(tc)
                    continue
                fn = tc.get("function")
                target = fn if isinstance(fn, dict) else tc
                args = target.get("arguments")
                if isinstance(args, str):
                    s = args.strip()
                    if s:
                        try:
                            parsed = json.loads(s)
                            if isinstance(parsed, dict):
                                if isinstance(fn, dict):
                                    tc = {**tc, "function": {**fn, "arguments": parsed}}
                                else:
                                    tc = {**tc, "arguments": parsed}
                                m_changed = True
                        except Exception:  # noqa: BLE001
                            pass
                    else:
                        if isinstance(fn, dict):
                            tc = {**tc, "function": {**fn, "arguments": {}}}
                        else:
                            tc = {**tc, "arguments": {}}
                        m_changed = True
                tcs.append(tc)
            if m_changed:
                out.append({**m, "tool_calls": tcs})
                changed = True
            else:
                out.append(m)
        return out if changed else messages

    @staticmethod
    def _normalize_template_kwargs(kwargs: dict) -> dict:
        kw = dict(kwargs)
        et = kw.get("enable_thinking", None)
        re_val = kw.get("reasoning_effort", None)
        if isinstance(re_val, str):
            mapped = _EFFORT_MAP.get(re_val.strip().lower())
            if mapped is not None:
                re_val = mapped
                kw["reasoning_effort"] = re_val
        if et is False and re_val not in (None, "off"):
            kw["reasoning_effort"] = "off"
        elif et is True and re_val == "off":
            kw["enable_thinking"] = False
        return kw

    def apply_chat_template(self, messages, *args, **kwargs):
        norm_msgs = self._normalize_messages(messages)
        norm_kw = self._normalize_template_kwargs(kwargs)
        if self._strict_template_params is not None:
            norm_kw = {k: v for k, v in norm_kw.items() if k in self._strict_template_params}
        return self._tok.apply_chat_template(norm_msgs, *args, **norm_kw)

    def encode(self, *args, **kwargs):
        return self._tok.encode(*args, **kwargs)

    @staticmethod
    def _to_id_list(ids) -> list[int]:
        if isinstance(ids, int):
            return [ids]
        if hasattr(ids, "tolist"):
            raw = ids.tolist()
            return [int(raw)] if isinstance(raw, int) else [int(x) for x in raw]
        return [int(x) for x in ids]

    def decode(self, ids, skip_special_tokens: bool = False, **kwargs) -> str:
        if not skip_special_tokens or not self._drop_special_ids:
            return self._tok.decode(ids, skip_special_tokens=skip_special_tokens, **kwargs)
        seq = self._to_id_list(ids)
        drop = self._drop_special_ids
        kept = [i for i in seq if i not in drop]
        if not kept:
            return ""
        return self._tok.decode(kept, skip_special_tokens=False, **kwargs)

    def batch_decode(self, sequences, skip_special_tokens: bool = False, **kwargs) -> list[str]:
        return [self.decode(seq, skip_special_tokens=skip_special_tokens, **kwargs) for seq in sequences]

    def make_detokenizer(self, skip_special_tokens: bool = True, in_think: bool = False) -> Detokenizer:
        return Detokenizer(lambda ids: self.decode(ids, skip_special_tokens=skip_special_tokens))


def load_tokenizer(path: str) -> Qwen4TokenizerWrapper:
    """Load Qwen4 tokenizer, preferring native `Qwen4Tokenizer` if `tiktoken` is installed, else `tokenizer-compat/`."""
    from transformers import AutoTokenizer

    compat_dir = os.path.join(path, "tokenizer-compat")
    have_tiktoken = False
    try:
        import tiktoken  # noqa: F401
        have_tiktoken = True
    except ImportError:
        have_tiktoken = False

    if have_tiktoken and os.path.isfile(os.path.join(path, "tokenization_qwen4.py")):
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        return Qwen4TokenizerWrapper(tok)
    if os.path.isdir(compat_dir) and os.path.isfile(os.path.join(compat_dir, "tokenizer.json")):
        tok = AutoTokenizer.from_pretrained(compat_dir)
        return Qwen4TokenizerWrapper(tok)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    return Qwen4TokenizerWrapper(tok)
