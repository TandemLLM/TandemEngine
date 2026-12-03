"""Tokenizer wrapper for `openbmb/MiniCPM5-15B-A2.5B` preserving structural XML tool tags.

In OpenBMB's `tokenizer.json`, the XML tool-call tags `<function`, `</function>`, `<param`, `</param>`,
`<tool_call>`, and `</tool_call>` are flagged `"special": true`. Plain `tok.decode(ids, skip_special_tokens=True)`
strips those tags, leaving bare attributes (` name="foo">`) that cannot be parsed as tool calls.

This wrapper keeps structural tool and reasoning tags when `skip_special_tokens=True` while stripping all
control/turn/EOS special tokens (`<s>`, `</s>`, `<|im_start|>`, `<|im_end|>`, `<unk>`, etc.), and exposes
`make_detokenizer(skip_special_tokens=..., in_think=...)` so streaming SSE and batch responses behave identically.
"""

from __future__ import annotations

import json

from server.stream import CLOSE_THINK, OPEN_THINK, Detokenizer

KEEP_SPECIAL_TAGS = frozenset((
    "<function",
    "</function>",
    "<param",
    "</param>",
    "<tool_call>",
    "</tool_call>",
    OPEN_THINK,
    CLOSE_THINK,
))


class MiniCPM5Tokenizer:
    """Thin proxy around MiniCPM5's HuggingFace tokenizer keeping XML tool tags under `skip_special_tokens=True`."""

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
            for ctrl in ("<s>", "</s>", "<|im_start|>", "<|im_end|>", "<unk>"):
                cid = vocab.get(ctrl)
                if cid is not None:
                    drop_ids.add(int(cid))
        self._drop_special_ids = frozenset(drop_ids)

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

    def apply_chat_template(self, messages, *args, **kwargs):
        return self._tok.apply_chat_template(self._normalize_messages(messages), *args, **kwargs)

    def encode(self, *args, **kwargs):
        return self._tok.encode(*args, **kwargs)

    def _to_id_list(self, ids) -> list[int]:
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


def load_tokenizer(path: str) -> MiniCPM5Tokenizer:
    from transformers import AutoTokenizer
    return MiniCPM5Tokenizer(AutoTokenizer.from_pretrained(path))
