"""MiniCPM-o 5.5 Full-Duplex `/v1/realtime` Session Engine (`FcDuplex`).

Matches `TEngine/serve/duplex.tdm`, `TEngine/serve/duplex_wire.tdm`, and
`TandemApp/chatd/call_duplex.py`:
  - Verifies all 50+ duplex control token IDs (`248044..248167`) against the loaded tokenizer.
  - Maintains an owned isolated `FlashNextState` + streaming `WhisperAudioStream` + `TTSKVCache`
    + `VocoderStream` per WebSocket session (serialized safely under the engine lock).
  - Supports binary media units (`tag=17`, `<BIIII` + 32,000 B 16 kHz PCM16 + optional JPEG) and
    JSON `session.update`, `duplex.unit`, `duplex.interrupt`, `duplex.text_inject`,
    `duplex.tool_result`, and `duplex.reset`.
  - Streams `session.ready`, `duplex.state`, `duplex.text.delta`, `duplex.thinking.delta`,
    `duplex.tool_call`, `duplex.unit_done`, `duplex.context_limit`, `duplex.error`, and binary
    `tag=3` (`<BII` = `tag=3, epoch, 24000` + 24 kHz PCM16).
"""

from __future__ import annotations

import base64
import html
import json
import math
import re
import struct
import threading
import time
from typing import Callable

import numpy as np
import torch

from engine.models.minicpm_o.audio import audio_tokens_for_samples
from engine.models.minicpm_o.vision import OmniMMContext, build_canvas_mrope_3d
from engine.models.minicpm_o.vocoder import VocoderStream
from engine.vision import Span

DX_META_MAX = 192
DX_JPEG_MAX = 1_048_576

# Verified MiniCPM-o 5.5 duplex token IDs.
DX_ENDTEXT = 248044
DX_IM_START = 248045
DX_IM_END = 248046
DX_TOOL = 248058
DX_TOOL_END = 248059
DX_RESPONSE = 248066
DX_RESPONSE_END = 248067
DX_THINK = 248068
DX_THINK_END = 248069
DX_AUDIO = 248070
DX_AUDIO_END = 248071
DX_IMAGE = 248078
DX_IMAGE_END = 248079
DX_UNIT_START = 248094
DX_UNIT_END = 248095
DX_SPK_BOS = 248097
DX_SPK = 248098
DX_SPK_EOS = 248099
DX_TTS_BOS = 248100
DX_TTS_EOS = 248101
DX_LISTEN = 248102
DX_SPEAK = 248103
DX_INTERRUPT_ID = 248104
DX_CHUNK = 248114
DX_CHUNK_TTS = 248116
DX_TTS_PAD = 248117
DX_TURN = 248143
DX_VIDEO = 248144
DX_VIDEO_END = 248145
DX_USER_AUDIO = 248146
DX_USER_AUDIO_END = 248147
DX_INPUT_EVENT = 248148
DX_INPUT_EVENT_END = 248149
DX_TOOL_RESP_EVENT = 248150
DX_TOOL_RESP_EVENT_END = 248151
DX_TOOL_CALL_ID = 248152
DX_TOOL_CALL_ID_END = 248153
DX_TOOL_STARTED = 248154
DX_EVENT_BUDGET = 248155
DX_TOOL_RESP_STREAMING = 248156
DX_STANDALONE_EVENT = 248157
DX_STANDALONE_EVENT_END = 248158
DX_SPOKEN = 248159
DX_SPOKEN_END = 248160
DX_NON_SPOKEN = 248161
DX_NON_SPOKEN_END = 248162
DX_NO_ACTION = 248163
DX_NON_SPOKEN_EOS = 248164
DX_NON_SPOKEN_BUDGET = 248165
DX_NON_SPOKEN_HOLD = 248166
DX_NON_SPOKEN_ABORT = 248167

_REQUIRED_TOKENS: tuple[tuple[str, int], ...] = (
    ("<|endoftext|>", DX_ENDTEXT),
    ("<|im_start|>", DX_IM_START),
    ("<|im_end|>", DX_IM_END),
    ("<tool_call>", DX_TOOL),
    ("</tool_call>", DX_TOOL_END),
    ("<tool_response>", DX_RESPONSE),
    ("</tool_response>", DX_RESPONSE_END),
    ("<think>", DX_THINK),
    ("</think>", DX_THINK_END),
    ("<|audio_start|>", DX_AUDIO),
    ("<|audio_end|>", DX_AUDIO_END),
    ("<image>", DX_IMAGE),
    ("</image>", DX_IMAGE_END),
    ("<unit>", DX_UNIT_START),
    ("</unit>", DX_UNIT_END),
    ("<|spk_bos|>", DX_SPK_BOS),
    ("<|spk|>", DX_SPK),
    ("<|spk_eos|>", DX_SPK_EOS),
    ("<|tts_bos|>", DX_TTS_BOS),
    ("<|tts_eos|>", DX_TTS_EOS),
    ("<|listen|>", DX_LISTEN),
    ("<|speak|>", DX_SPEAK),
    ("<|interrupt|>", DX_INTERRUPT_ID),
    ("<|chunk_eos|>", DX_CHUNK),
    ("<|chunk_tts_eos|>", DX_CHUNK_TTS),
    ("<|tts_pad|>", DX_TTS_PAD),
    ("<|turn_eos|>", DX_TURN),
    ("<user_video_slot>", DX_VIDEO),
    ("</user_video_slot>", DX_VIDEO_END),
    ("<user_audio_slot>", DX_USER_AUDIO),
    ("</user_audio_slot>", DX_USER_AUDIO_END),
    ("<input_event_slot>", DX_INPUT_EVENT),
    ("</input_event_slot>", DX_INPUT_EVENT_END),
    ("<tool_response_event>", DX_TOOL_RESP_EVENT),
    ("</tool_response_event>", DX_TOOL_RESP_EVENT_END),
    ("<tool_call_id>", DX_TOOL_CALL_ID),
    ("</tool_call_id>", DX_TOOL_CALL_ID_END),
    ("<|tool_started|>", DX_TOOL_STARTED),
    ("<|event_budget_reached|>", DX_EVENT_BUDGET),
    ("<|tool_response_streaming|>", DX_TOOL_RESP_STREAMING),
    ("<standalone_event>", DX_STANDALONE_EVENT),
    ("</standalone_event>", DX_STANDALONE_EVENT_END),
    ("<ai_spoken_slot>", DX_SPOKEN),
    ("</ai_spoken_slot>", DX_SPOKEN_END),
    ("<ai_non_spoken_slot>", DX_NON_SPOKEN),
    ("</ai_non_spoken_slot>", DX_NON_SPOKEN_END),
    ("<|no_action|>", DX_NO_ACTION),
    ("<|non_spoken_eos|>", DX_NON_SPOKEN_EOS),
    ("<|non_spoken_budget_reached|>", DX_NON_SPOKEN_BUDGET),
    ("<|non_spoken_hold|>", DX_NON_SPOKEN_HOLD),
    ("<|non_spoken_abort|>", DX_NON_SPOKEN_ABORT),
)


def verify_duplex_tokens(tok) -> bool:
    """Confirm every duplex control token ID matches the checkpoint tokenizer."""
    if tok is None:
        return False
    for text, expected in _REQUIRED_TOKENS:
        got = tok.convert_tokens_to_ids(text)
        if got != expected:
            return False
    return True


def _format_tools_xml(tools: list | None) -> tuple[str, dict[str, dict]]:
    if not tools:
        return "", {}
    if not isinstance(tools, list):
        raise ValueError("tools must be a list")
    normalized = []
    schemas: dict[str, dict] = {}
    for item in tools:
        if not isinstance(item, dict):
            raise ValueError("tool entry must be an object")
        kind = item.get("type")
        if kind is not None and kind != "function":
            raise ValueError(f"unsupported tool type: {kind!r}")
        fn = item.get("function") if "function" in item else item
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise ValueError("tool function requires non-empty name")
        entry: dict = {"name": fn["name"]}
        if "description" in fn and fn["description"] is not None:
            if not isinstance(fn["description"], str):
                raise ValueError("tool description must be a string")
            entry["description"] = fn["description"]
        params = fn.get("parameters")
        if params is None:
            params = {}
        elif not isinstance(params, dict):
            raise ValueError("tool parameters must be an object")
        entry["parameters"] = params
        if "strict" in fn and fn["strict"] is not None:
            if not isinstance(fn["strict"], bool):
                raise ValueError("tool strict must be a boolean")
            entry["strict"] = fn["strict"]
        normalized.append({"type": "function", "function": entry})
        schemas[fn["name"]] = params
    return f"<tools>\n{json.dumps(normalized)}\n</tools>\n", schemas


def _fc_prefix(has_vision: bool, thinking: bool) -> str:
    parts = [
        "You are operating in duplex Agent mode. The timeline is organized into units of approximately one second. ",
    ]
    if has_vision:
        parts.append("In the user_video_slot, you receive one frame of the user's video for the current unit. ")
    parts.append(
        "In the user_audio_slot, you receive the user's speech for the current unit. "
        "When you need to speak, make a speak decision in the ai_spoken_slot and generate the text to be spoken "
        "during the current unit; otherwise, make a listen decision. In the ai_non_spoken_slot, you may generate "
        "tool_call content"
    )
    parts.append(" or think content" if thinking else ", but you must not generate think content")
    parts.append(
        "; if no additional action is needed, generate no_action. In the input_event_slot, you receive tool results "
        "or other independent event information. Unless there are other special requirements, you must follow these "
        "interaction principles: you should not speak while the user is speaking. You should begin replying to the "
        "user in the unit where the user finishes expressing their intent. If the user's intent can be answered "
        "without any tool call, you should only generate the text to be spoken in the ai_spoken_slot. If the user's "
        "request requires a tool call to fulfill, then in that same unit you should begin generating a short filler "
        "sentence in the ai_spoken_slot to acknowledge the task, and at the same time begin generating the tool call "
        "content in the ai_non_spoken_slot of that unit. Speak using the voice in the following audio."
    )
    return "".join(parts)


_XML_FUNC_RE = re.compile(r'^\s*<function\s+name\s*=\s*(["\'])(.*?)\1\s*(?:/>|>(.*)</function>)\s*$', re.S)
_XML_PARAM_RE = re.compile(
    r'<param\s+name\s*=\s*(["\'])(.*?)\1\s*(?:/>|>(?:<!\[CDATA\[(.*?)\]\]>|([^<]*))</param>)',
    re.S,
)


def _parse_duplex_tool_call(body: str, schemas: dict[str, dict]) -> tuple[str, dict] | None:
    """Parse MiniCPM4 XML or JSON tool call inside `<tool_call>...</tool_call>`."""
    s = body.strip()
    if s.startswith("<function"):
        m = _XML_FUNC_RE.match(s)
        if not m:
            return None
        name = html.unescape(m.group(2))
        if name not in schemas:
            return None
        inner = m.group(3) or ""
        props = schemas[name].get("properties") or {}
        args: dict = {}
        for pm in _XML_PARAM_RE.finditer(inner):
            key = html.unescape(pm.group(2))
            if props and key not in props:
                return None
            raw_val = pm.group(3) if pm.group(3) is not None else html.unescape(pm.group(4) or "")
            prop_type = (props.get(key) or {}).get("type")
            if prop_type == "string" or prop_type is None:
                args[key] = raw_val
            else:
                try:
                    args[key] = json.loads(raw_val)
                except ValueError:
                    args[key] = raw_val
        for req in schemas[name].get("required") or ():
            if req not in args:
                return None
        return name, args
    try:
        obj = json.loads(s)
    except ValueError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return None
    name = obj["name"]
    if name not in schemas:
        return None
    args = obj.get("arguments") or {}
    if not isinstance(args, dict):
        return None
    for req in schemas[name].get("required") or ():
        if req not in args:
            return None
    return name, args


class _IncrementalTextDecoder:
    """UTF-8-safe incremental tokenizer decoder for streaming deltas."""

    def __init__(self, tok):
        self.tok = tok
        self._ids: list[int] = []
        self._emitted = ""

    def reset(self) -> None:
        self._ids.clear()
        self._emitted = ""

    def push(self, tid: int) -> str:
        self._ids.append(int(tid))
        text = self.tok.decode(self._ids, skip_special_tokens=False)
        if text.endswith("\ufffd"):
            return ""
        if text.startswith(self._emitted):
            delta = text[len(self._emitted):]
            self._emitted = text
            return delta
        self._emitted = text
        return text


class MiniCPMODuplexSession:
    """One stateful `/v1/realtime` full-duplex WebSocket session."""

    def __init__(self, session_id: str, serving, tok, audio_enc, tts, vocoder, voices,
                 *, vision=None, gpu_lock: threading.Lock | None = None,
                 max_len: int = 8192):
        self.session_id = session_id
        self.serving = serving
        self.fn = serving.fn
        self.tok = tok
        self.audio_enc = audio_enc
        self.tts = tts
        self.vocoder = vocoder
        self.voices = voices
        self.vision = vision
        self.gpu_lock = gpu_lock or threading.Lock()
        self.max_len = min(int(max_len), int(serving.max_len))

        self.st = None
        self.audio_stream = None
        self.tts_kv = None
        self.voc_stream: VocoderStream | None = None
        self.voice_snap = None
        self.cancel_event = threading.Event()

        self.ready = False
        self.paused = False
        self.speaking = False
        self.speak_units = 0
        self.force_next = False
        self.epoch = 0
        self.seq = 0
        self.have_seq = False
        self.budget = 24
        self.threshold = 0.5
        self.prob = 0.0
        self.thinking = False
        self.fc = False
        self.tool_schemas: dict[str, dict] = {}
        self.tools_raw: list = []
        self.sys_prompt = ""
        self.voice_id = "default"
        self.sys_ids: list[int] = []
        self.sys_prefix = 0

        self.stream_dec = _IncrementalTextDecoder(tok)
        self.ns_dec = _IncrementalTextDecoder(tok)
        self.ns_open = 0
        self.ns_payload = 0
        self.ns_owed = False
        self.ns_abort = False
        self.tool_buf = ""
        self.call_count = 0
        self.waiting_tool = 0

        self.buffered_codes: list[int] = []
        self._last_logits: torch.Tensor | None = None
        self._last_hidden: torch.Tensor | None = None
        self._started_ns = 0
        self._prefill_ms = 0
        self._first_pcm_ms = 0

    def close(self) -> None:
        self.cancel_event.set()
        self.st = None
        self.audio_stream = None
        self.tts_kv = None
        self.voc_stream = None
        self.ready = False

    def cancel_active(self) -> None:
        self.cancel_event.set()

    def _end_speech(self) -> None:
        self.speaking = False
        self.speak_units = 0
        if self.tts_kv is not None:
            self.tts_kv.reset()
        self.buffered_codes.clear()
        self.voc_stream = None
        self.stream_dec.reset()

    def _clear_ns(self) -> None:
        self.ns_open = 0
        self.ns_payload = 0
        self.ns_owed = False
        self.ns_abort = False
        self.tool_buf = ""
        self.ns_dec.reset()

    def _barge(self) -> None:
        self.epoch = (self.epoch + 1) & 0xFFFFFFFF
        self.force_next = True
        self.waiting_tool = 0
        pending = bool(self.ns_open or self.ns_owed or self.ns_abort)
        self._clear_ns()
        if pending:
            self.ns_abort = True
        self._end_speech()

    def _state_name(self) -> str:
        if self.paused:
            return "paused"
        if self.waiting_tool > 0:
            return "tool_call"
        return "speaking" if self.speaking else "listening"

    def _fits(self, extra_rows: int) -> bool:
        if self.st is None:
            return False
        limit = self.max_len
        pos = self.st.length
        return limit > 1024 and pos <= (limit - 1024) and extra_rows <= (limit - pos)

    def _reserve(self) -> int:
        return self.budget + ((DX_META_MAX + 7) if self.fc else 3)

    def _emit_json(self, send_text: Callable[[str], None], obj: dict) -> None:
        send_text(json.dumps(obj, separators=(",", ":")))

    def _emit_error(self, send_text: Callable[[str], None], msg: str) -> None:
        self._emit_json(send_text, {"type": "duplex.error", "message": msg})

    def _emit_event(self, send_text: Callable[[str], None], event_type: str, state: str,
                    delta: str | None = None) -> None:
        obj: dict = {
            "type": event_type,
            "state": state,
            "gen_epoch": int(self.epoch),
            "unit_seq": int(self.seq),
            "p_speak": round(float(self.prob), 6),
        }
        if delta is not None:
            obj["delta"] = delta
        else:
            obj["kv_pos"] = int(self.st.length if self.st is not None else 0)
            obj["kv_max"] = int(self.max_len)
            obj["prefill_ms"] = int(self._prefill_ms)
            obj["first_pcm_ms"] = int(self._first_pcm_ms)
        self._emit_json(send_text, obj)

    def _emit_pcm(self, send_bin: Callable[[bytes], None], pcm_bytes: bytes) -> None:
        if not pcm_bytes or self.cancel_event.is_set():
            return
        hdr = struct.pack("<BII", 3, int(self.epoch), 24000)
        send_bin(hdr + pcm_bytes)
        if self._first_pcm_ms == 0 and self._started_ns > 0:
            self._first_pcm_ms = int((time.monotonic_ns() - self._started_ns) // 1_000_000)

    def _encode_ordinary(self, text: str) -> list[int]:
        if not text:
            return []
        return list(self.tok.encode(text, add_special_tokens=False))

    def _build_system_ids(self, system_prompt: str, tools: list | None, thinking: bool,
                          ref_samples: int) -> tuple[list[int], int, bool, dict[str, dict]]:
        defs_xml, schemas = _format_tools_xml(tools)
        fc = bool(schemas or thinking)
        ids: list[int] = [DX_IM_START] + self._encode_ordinary("system\n")
        if fc:
            ids.extend(self._encode_ordinary(_fc_prefix(self.vision is not None, thinking)))
        else:
            ids.extend(self._encode_ordinary("Streaming Omni Conversation.\n"))
            ids.extend(self._encode_ordinary(system_prompt))
            ids.extend(self._encode_ordinary("\nRespond directly without thinking aloud."))
            ids.extend(self._encode_ordinary("\nUse the <reserved_53> voice." if ref_samples == 0 else "\n"))
        prefix = 0
        if ref_samples > 0:
            ids.append(DX_AUDIO)
            prefix = len(ids)
            ids.append(DX_AUDIO_END)
        if fc:
            ids.extend(self._encode_ordinary(system_prompt))
        if schemas:
            ids.extend(self._encode_ordinary(
                "You are provided with function signatures within <tools></tools> XML tags:\n"
                + defs_xml
                + "\nTool usage guidelines:\n"
                "- You may call zero or more functions. If no function calls are needed, just answer normally "
                "and do not include any <function ... </function>.\n"
                "- When calling a function, return an XML object within <function ... </function> using:\n"
                "<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n"
                "- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA "
                "block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>"
            ))
        ids.append(DX_IM_END)
        if prefix == 0:
            prefix = len(ids)
        return ids, prefix, fc, schemas

    def _append_tokens(self, ids: list[int], *, mm=None, need_logits: bool = True) -> None:
        if not ids:
            return
        t_ids = torch.tensor(ids, dtype=torch.long, device=self.fn.device)
        logits, hidden = self.fn.append_with_hidden(t_ids, self.st, mm=mm, need_logits=need_logits)
        self._last_logits = logits[-1] if logits is not None else None
        self._last_hidden = hidden[-1]

    def _prepare(self, send_text: Callable[[str], None], *, update: dict | None = None) -> None:
        if update is not None:
            voice_id = str(update.get("voice") or self.voice_id or "default")
            snap = self.voices.snapshot(voice_id)
            if snap is None:
                self._emit_error(send_text, f"unknown voice: {voice_id}")
                return
            sys_prompt = str(update.get("system_prompt") or "")
            tools = update.get("tools")
            thinking = bool(update.get("thinking", False))
            budget = int(update.get("max_unit_tokens", 24))
            threshold = float(update.get("p_speak_threshold", 0.5))
            if not (3 <= budget <= 64) or not (0.0 <= threshold <= 1.0) or math.isnan(threshold):
                self._emit_error(send_text, "invalid session.update parameters")
                return
            try:
                sys_ids, sys_prefix, fc, schemas = self._build_system_ids(
                    sys_prompt, tools, thinking, snap.ref_audio_samples,
                )
            except ValueError as exc:
                self._emit_error(send_text, str(exc))
                return
            self.voice_snap = snap
            self.voice_id = snap.id
            self.sys_prompt = sys_prompt
            self.tools_raw = list(tools or ())
            self.thinking = thinking
            self.budget = budget
            self.threshold = threshold
            self.sys_ids = sys_ids
            self.sys_prefix = sys_prefix
            self.fc = fc
            self.tool_schemas = schemas

        if self.voice_snap is None:
            self._emit_error(send_text, "session.update required")
            return

        with self.gpu_lock:
            if self.st is None:
                self.st = self.fn.new_state(self.max_len)
            else:
                self.fn.reset(self.st)
            self.st.delta = 0
            self.st.mm = None
            if self.audio_stream is None:
                self.audio_stream = self.audio_enc.new_stream()
            else:
                self.audio_stream.reset()
            if self.tts_kv is None:
                self.tts_kv = self.tts.new_kv()
            else:
                self.tts_kv.reset()

            # Prefill system prompt (and optional reference audio prompt inside `<|audio_start|>...<|audio_end|>`).
            if self.voice_snap.ref_audio_pcm16 is not None and self.voice_snap.ref_audio_samples > 0:
                pcm_f32 = np.frombuffer(self.voice_snap.ref_audio_pcm16, dtype="<i2").astype(np.float32) / 32768.0
                ref_emb = self.audio_enc.encode_pcm(pcm_f32)
                n_ref = int(ref_emb.shape[0])
                full_ids = (
                    list(self.sys_ids[:self.sys_prefix])
                    + [0] * n_ref
                    + list(self.sys_ids[self.sys_prefix:])
                )
                pos1 = torch.arange(len(full_ids), dtype=torch.long)
                pos3 = torch.stack((pos1, pos1, pos1), dim=0)
                mm = OmniMMContext(
                    full_ids, [Span(self.sys_prefix, n_ref, 0, offset=0)],
                    [("aud", None)], pos3, 0, pre_embeds={0: ref_emb},
                )
                self._append_tokens(full_ids, mm=mm, need_logits=False)
            else:
                self._append_tokens(self.sys_ids, need_logits=False)

        self._end_speech()
        self._clear_ns()
        self.waiting_tool = 0
        self.epoch = (self.epoch + 1) & 0xFFFFFFFF
        self.have_seq = False
        self.seq = 0
        self.force_next = False
        self.paused = False
        self.ready = True
        self._emit_json(send_text, {
            "type": "session.ready",
            "session_id": self.session_id,
            "voice": self.voice_snap.id,
            "sample_rate_in": 16000,
            "sample_rate_out": 24000,
            "unit_ms": 1000,
            "gen_epoch": int(self.epoch),
            "kv_pos": int(self.st.length),
            "kv_max": int(self.max_len),
        })

    def _video_mode(self, jpeg_bytes: bytes | None) -> int:
        if not jpeg_bytes:
            return 0
        if not self.speaking:
            return 1
        return 2 if (self.speak_units % 3 == 0) else 0

    def _pick_masked(self, ordinary: bool, allowed: tuple[int, ...]) -> int:
        logits = self._last_logits
        if logits is None:
            logits = self.fn.final(self._last_hidden.unsqueeze(0))[0]
        top = int(torch.argmax(logits).item())
        if (ordinary and top < DX_ENDTEXT) or top in allowed:
            return top
        best_id = -1
        best_val = -float("inf")
        if ordinary:
            sub = logits[:DX_ENDTEXT]
            idx = int(torch.argmax(sub).item())
            best_id, best_val = idx, float(sub[idx].item())
        for cid in allowed:
            if cid >= 0:
                v = float(logits[cid].item())
                if v > best_val:
                    best_id, best_val = cid, v
        return best_id

    def _step_one(self, tok_id: int) -> None:
        self._append_tokens([int(tok_id)], need_logits=True)

    def _close_spoken(self, term: int | None) -> None:
        seq: list[int] = []
        if term is not None:
            seq.append(term)
        if self.fc and term == DX_TURN:
            seq.append(DX_CHUNK)
        seq.append(DX_SPOKEN_END)
        seq.append(DX_NON_SPOKEN if self.fc else DX_UNIT_END)
        self._append_tokens(seq, need_logits=self.fc)

    def _close_ns(self, term: int) -> None:
        if term in (DX_NON_SPOKEN_BUDGET, DX_NON_SPOKEN_HOLD):
            self.ns_owed = (self.ns_open == 0)
        else:
            self._clear_ns()
        self._append_tokens([term, DX_NON_SPOKEN_END, DX_UNIT_END], need_logits=False)

    def _begin_speech(self) -> None:
        self.tts_kv.reset()
        self.voc_stream = VocoderStream(
            self.vocoder,
            spk_emb=self.voice_snap.spk_emb,
            prompt_tokens=self.voice_snap.prompt_tokens,
            prompt_mel_tc=self.voice_snap.prompt_mel_tc,
            duplex_prefix=True,
            cancel_event=self.cancel_event,
        )
        self.buffered_codes = [4218, 4218, 4218]
        self.speaking = True
        self.stream_dec.reset()

    def _synth_duplex_audio(self, text_ids: list[int], hidden: torch.Tensor | None,
                            final_chunk: bool, send_bin: Callable[[bytes], None]) -> None:
        new_codes = self.tts.duplex_chunk(
            self.tts_kv, text_ids, hidden, final_chunk, cancel_event=self.cancel_event,
        )
        self.buffered_codes.extend(new_codes)
        # Emit full chunks while keeping 3 speculative right-context codes until turn end.
        while not self.cancel_event.is_set() and len(self.buffered_codes) >= 10 and not final_chunk:
            count = min(len(self.buffered_codes) - 3, 25)
            if count < 7:
                break
            pcm = self.voc_stream.synthesize_chunk(self.buffered_codes, count, right=3)
            if pcm:
                self._emit_pcm(send_bin, pcm)
            self.buffered_codes = self.buffered_codes[count:]

        if final_chunk and not self.cancel_event.is_set():
            if not self.voc_stream.tail_codes:
                while len(self.buffered_codes) < 8:
                    self.buffered_codes.append(4218)
            while self.buffered_codes and not self.cancel_event.is_set():
                if len(self.buffered_codes) > 27:
                    count = 25
                    pcm = self.voc_stream.synthesize_chunk(self.buffered_codes, count, right=3)
                    if pcm:
                        self._emit_pcm(send_bin, pcm)
                    self.buffered_codes = self.buffered_codes[count:]
                else:
                    pcm = self.voc_stream.synthesize_chunk(self.buffered_codes, len(self.buffered_codes), right=0)
                    if pcm:
                        self._emit_pcm(send_bin, pcm)
                    self.buffered_codes.clear()

    def _run_speak(self, send_text: Callable[[str], None], send_bin: Callable[[bytes], None]) -> None:
        continuing = self.speaking
        if not continuing:
            self._begin_speech()
        self._emit_event(send_text, "duplex.state", "speaking")
        self._step_one(DX_SPEAK)
        gen_ids: list[int] = []
        gen_hid: list[torch.Tensor] = []
        term = DX_CHUNK
        while len(gen_ids) < self.budget - 1:
            if self.cancel_event.is_set():
                break
            allowed = [DX_TURN]
            if (not self.fc) or len(gen_ids) > 0:
                allowed.append(DX_CHUNK)
            if not self.fc:
                allowed.append(DX_CHUNK_TTS)
            elif len(gen_ids) == 0 and continuing:
                allowed.append(DX_TTS_PAD)
            tid = self._pick_masked(True, tuple(allowed))
            if tid in (DX_CHUNK, DX_CHUNK_TTS, DX_TURN):
                term = tid
                break
            self._step_one(tid)
            if self.cancel_event.is_set():
                break
            gen_ids.append(tid)
            gen_hid.append(self._last_hidden.detach().clone())
            if tid == DX_TTS_PAD:
                break
            delta = self.stream_dec.push(tid)
            if delta:
                self._emit_event(send_text, "duplex.text.delta", "speaking", delta=delta)

        if self.cancel_event.is_set():
            self._close_spoken(DX_TURN if self.fc else None)
            return

        self._close_spoken(term)
        ended = (term == DX_TURN)
        if gen_ids or self.tts_kv.pos > 0 or not ended:
            hid_t = torch.stack(gen_hid, dim=0) if gen_hid else None
            self._synth_duplex_audio(gen_ids, hid_t, ended, send_bin)
        if ended:
            self._end_speech()

    def _run_non_spoken(self, send_text: Callable[[str], None]) -> None:
        for i in range(DX_META_MAX):
            if self.ns_abort or self.cancel_event.is_set():
                self._close_ns(DX_NON_SPOKEN_ABORT)
                return
            if self.ns_open == 0:
                stop = DX_NO_ACTION if (i == 0 and not self.ns_owed) else DX_NON_SPOKEN_EOS
                allowed = [stop]
                if self.thinking:
                    allowed.append(DX_THINK)
                if self.tool_schemas:
                    allowed.append(DX_TOOL)
                tid = self._pick_masked(False, tuple(allowed))
                if tid == stop:
                    self._close_ns(stop)
                    return
            else:
                close = DX_THINK_END if self.ns_open == DX_THINK else (DX_TOOL_END if self.ns_payload > 0 else -1)
                tid = self._pick_masked(True, (close,) if close >= 0 else ())
            self._step_one(tid)
            if self.cancel_event.is_set():
                self._close_ns(DX_NON_SPOKEN_ABORT)
                return
            if tid in (DX_TOOL, DX_THINK):
                self._clear_ns()
                self.ns_open = tid
            elif tid in (DX_TOOL_END, DX_THINK_END):
                if tid == DX_TOOL_END:
                    parsed = _parse_duplex_tool_call(self.tool_buf, self.tool_schemas)
                    if parsed is None:
                        self._emit_error(send_text, "malformed tool call")
                    elif not self.cancel_event.is_set():
                        name, args = parsed
                        self.call_count += 1
                        self._emit_event(send_text, "duplex.state", "tool_call")
                        self._emit_json(send_text, {
                            "type": "duplex.tool_call",
                            "call_id": f"call-{self.call_count}",
                            "name": name,
                            "arguments": args,
                        })
                        self.waiting_tool += 1
                self._clear_ns()
            else:
                self.ns_payload += 1
                delta = self.ns_dec.push(tid)
                if self.ns_open == DX_THINK:
                    if delta:
                        self._emit_event(send_text, "duplex.thinking.delta", "thinking", delta=delta)
                else:
                    if len(self.tool_buf) + len(delta) > 16384:
                        self._emit_error(send_text, "tool call too large")
                        self._close_ns(DX_NON_SPOKEN_ABORT)
                        return
                    self.tool_buf += delta
        self._close_ns(DX_NON_SPOKEN_BUDGET)

    def _run_unit_core(self, kind: str, payload: dict,
                       send_text: Callable[[str], None], send_bin: Callable[[bytes], None]) -> None:
        self.cancel_event.clear()
        self._started_ns = time.monotonic_ns()
        self._first_pcm_ms = 0

        if self.speaking and (self.tts_kv.pos + self.budget + 27) > self.tts.cfg.max_position_embeddings:
            self.paused = True
            self._end_speech()
            self._emit_event(send_text, "duplex.context_limit", "paused")
            return

        with self.gpu_lock:
            if kind == "unit":
                pcm_bytes: bytes = payload["pcm"]
                jpeg_bytes: bytes | None = payload.get("jpeg")
                pcm_f32 = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
                aud_emb = self.audio_enc.encode_stream_unit(self.audio_stream, pcm_f32)
                n_aud = int(aud_emb.shape[0])

                v_mode = self._video_mode(jpeg_bytes)
                vis_emb = None
                n_vis = 0
                vis_gh = vis_gw = 0
                if v_mode != 0 and self.vision is not None:
                    img, vis_gh, vis_gw = self.vision.processor.prepare_stream_frame(jpeg_bytes, mode=v_mode)
                    vis_emb = self.vision.encode_image(img)
                    n_vis = int(vis_emb.shape[0])

                if not self._fits(n_aud + n_vis + 8 + self._reserve()):
                    self.paused = True
                    self._end_speech()
                    self._emit_event(send_text, "duplex.context_limit", "paused")
                    return

                ids: list[int] = [DX_UNIT_START]
                spans: list[Span] = []
                items: list[tuple[str, object]] = []
                pre_embeds: dict[int, torch.Tensor] = {}
                bounds: list[tuple[int, int, int, int]] = []
                base_pos = self.st.length
                if n_vis > 0 and vis_emb is not None:
                    ids.extend([DX_VIDEO, DX_IMAGE])
                    v_local = len(ids)
                    ids.extend([0] * n_vis)
                    ids.extend([DX_IMAGE_END, DX_VIDEO_END])
                    spans.append(Span(base_pos + v_local, n_vis, len(items), offset=0))
                    pre_embeds[len(items)] = vis_emb
                    items.append(("img", None))
                    bounds.append((v_local, v_local + n_vis, vis_gh, vis_gw))
                ids.append(DX_USER_AUDIO)
                a_local = len(ids)
                ids.extend([0] * n_aud)
                ids.extend([DX_USER_AUDIO_END, DX_SPOKEN])
                spans.append(Span(base_pos + a_local, n_aud, len(items), offset=0))
                pre_embeds[len(items)] = aud_emb
                items.append(("aud", None))

                if bounds:
                    pos3_local, delta_local = build_canvas_mrope_3d(
                        ids, bounds, (DX_IMAGE, DX_IMAGE_END, -1, -1, -1),
                        start_pos=self.st.length + self.st.delta,
                    )
                    # Pad pos3 to cover `[0..base_pos + len(ids))` so FlashNextEngine slices `[L:L+T]` cleanly.
                    pos3 = torch.zeros(3, base_pos + len(ids), dtype=torch.long)
                    pos3[:, base_pos:] = pos3_local
                    new_delta = (int(pos3_local.max().item()) + 1) - (base_pos + len(ids))
                else:
                    p = torch.clamp(torch.arange(base_pos + len(ids), dtype=torch.long) + self.st.delta, min=0)
                    pos3 = torch.stack((p, p, p), dim=0)
                    new_delta = self.st.delta

                mm = OmniMMContext(ids, spans, items, pos3, new_delta, pre_embeds=pre_embeds)
                self._append_tokens(ids, mm=mm, need_logits=True)
                self.st.delta = new_delta

            elif kind in ("inject", "tool_result"):
                ids = [DX_UNIT_START, DX_INPUT_EVENT]
                if kind == "tool_result":
                    ids.extend([DX_TOOL_RESP_EVENT, DX_TOOL_CALL_ID])
                    ids.extend(self._encode_ordinary(payload["call_id"]))
                    ids.extend([DX_TOOL_CALL_ID_END, DX_RESPONSE])
                    ids.extend(self._encode_ordinary(payload["content"]))
                    ids.extend([DX_RESPONSE_END, DX_TOOL_RESP_EVENT_END])
                else:
                    ids.append(DX_STANDALONE_EVENT)
                    ids.extend(self._encode_ordinary(payload["text"]))
                    ids.append(DX_STANDALONE_EVENT_END)
                ids.extend([DX_INPUT_EVENT_END, DX_SPOKEN])
                if not self._fits(len(ids) + self._reserve()):
                    self.paused = True
                    self._end_speech()
                    self._emit_event(send_text, "duplex.context_limit", "paused")
                    return
                self._append_tokens(ids, need_logits=True)
                if kind == "tool_result" and self.waiting_tool > 0:
                    self.waiting_tool -= 1

            # Decision gate: sigmoid(logit_speak - logit_listen)
            l_listen = float(self._last_logits[DX_LISTEN].item())
            l_speak = float(self._last_logits[DX_SPEAK].item())
            if not (math.isfinite(l_listen) and math.isfinite(l_speak)):
                self.paused = True
                self._emit_error(send_text, "nonfinite decision logits, reset required")
                return
            diff = max(-60.0, min(60.0, l_speak - l_listen))
            self.prob = 1.0 / (1.0 + math.exp(-diff))
            self._prefill_ms = int((time.monotonic_ns() - self._started_ns) // 1_000_000)

            forced = bool(self.force_next or self.cancel_event.is_set())
            self.force_next = False
            decision = DX_LISTEN if (forced or (not self.speaking and self.prob <= self.threshold)) else DX_SPEAK

            if decision == DX_LISTEN:
                self._close_spoken(DX_LISTEN)
                self._emit_event(send_text, "duplex.state", self._state_name())
            else:
                self._run_speak(send_text, send_bin)
            if self.fc:
                self._run_non_spoken(send_text)

        if self.cancel_event.is_set():
            self._barge()
            self._emit_event(send_text, "duplex.state", "listening")
        if not self._fits(0):
            self.paused = True
            self._end_speech()
            self._emit_event(send_text, "duplex.context_limit", "paused")
        elif self.speaking:
            self.speak_units += 1
        self._emit_event(send_text, "duplex.unit_done", self._state_name())

    def handle_text(self, raw_text: str, send_text: Callable[[str], None],
                    send_bin: Callable[[bytes], None]) -> None:
        try:
            msg = json.loads(raw_text)
        except ValueError:
            self._emit_error(send_text, "malformed JSON frame")
            return
        if not isinstance(msg, dict) or not isinstance(msg.get("type"), str):
            self._emit_error(send_text, "missing message type")
            return
        mtype = msg["type"]
        if mtype == "session.update":
            self._prepare(send_text, update=msg)
            return
        if mtype == "duplex.reset":
            self._prepare(send_text, update=None)
            return
        if not self.ready:
            self._emit_error(send_text, "session.update required")
            return
        if mtype == "duplex.interrupt":
            self._barge()
            self._emit_event(send_text, "duplex.state", "paused" if self.paused else "listening")
            return
        if self.paused:
            self._emit_error(send_text, "duplex.reset required")
            return
        if mtype == "duplex.unit":
            seq = msg.get("unit_seq")
            if not isinstance(seq, int) or seq < 0 or seq > 0xFFFFFFFF:
                self._emit_error(send_text, "invalid unit_seq")
                return
            if self.have_seq and seq <= self.seq:
                self._emit_error(send_text, "unit_seq must increase")
                return
            try:
                pcm = base64.b64decode(msg.get("audio_pcm16_b64") or "", validate=True)
            except Exception:
                self._emit_error(send_text, "invalid audio_pcm16_b64")
                return
            if len(pcm) != 32000:
                self._emit_error(send_text, "audio_pcm16_b64 must decode to 32000 bytes (1s @ 16kHz PCM16)")
                return
            jpeg = None
            j_b64 = msg.get("image_jpeg_b64")
            if j_b64:
                try:
                    jpeg = base64.b64decode(j_b64, validate=True)
                except Exception:
                    self._emit_error(send_text, "invalid image_jpeg_b64")
                    return
                if len(jpeg) < 12 or len(jpeg) > DX_JPEG_MAX or jpeg[:2] != b"\xff\xd8":
                    self._emit_error(send_text, "invalid JPEG image")
                    return
            self.seq = seq
            self.have_seq = True
            if msg.get("force_listen") and not self.force_next:
                self._barge()
            self._run_unit_core("unit", {"pcm": pcm, "jpeg": jpeg}, send_text, send_bin)
            return
        if mtype == "duplex.text_inject":
            text = msg.get("text")
            if not isinstance(text, str) or not text:
                self._emit_error(send_text, "duplex.text_inject requires non-empty text")
                return
            self._run_unit_core("inject", {"text": text}, send_text, send_bin)
            return
        if mtype == "duplex.tool_result":
            cid = msg.get("call_id")
            name = msg.get("name")
            content = msg.get("content", "")
            if not isinstance(cid, str) or not cid or not isinstance(name, str) or not name:
                self._emit_error(send_text, "duplex.tool_result requires call_id and name")
                return
            self._run_unit_core("tool_result", {"call_id": cid, "name": name, "content": str(content)},
                                send_text, send_bin)
            return
        self._emit_error(send_text, f"unsupported duplex message type: {mtype}")

    def handle_binary(self, data: bytes, send_text: Callable[[str], None],
                      send_bin: Callable[[bytes], None]) -> None:
        if not self.ready:
            self._emit_error(send_text, "session.update required")
            return
        if self.paused:
            self._emit_error(send_text, "duplex.reset required")
            return
        if len(data) < 32017:
            self._emit_error(send_text, "binary media frame too short")
            return
        tag, seq, flags, pcm_n, jpeg_n = struct.unpack_from("<BIIII", data, 0)
        if tag != 17 or pcm_n != 32000 or flags > 7 or jpeg_n > DX_JPEG_MAX or (32017 + jpeg_n) != len(data):
            self._emit_error(send_text, "malformed binary media frame header")
            return
        if jpeg_n == 0 and (flags & 2) != 0:
            self._emit_error(send_text, "image flag set with empty JPEG payload")
            return
        jpeg = None
        if jpeg_n > 0:
            if (flags & 2) == 0 or jpeg_n < 12 or data[32017:32019] != b"\xff\xd8":
                self._emit_error(send_text, "invalid JPEG payload in binary frame")
                return
            jpeg = data[32017:32017 + jpeg_n]
        if self.have_seq and seq <= self.seq:
            self._emit_error(send_text, "unit_seq must increase")
            return
        self.seq = seq
        self.have_seq = True
        if (flags & 1) != 0 and not self.force_next:
            self._barge()
        self._run_unit_core("unit", {"pcm": data[17:32017], "jpeg": jpeg}, send_text, send_bin)


class MiniCPMODuplexFactory:
    """Factory registered on `STATE['duplex']` to spawn `/v1/realtime` sessions."""

    def __init__(self, serving, tok, audio_enc, tts, vocoder, voices, *, vision=None, max_len: int = 8192):
        self.serving = serving
        self.tok = tok
        self.audio_enc = audio_enc
        self.tts = tts
        self.vocoder = vocoder
        self.voices = voices
        self.vision = vision
        self.max_len = int(max_len)
        self._counter = 0
        self._lock = threading.Lock()
        self.gpu_lock: threading.Lock | None = None  # Bound to server LOCK when mounted.

    def bind_lock(self, lock: threading.Lock) -> None:
        self.gpu_lock = lock

    def create_session(self) -> MiniCPMODuplexSession:
        with self._lock:
            self._counter += 1
            sid = f"rt-{self._counter}"
        return MiniCPMODuplexSession(
            sid, self.serving, self.tok, self.audio_enc, self.tts, self.vocoder, self.voices,
            vision=self.vision, gpu_lock=self.gpu_lock, max_len=self.max_len,
        )
