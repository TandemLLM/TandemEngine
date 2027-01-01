"""MiniCPM-o 5.5 Full Omni serving adapter (`MiniCPMOServing` + `serve()`).

Wraps `MiniCPMOEngine` in `FlashNextServing` (inheriting prefix caches, side slots, CUDA-graphed
decode, penalties, think budgets, tool calling, structured outputs, and live telemetry) and wires
every native Omni tower without `trust_remote_code`:
  - Vision: 27L mid-merge SigLIP ViT + 16x resampler + Canvas 3D M-RoPE (`MiniCPMOVisionTower`)
  - Audio Input: 24L Whisper-Medium + ReLU projector + AvgPool1d(5) (`MiniCPMOAudioEncoder`)
  - Speech Output: 20L Llama causal TTS (`MiniCPMOTTSDecoder`) + 24 kHz Flow/HiFT `CausalVocoder`
  - Voices: `VoiceRegistry` (TVOC v1 presets + custom voice cloning + OpenAI aliases)
  - Realtime Duplex: `MiniCPMODuplexFactory` (`GET /v1/realtime` WebSocket)
"""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import replace
from typing import Callable

import numpy as np
import torch

from engine.methods.manifest import Manifest
from engine.models.adapter import Capabilities
from engine.models.flashnext.serving import FlashNextServing
from engine.models.minicpm_o.engine import MiniCPMOEngine
from engine.models.minicpm_o.vision import OmniMMContext
from engine.models.minicpm_o.vocoder import WAV_STEPS, VocoderStream
from engine.settings import SETTINGS as _S
from engine.vision import Span

#: Fingerprint v3 modules for `minicpm_o` (declares only the 6 shared `flashnext` files also held by `qwen3_5_moe`).
MODULES = (
    "engine/models/minicpm_o/__init__.py",
    "engine/models/minicpm_o/audio.py",
    "engine/models/minicpm_o/config.py",
    "engine/models/minicpm_o/duplex.py",
    "engine/models/minicpm_o/engine.py",
    "engine/models/minicpm_o/kernels.py",
    "engine/models/minicpm_o/knobs.py",
    "engine/models/minicpm_o/load.py",
    "engine/models/minicpm_o/pack.py",
    "engine/models/minicpm_o/tts.py",
    "engine/models/minicpm_o/vision.py",
    "engine/models/minicpm_o/vocoder.py",
    "engine/models/flashnext/engine.py",
    "engine/models/flashnext/load.py",
    "engine/models/flashnext/ref.py",
    "engine/models/flashnext/vision.py",
    "engine/models/flashnext/knobs.py",
    "engine/models/flashnext/ple.py",
    "engine/settings.py",
)
TABLES = ("ops/fn-exl3-tiles.json", "ops/fn-dense-splits.json")


def manifest() -> Manifest:
    return Manifest(
        arch="minicpm_o-kvfp8" if _S.get("MINICPMO_KV_FP8") == "1" else "minicpm_o",
        modules=MODULES,
        data=TABLES,
    )


def sanitize_speech_input(text: str) -> str:
    """Normalize text for TTS synthesis (strips decorative quotes, keeps contractions, normalizes spacing)."""
    if not isinstance(text, str):
        return ""
    s = re.sub(r'["\u00ab\u00bb\u2018\u201a\u201c\u201d\u201e]', "", text)
    s = re.sub(r"(?<![A-Za-z])['\u2019]|['\u2019](?![A-Za-z])", "", s)
    s = s.replace("\u2019", "'")
    s = re.sub(r"(?<!\d):(?!\d)", ", ", s)
    s = re.sub(r"[ \t]+", " ", s).strip()
    return s


def speech_code_limit(text: str) -> int:
    """Dynamic upper bound on 25 Hz speech codes proportional to UTF-8 text length."""
    n_bytes = len(text.encode("utf-8"))
    limit = 45
    for b in text.encode("utf-8"):
        if (b & 192) != 128:
            limit += 9 if b >= 224 else 3
            if limit >= 500:
                return 500
    return max(75, limit)


class MiniCPMOServing(FlashNextServing):
    """`MiniCPMOEngine` in the server's serving interface plus native Omni speech synthesis."""

    JOINT_ROWS_AT: dict = {}
    caps = Capabilities(
        caches=True, side_slots=True, anchor_grid=4096,
        shadow=False, side_lane=False, joint_plain=True,
    )

    def __init__(self, fn: MiniCPMOEngine, max_len: int):
        super().__init__(fn, max_len)
        self.tok = None
        self.audio_encoder = None
        self.tts = None
        self.vocoder = None
        self.voices = None
        self._speech_lock = threading.Lock()
        self._speech_state = None

    def manifest(self) -> Manifest:
        return manifest()

    def price_class(self, n: int) -> int:
        c = 4096
        if n <= c:
            return 0
        while c < n and c < 262_144:
            c *= 2
        return c

    def cost(self):
        c, base = self.cfg, super().cost()
        per = int(c.num_attention_heads) * int(c.head_dim) * 2 * 2
        if getattr(getattr(self, "fn", None), "kv_fp8", False):
            per += int(c.num_key_value_heads) * int(c.head_dim) * 2 * 2
        floor = int(1.5 * (1 << 30))
        return replace(
            base,
            workspace_floor=floor,
            workspace_per_token=per,
            workspace_cap=floor + per * int(self.max_len),
            workspace_rows=None,
        )

    def capture_cost(self, n: int) -> float:
        return 0.0

    def side_slot(self, max_len: int, drafter0=None) -> tuple:
        """Side slot over shared weights with `NoHead` + lookup drafter for `joint_plain` multi-lane batching."""
        e2 = MiniCPMOServing(self.fn, max_len)
        e2.tok = self.tok
        e2.audio_encoder = self.audio_encoder
        e2.tts = self.tts
        e2.vocoder = self.vocoder
        e2.voices = self.voices
        d2 = None
        if drafter0 is not None and hasattr(drafter0, "cut"):
            from engine.drafters.ngram import NgramDrafter
            from engine.methods.mtp_drafter import MTPTreeDrafter, NoHead
            from engine.methods.staircut import PriceModel, StairCut
            ng = None
            if drafter0.ngram is not None:
                ng = NgramDrafter(corpus_path="", min_order=3, max_depth=12, min_corpus_order=8)
                ng.corpus = drafter0.ngram.corpus
            c0 = drafter0.cut
            d2 = MTPTreeDrafter(
                e2, NoHead(),
                StairCut(PriceModel(c0.prices.table, c0.prices.step), siblings=c0.siblings),
                ng, freeze=getattr(drafter0, "freeze", False),
            )
            d2.capture_all()
        return e2, d2

    def _get_speech_state(self, needed: int):
        cap = min(max(2048, ((needed + 1023) // 1024) * 1024), self.max_len)
        if self._speech_state is None or self._speech_state.cap < needed:
            self._speech_state = self.fn.new_state(cap)
        else:
            self.fn.reset(self._speech_state)
        return self._speech_state

    def _build_speech_prompt(self, text: str, voice_snap) -> tuple[list[int], int, int, int, int, torch.Tensor | None]:
        """Build exact MiniCPM-o TTS prompt tokens matching `runner_voice_prompt`."""
        tok = self.tok
        tcfg = self.tts.cfg
        ref_emb = None
        n_ref = 0
        if voice_snap is not None and voice_snap.ref_audio_pcm16 and self.audio_encoder is not None:
            pcm_f32 = np.frombuffer(voice_snap.ref_audio_pcm16, dtype="<i2").astype(np.float32) / 32768.0
            ref_emb = self.audio_encoder.encode_pcm(pcm_f32)
            n_ref = int(ref_emb.shape[0])

        sys_str = (
            "<|im_start|>system\nClone the voice in the provided audio prompt."
            if n_ref > 0 else "<|im_start|>system\nUse the <reserved_53> voice."
        )
        ids = list(tok.encode(sys_str, add_special_tokens=False))
        audio_start = -1
        if n_ref > 0:
            aud_s = int(tok.convert_tokens_to_ids("<|audio_start|>"))
            aud_e = int(tok.convert_tokens_to_ids("<|audio_end|>"))
            ids.append(aud_s)
            audio_start = len(ids)
            ids.extend([0] * n_ref)
            ids.append(aud_e)

        spk_start = spk_end = 0
        if not tcfg.disable_spk_emb and tcfg.num_spk_embs > 0:
            spk_bos = int(tok.convert_tokens_to_ids("<|spk_bos|>"))
            spk_tok = int(tok.convert_tokens_to_ids("<|spk|>"))
            spk_eos = int(tok.convert_tokens_to_ids("<|spk_eos|>"))
            ids.append(spk_bos)
            spk_start = len(ids)
            ids.extend([spk_tok] * tcfg.num_spk_embs)
            spk_end = len(ids)
            ids.append(spk_eos)

        ids.extend(tok.encode(
            "<|im_end|>\n<|im_start|>user\nRead the following text verbatim in its original language.\n",
            add_special_tokens=False,
        ))
        text_ids = list(tok.encode(text, add_special_tokens=False))
        ids.extend(text_ids)
        ids.extend(tok.encode(
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<|tts_bos|>",
            add_special_tokens=False,
        ))
        tts_start = len(ids)
        ids.extend(text_ids)
        return ids, tts_start, spk_start, spk_end, audio_start, ref_emb

    @torch.no_grad()
    def synthesize_speech(self, text: str, *, voice_snap=None, response_format: str = "wav",
                          max_tokens: int | None = None, greedy: bool = False,
                          seed: int | None = None, cancel_event: threading.Event | None = None,
                          on_pcm_chunk: Callable[[bytes], None] | None = None) -> dict:
        """Run LLM semantic hidden pass -> 20L TTS speech-code decoder -> 24 kHz Causal Vocoder.

        Returns `{"bytes": bytes, "codes": list[int], "content_type": str, "voice": str}`.
        When `on_pcm_chunk` is provided (`pcm_stream`), streams raw 24 kHz PCM16 chunks incrementally.
        """
        if self.tts is None or self.tok is None:
            raise RuntimeError("speech synthesis is not loaded")
        clean = sanitize_speech_input(text)
        if not clean:
            raise ValueError("missing non-empty input text")
        ceiling = speech_code_limit(clean)
        max_codes = min(int(max_tokens), ceiling) if max_tokens else ceiling
        max_codes = max(16, min(max_codes, 2048))

        if voice_snap is None and self.voices is not None:
            voice_snap = self.voices.snapshot("default")

        with self._speech_lock:
            ids, tts_start, spk_start, spk_end, audio_start, ref_emb = self._build_speech_prompt(clean, voice_snap)
            st = self._get_speech_state(len(ids) + 16)
            mm = None
            if ref_emb is not None and audio_start >= 0:
                pos1 = torch.arange(len(ids), dtype=torch.long)
                pos3 = torch.stack((pos1, pos1, pos1), dim=0)
                mm = OmniMMContext(
                    ids, [Span(audio_start, int(ref_emb.shape[0]), 0, offset=0)],
                    [("aud", None)], pos3, 0, pre_embeds={0: ref_emb},
                )
            _, all_hid = self.fn.append_with_hidden(
                torch.tensor(ids, dtype=torch.long, device=self.fn.device),
                st, mm=mm, need_logits=False, keep_all_hidden=True,
            )
            tts_ids = ids[tts_start:]
            tts_hid = all_hid[tts_start:]
            spk_hid = all_hid[spk_start:spk_end] if spk_end > spk_start else None

            fmt = (response_format or "wav").lower()
            spk_vec = voice_snap.spk_emb if voice_snap is not None else None
            ptoks = voice_snap.prompt_tokens if voice_snap is not None else None
            pmel = voice_snap.prompt_mel_tc if voice_snap is not None else None

            if fmt in ("codes", "json"):
                codes = self.tts.generate_codes(
                    tts_ids, tts_hid, max_new_tokens=max_codes, greedy=greedy,
                    seed=seed, cancel_event=cancel_event,
                )
                return {
                    "codes": codes,
                    "bytes": b"",
                    "content_type": "application/json",
                    "voice": voice_snap.id if voice_snap is not None else "default",
                }

            if self.vocoder is None:
                raise RuntimeError("vocoder weights not loaded")

            if on_pcm_chunk is not None or fmt == "pcm_stream":
                vstream = VocoderStream(
                    self.vocoder, spk_emb=spk_vec, prompt_tokens=ptoks, prompt_mel_tc=pmel,
                    duplex_prefix=False, cancel_event=cancel_event,
                )
                pending: list[int] = []

                def _emit_cb(chunk_codes: list[int], is_final: bool) -> None:
                    pending.extend(chunk_codes)
                    while not is_final and len(pending) >= 10:
                        cnt = min(len(pending) - 3, 25)
                        if cnt < 7:
                            break
                        pcm = vstream.synthesize_chunk(pending, cnt, right=3)
                        if pcm and on_pcm_chunk is not None:
                            on_pcm_chunk(pcm)
                        del pending[:cnt]
                    if is_final:
                        while pending:
                            if len(pending) > 27:
                                cnt = 25
                                pcm = vstream.synthesize_chunk(pending, cnt, right=3)
                                if pcm and on_pcm_chunk is not None:
                                    on_pcm_chunk(pcm)
                                del pending[:cnt]
                            else:
                                pcm = vstream.synthesize_chunk(pending, len(pending), right=0)
                                if pcm and on_pcm_chunk is not None:
                                    on_pcm_chunk(pcm)
                                pending.clear()

                codes = self.tts.generate_codes(
                    tts_ids, tts_hid, max_new_tokens=max_codes, greedy=greedy,
                    seed=seed, cancel_event=cancel_event, on_chunk=_emit_cb, chunk_size=12,
                )
                return {
                    "codes": codes,
                    "bytes": b"",
                    "content_type": "audio/pcm",
                    "voice": voice_snap.id if voice_snap is not None else "default",
                }

            # Buffered WAV or raw PCM16 synthesis.
            cond_kv = self.tts.new_kv()
            # Use spk_hidden if available via build_cond_embeds inside generate_codes.
            if spk_hid is not None:
                cond = self.tts.build_cond_embeds(tts_ids, tts_hid, include_eos=True, include_bos=True,
                                                  spk_hidden=spk_hid)
                codes = self._generate_codes_from_cond(
                    cond, cond_kv, max_codes=max_codes, greedy=greedy, seed=seed, cancel_event=cancel_event,
                )
            else:
                codes = self.tts.generate_codes(
                    tts_ids, tts_hid, max_new_tokens=max_codes, greedy=greedy,
                    seed=seed, cancel_event=cancel_event,
                )
            if fmt == "pcm":
                audio_bytes = self.vocoder.synthesize_pcm(
                    codes, spk_emb=spk_vec, prompt_tokens=ptoks, prompt_mel_tc=pmel,
                    n_steps=WAV_STEPS, seed=seed or 0x517CC1B727220A95, cancel_event=cancel_event,
                )
                ctype = "audio/pcm"
            else:
                audio_bytes = self.vocoder.synthesize_wav(
                    codes, spk_emb=spk_vec, prompt_tokens=ptoks, prompt_mel_tc=pmel,
                    n_steps=WAV_STEPS, seed=seed or 0x517CC1B727220A95, cancel_event=cancel_event,
                )
                ctype = "audio/wav"
            return {
                "codes": codes,
                "bytes": audio_bytes or b"",
                "content_type": ctype,
                "voice": voice_snap.id if voice_snap is not None else "default",
            }

    def _generate_codes_from_cond(self, cond: torch.Tensor, kv, *, max_codes: int, greedy: bool,
                                  seed: int | None, cancel_event: threading.Event | None) -> list[int]:
        tts = self.tts
        eos = tts.cfg.eos_code
        with tts._lock:
            gen = None
            if seed is not None:
                gen = torch.Generator(device=tts.device)
                gen.manual_seed(int(seed))
            logits = tts._forward_rows(cond, kv)
            codes: list[int] = []
            for step in range(max_codes):
                if cancel_event is not None and cancel_event.is_set():
                    break
                cid = tts._sample_code(
                    logits, codes, eos, mask_eos=(step < 10),
                    temperature=0.8, top_p=0.9, top_k=50, rep_pen=1.05, greedy=greedy, gen=gen,
                )
                if cid == eos:
                    break
                codes.append(cid)
                if len(codes) >= 32 and len(set(codes[-24:])) == 1:
                    break
                if kv.pos + 1 >= tts.cfg.max_position_embeddings:
                    break
                logits = tts._forward_rows(tts._emb_code[cid:cid + 1], kv)
            return codes


def build(pack: str, max_len: int, tok, spec: bool = True, mark=lambda stage: None,
          log=print, corpus: str | None = None, kv_pool=None):
    from engine.models.minicpm_o.load import load as mo_load
    idx, W, banks, timing = mo_load(pack, "cuda", log=log)
    mark("weights")
    eng_ = MiniCPMOEngine(idx.cfg, W, banks, device="cuda", max_len=max_len)
    if kv_pool is not None:
        kv_pool()
    eng = MiniCPMOServing(eng_, max_len)
    eng.tok = tok
    mark("engine")

    drafter = None
    if spec and _S.get("MINICPMO_LOOKUP") == "1":
        from engine.drafters.ngram import NgramDrafter
        from engine.methods.mtp_drafter import MTPTreeDrafter, NoHead
        from engine.methods.staircut import PriceModel, StairCut
        from engine.tokfp import fingerprint
        ngram = NgramDrafter(
            corpus_path=corpus or "",
            tokenizer_sha=fingerprint(pack),
            min_order=3, max_depth=12, min_corpus_order=8,
        )
        drafter = MTPTreeDrafter(eng, NoHead(), StairCut(PriceModel(), siblings=False), ngram)
        drafter.capture_all()
    mark("drafters")
    info = {
        "pack": pack,
        "load": timing,
        "idx": idx,
        "head": "exl3" if idx.has_exl3_head else "bf16",
    }
    return eng, drafter, info


def _load_tokenizer(pack: str):
    """Load MiniCPM-o fast tokenizer with zero `trust_remote_code`."""
    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast.from_pretrained(pack)
    if not getattr(tok, "chat_template", None):
        jp = os.path.join(pack, "chat_template.jinja")
        if os.path.isfile(jp):
            with open(jp, encoding="utf-8") as fh:
                tok.chat_template = fh.read()
    return tok


def serve(a, ctx) -> dict:
    """Serve a MiniCPM-o 5.5 Full Omni EXL3 pack (`--model <pack>`)."""
    from engine.models.minicpm_o.audio import MiniCPMOAudioEncoder
    from engine.models.minicpm_o.duplex import MiniCPMODuplexFactory, verify_duplex_tokens
    from engine.models.minicpm_o.tts import MiniCPMOTTSDecoder
    from engine.models.minicpm_o.vision import load_tower
    from engine.models.minicpm_o.vocoder import CausalVocoder
    from engine.spec import Relax
    from server.omni_voices import VoiceRegistry

    ctx.keys(a.model, [a.model])
    tok = _load_tokenizer(a.model)
    spec = getattr(a, "drafter", "none") != "none"
    pool = ctx.kv_pool if getattr(a, "kv_pool", "off") == "on" and hasattr(ctx, "kv_pool") else None
    eng, drafter, info = build(
        a.model, a.max_len, tok, spec=spec, mark=ctx.mark, log=ctx.log,
        corpus=getattr(a, "corpus", None), kv_pool=pool,
    )
    idx = info["idx"]

    # Load Whisper Audio Input tower.
    audio_enc = None
    if _S.get("MINICPMO_AUDIO") == "1" and idx.audio:
        t0 = time.perf_counter()
        audio_enc = MiniCPMOAudioEncoder.from_index(idx, device="cuda")
        eng.audio_encoder = audio_enc
        ctx.log(f"[minicpm_o] audio encoder loaded: {audio_enc.nbytes / 1e6:.1f} MB in {time.perf_counter() - t0:.2f} s")

    # Load Vision tower (attaches `tok` and `audio_enc` for unified OmniMMContext expansion).
    vision_holder: list = []

    def tower_of(_vcfg):
        tw = load_tower(idx, a.model, tok=tok, audio_encoder=audio_enc)
        vision_holder.append(tw)
        return tw

    ctx.vision(a.model, tower_of, config_of=lambda _p: idx.cfg.vision_cfg if idx.vision else None)
    ctx.mark("vision")
    vision_tower = vision_holder[0] if vision_holder else None

    # Load 20L Llama Causal TTS + 24 kHz Flow/HiFT Vocoder + Voices + Realtime Duplex.
    tts = None
    if _S.get("MINICPMO_TTS") == "1" and idx.tts:
        t0 = time.perf_counter()
        tts = MiniCPMOTTSDecoder.from_index(idx, device="cuda")
        eng.tts = tts
        ctx.log(f"[minicpm_o] TTS decoder loaded: {tts.nbytes / 1e6:.1f} MB in {time.perf_counter() - t0:.2f} s")

    vocoder = None
    if _S.get("MINICPMO_VOCODER") == "1" and idx.vocoder_dir:
        t0 = time.perf_counter()
        vocoder = CausalVocoder.from_dir(idx.vocoder_dir, device="cuda")
        eng.vocoder = vocoder
        if vocoder is not None:
            ctx.log(f"[minicpm_o] causal vocoder loaded: {vocoder.nbytes / 1e6:.1f} MB in {time.perf_counter() - t0:.2f} s")

    voices = None
    if tts is not None and vocoder is not None:
        pack_voices = os.path.join(a.model, "assets", "voices")
        custom_dir = _S.get("MINICPMO_VOICES_DIR") or None
        voices = VoiceRegistry(pack_voices, custom_dir=custom_dir)
        eng.voices = voices
        ctx.log(f"[minicpm_o] voices ready: {len(voices.list_ids())} preset(s), default={voices.default_id}")

    duplex = None
    if (_S.get("MINICPMO_DUPLEX") == "1" and audio_enc is not None and tts is not None
            and vocoder is not None and voices is not None and verify_duplex_tokens(tok)):
        duplex = MiniCPMODuplexFactory(
            eng, tok, audio_enc, tts, vocoder, voices, vision=vision_tower, max_len=a.max_len,
        )
        ctx.log("[minicpm_o] /v1/realtime full-duplex engine ready")

    in_mods = ["text"]
    if vision_tower is not None:
        in_mods.append("image")
    if audio_enc is not None:
        in_mods.append("audio")
    out_mods = ["text"]
    if tts is not None and vocoder is not None:
        out_mods.append("audio")

    omni_caps = {
        "audio_in": audio_enc is not None,
        "audio_out": (tts is not None and vocoder is not None),
        "tts": tts is not None,
        "speech_streaming": (tts is not None and vocoder is not None),
        "speech_formats": ["wav", "pcm", "pcm_stream", "codes"] if (tts is not None and vocoder is not None) else [],
        "realtime_duplex": duplex is not None,
        "realtime_path": "/v1/realtime" if duplex is not None else None,
        "default_voice": voices.default_id if voices is not None else None,
        "voices": voices.list_ids() if voices is not None else [],
        "input_modalities": in_mods,
        "output_modalities": out_mods,
    }

    describe = (
        f"MiniCPM-o 5.5 {a.model}: load {info['load'].get('total_s')} s, head {info['head']}, "
        f"omni(vision={vision_tower is not None}, audio={audio_enc is not None}, "
        f"tts={tts is not None}, vocoder={vocoder is not None}, duplex={duplex is not None}), "
        f"KV cache {'e4m3' if eng.fn.kv_fp8 else 'bf16'}, max_len {a.max_len:,},"
    )
    return {
        "engine": eng,
        "tok": tok,
        "drafter": drafter,
        "path": a.model,
        "device": "cuda",
        "cfg": None,
        "w": None,
        "describe": describe,
        "serving": {
            "tree": drafter is not None,
            "sampled_tree": "det",
            "relax": Relax(1.0, 1),
            "audio_encoder": audio_enc,
            "tts": tts,
            "vocoder": vocoder,
            "voices": voices,
            "duplex": duplex,
            "omni_caps": omni_caps,
            "weights_info": {
                "format": "exl3",
                "weights": a.model,
                "drafters": "lookup" if drafter is not None else None,
                "load_s": info["load"].get("total_s"),
                "kv_cache": "e4m3" if eng.fn.kv_fp8 else "bf16",
            },
        },
    }
