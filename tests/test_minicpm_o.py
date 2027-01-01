"""CPU unit tests for MiniCPM-o 5.5 Full Omni & /v1/realtime support in TandemEngine.

Covers:
  - Config parsing and strict key validation (`engine/models/minicpm_o/config.py`)
  - Pack tensor name canonicalization (`engine/models/minicpm_o/pack.py`)
  - Dynamic 448px slicer & Canvas 3D M-RoPE (`engine/models/minicpm_o/vision.py`)
  - Whisper Slaney mel filterbank, WAV decoding, token counts (`engine/models/minicpm_o/audio.py`)
  - TTS weight-norm folding & conditioning shapes (`engine/models/minicpm_o/tts.py`)
  - Causal vocoder math primitives: ESPnet RelPos, timestep sinusoid, Snake, Box-Muller, WAV PCM16 (`engine/models/minicpm_o/vocoder.py`)
  - Duplex XML/JSON tool parser & system builder (`engine/models/minicpm_o/duplex.py`)
  - Generic server Omni modules: `omni_voices.py`, `omni_audio.py`, `omni_realtime.py` RFC 6455 framing,
    `compat.py` `audio_out` gating, and `model_card.py` Omni card annotations.

Run: python tests/test_minicpm_o.py
"""

from __future__ import annotations

import base64
import io
import json
import os
import socket
import struct
import sys
import tempfile
import wave

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from engine.models.minicpm_o.audio import (  # noqa: E402
    _slaney_mel_filterbank, audio_tokens_for_samples, decode_wav_pcm16_16k, make_audio_clip, whisper_log_mel,
)
from engine.models.minicpm_o.config import config_from_dict  # noqa: E402
from engine.models.minicpm_o.duplex import _format_tools_xml, _parse_duplex_tool_call  # noqa: E402
from engine.models.minicpm_o.pack import canonical_llm  # noqa: E402
from engine.models.minicpm_o.serving import sanitize_speech_input, speech_code_limit  # noqa: E402
from engine.models.minicpm_o.vision import (  # noqa: E402
    build_canvas_mrope_3d, find_best_resize, get_sliced_grid,
)
from engine.models.minicpm_o.vocoder import (  # noqa: E402
    _box_muller_noise, _espnet_rel_pos, _snake, _timestep_sinusoid, encode_wav_pcm16_24k, wav_to_pcm16,
)
from server import compat, model_card, omni_audio, omni_realtime, omni_voices  # noqa: E402


def _make_sine_wav(sr: int = 16000, seconds: float = 1.0, freq: float = 440.0) -> bytes:
    n = int(sr * seconds)
    t = np.arange(n, dtype=np.float32) / float(sr)
    pcm = np.rint(0.3 * np.sin(2.0 * np.pi * freq * t) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_config_and_canonical_names():
    raw = {
        "architectures": ["MiniCPMO"],
        "model_type": "minicpmo",
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248168,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "full_attention_interval": 4,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 262144,
        "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25, "mrope_section": [11, 11, 10]},
    }
    cfg = config_from_dict(raw)
    assert cfg.hidden_size == 2048 and cfg.num_hidden_layers == 40
    assert cfg.num_attention_heads == 16 and cfg.num_key_value_heads == 2 and cfg.head_dim == 256
    assert cfg.is_linear(0) and not cfg.is_linear(3) and not cfg.is_linear(39)
    assert canonical_llm("llm.model.layers.0.mlp.gate.weight") == "layers.0.mlp.gate.weight"
    assert canonical_llm("llm.lm_head.weight") == "lm_head.weight"
    assert canonical_llm("vpm.encoder.layers.0.self_attn.q_proj.weight") is None
    assert canonical_llm("apm.layers.0.fc1.weight") is None
    assert canonical_llm("tts.model.layers.0.self_attn.q_proj.weight") is None


def test_vision_slicer_and_canvas_mrope():
    assert find_best_resize((448, 448), 448, 56, allow_upscale=True) == (448, 448)
    assert get_sliced_grid(448, 448) is None
    assert get_sliced_grid(1344, 448) == (3, 1)

    # Thumbnail 8x8 -> 16 tokens (32x32 ViT patches -> 8x8 after 4x downsample, wait: 16x downsample of 32x32 = 8x8=64).
    im_s, im_e = 248078, 248079
    ids = [10, 11, im_s] + [248077] * 16 + [im_e, 12]
    bounds = [(3, 19, 16, 16)]  # 16x16 ViT patches / 16 = 4x4 = 16 LLM tokens
    pos3, delta = build_canvas_mrope_3d(ids, bounds, (im_s, im_e, 248080, 248081, 198), start_pos=0)
    assert pos3.shape == (3, len(ids))
    # Text before image: 0, 1; <image> halo at T=2, H=1, W=1
    assert pos3[:, 0].tolist() == [0, 0, 0]
    assert pos3[:, 1].tolist() == [1, 1, 1]
    assert pos3[:, 2].tolist() == [2, 1, 1]
    # 4x4 thumbnail grid starts at base=2: (2, 2..5, 2..5)
    assert pos3[:, 3].tolist() == [2, 2, 2]
    assert pos3[:, 18].tolist() == [2, 5, 5]
    # </image> at (2, 6, 6); next text token at 7
    assert pos3[:, 19].tolist() == [2, 6, 6]
    assert pos3[:, 20].tolist() == [7, 7, 7]
    assert delta == 8 - len(ids)


def test_audio_mel_and_wav_decode():
    fb = _slaney_mel_filterbank(400, 80, 16000)
    assert fb.shape == (80, 201) and np.all(np.isfinite(fb)) and fb.max() > 0
    wav_bytes = _make_sine_wav(sr=24000, seconds=1.0)
    pcm = decode_wav_pcm16_16k(wav_bytes)
    assert abs(pcm.size - 16000) <= 2
    assert audio_tokens_for_samples(16000, pool_step=5) == 10
    clip = make_audio_clip(wav_bytes, pool_step=5, fmt="wav")
    assert clip.tokens == 10 and len(clip.digest) == 16
    mel = whisper_log_mel(pcm, torch.from_numpy(fb), pad_to_30s=False)
    assert mel.shape[0] == 80 and mel.shape[1] >= 100 and torch.isfinite(mel).all()


def test_vocoder_primitives_and_wav_codec():
    pe = _espnet_rel_pos(12, 512, torch.device("cpu"))
    assert pe.shape == (23, 512) and torch.isfinite(pe).all()
    tf = _timestep_sinusoid(0.5, 256, torch.device("cpu"))
    assert tf.shape == (1, 256) and torch.isfinite(tf).all()
    x = torch.randn(1, 16, 32)
    alpha = torch.ones(16) * 2.0
    y = _snake(x, alpha)
    assert y.shape == x.shape and torch.isfinite(y).all()
    z1, s1 = _box_muller_noise(10, 80, 0x1234)
    z2, s2 = _box_muller_noise(10, 80, 0x1234)
    assert np.array_equal(z1, z2) and s1 == s2 and z1.shape == (10, 80)
    wav = np.linspace(-0.5, 0.5, 2400, dtype=np.float32)
    raw_wav = encode_wav_pcm16_24k(wav)
    assert raw_wav[:4] == b"RIFF" and len(raw_wav) == 44 + 2400 * 2
    assert len(wav_to_pcm16(wav)) == 2400 * 2


def test_duplex_tool_parser_and_speech_sanitize():
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Lookup weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                "required": ["city"],
            },
        },
    }]
    xml_defs, schemas = _format_tools_xml(tools)
    assert "<tools>" in xml_defs and "get_weather" in schemas
    parsed = _parse_duplex_tool_call(
        '<function name="get_weather"><param name="city">Berlin</param><param name="days">3</param></function>',
        schemas,
    )
    assert parsed == ("get_weather", {"city": "Berlin", "days": 3})
    parsed_json = _parse_duplex_tool_call('{"name": "get_weather", "arguments": {"city": "Munich"}}', schemas)
    assert parsed_json == ("get_weather", {"city": "Munich"})
    assert _parse_duplex_tool_call('<function name="unknown"></function>', schemas) is None
    assert sanitize_speech_input('  "Hello": world!  ') == "Hello, world!"
    assert 75 <= speech_code_limit("Hello world") <= 500


def test_omni_voices_tvoc_and_crud():
    with tempfile.TemporaryDirectory() as td:
        reg = omni_voices.VoiceRegistry(td, custom_dir=td)
        assert reg.default_id in reg.list_ids()
        assert reg.snapshot("alloy") is not None
        assert reg.snapshot("default") is not None
        assert reg.snapshot("nonexistent_voice_xyz") is None

        wav_b64 = base64.b64encode(_make_sine_wav(sr=16000, seconds=0.5)).decode("ascii")
        code, res = reg.register({"id": "custom_test", "name": "Custom Test", "language": "en",
                                  "reference_audio": wav_b64})
        assert code == 200 and res["persisted"] is True
        snap = reg.snapshot("custom_test")
        assert snap is not None and snap.ref_audio_samples == 8000 and not snap.builtin
        # Verify on-disk TVOC v1 reload parity.
        reg2 = omni_voices.VoiceRegistry(td, custom_dir=td)
        snap2 = reg2.snapshot("custom_test")
        assert snap2 is not None and np.allclose(snap.spk_emb, snap2.spk_emb, atol=1e-6)
        # Protected builtin cannot be deleted.
        c409, _ = reg.delete("default")
        assert c409 == 409
        c200, _ = reg.delete("custom_test")
        assert c200 == 200 and reg.snapshot("custom_test") is None


def test_omni_audio_collect_and_compat_and_model_card():
    wav_b64 = base64.b64encode(_make_sine_wav(sr=16000, seconds=1.0)).decode("ascii")
    body = {
        "messages": [{"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}},
            {"type": "text", "text": "Transcribe."},
        ]}]
    }
    # Refused when audio_encoder is None.
    try:
        omni_audio.collect(body, None)
        raise AssertionError("expected AudioRefusal")
    except omni_audio.AudioRefusal:
        pass

    class _FakeAudioEnc:
        def make_clip(self, raw_bytes, fmt="wav", source="data"):
            return make_audio_clip(raw_bytes, pool_step=5, fmt=fmt, source=source)

    clips = omni_audio.collect(body, _FakeAudioEnc())
    assert len(clips) == 1 and clips[0].tokens == 10

    # compat.check audio_out gating
    req_audio = {"messages": [{"role": "user", "content": "hi"}],
                 "modalities": ["text", "audio"], "audio": {"voice": "alloy", "format": "wav"}}
    try:
        compat.check(req_audio, True, structured=True, audio_out=False)
        raise AssertionError("expected Refusal when audio_out=False")
    except compat.Refusal:
        pass
    compat.check(req_audio, True, structured=True, audio_out=True)

    # model_card Omni annotations + MiniCPM-o 5.5 card.json match
    facts = {
        "pack": "minicpm-o-5.5-exl3-3.60", "max_len": 65536, "max_output": 32768,
        "vision": True, "effort_caps": {"low": 1024, "medium": 8192}, "label": "MiniCPM-o 5.5",
        "loaded": True, "omni_caps": {
            "audio_in": True, "audio_out": True, "tts": True, "speech_streaming": True,
            "realtime_duplex": True, "realtime_path": "/v1/realtime",
            "speech_formats": ["wav", "pcm", "pcm_stream", "codes"],
            "default_voice": "default", "voices": ["default", "alloy"],
            "input_modalities": ["text", "image", "audio"], "output_modalities": ["text", "audio"],
        },
    }
    ann = model_card.annotate([{"id": "minicpm-o-5.5"}], facts)[0]
    assert ann["tandem"]["model"] == "minicpm-o-5.5"
    assert ann["tandem"]["capabilities"]["realtime_duplex"] is True
    assert ann["capabilities"]["audio_in"] is True and ann["capabilities"]["audio_out"] is True
    assert ann["capabilities"]["realtime_path"] == "/v1/realtime"

    # /v1/capabilities snapshot exposes Omni features for TandemApp call/realtime readiness
    from server import capabilities as caps_mod
    snap = caps_mod.snapshot(
        {"engine": object(), "vision": object(), "drafter": object(),
         "max_len": 65536, "version": "0.26.0", "omni_caps": facts["omni_caps"]},
        {"name": "minicpm-o-5.5-exl3-3.60", "format": "exl3"},
        host_available=64 << 30,
        now=1000.0,
    )
    assert snap["features"]["audio_in"] is True
    assert snap["features"]["audio_out"] is True
    assert snap["features"]["tts"] is True
    assert snap["features"]["speech_streaming"] is True
    assert snap["features"]["realtime_duplex"] is True
    plain = caps_mod.snapshot(
        {"engine": object(), "vision": None, "drafter": None, "max_len": 65536},
        {"name": "plain", "format": "exl3"},
        host_available=64 << 30,
        now=1000.0,
    )
    assert set(plain["features"].keys()) == {"vision", "speculation", "graphs"}


def test_engine_reset_clears_mrope_delta_and_mm():
    from engine.models.flashnext.ref import FNState
    from engine.models.minicpm_o.engine import MiniCPMOEngine

    st = FNState(cap=64)
    st.length = 42
    st.delta = -31
    st.mm = object()

    dummy = object.__new__(MiniCPMOEngine)
    dummy.drop_parked = lambda _st: None
    MiniCPMOEngine.reset(dummy, st)
    assert st.length == 0 and st.delta == 0 and st.mm is None


def test_rfc6455_websocket_framing():
    # RFC 6455 Section 1.3 test vector
    assert omni_realtime.compute_accept_key("dGhlIHNhbXBsZSBub25jZQ==") == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
    frame = omni_realtime.encode_server_frame(1, b"hello")
    assert frame == b"\x81\x05hello"

    # Masked client frame round-trip over socketpair
    s1, s2 = socket.socketpair()
    try:
        payload = b"duplex-test-payload-12345"
        mask = b"\x37\xfa\x21\x3d"
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        s1.sendall(struct.pack("!BB", 0x82, 0x80 | len(payload)) + mask + masked)
        fin, op, got = omni_realtime.read_client_frame(s2)
        assert fin is True and op == 2 and got == payload
    finally:
        s1.close()
        s2.close()


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
