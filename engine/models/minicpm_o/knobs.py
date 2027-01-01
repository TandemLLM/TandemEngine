"""MiniCPM-o 5.5 family knobs (`engine/settings.py` discovers and merges this table at import)."""

from __future__ import annotations

KNOBS: dict[str, tuple[str, str]] = {
    # E4M3 KV cache for the 10 full-attention layers (0: BF16, 1: FP8 E4M3).
    "MINICPMO_KV_FP8": ("0", "engine/models/minicpm_o/engine.py"),
    # Enable n-gram lookup drafting when speculation is requested.
    "MINICPMO_LOOKUP": ("1", "engine/models/minicpm_o/serving.py"),
    # Load the Whisper-medium audio input tower when present in the checkpoint.
    "MINICPMO_AUDIO": ("1", "engine/models/minicpm_o/serving.py"),
    # Load the 20-layer Llama causal speech-code decoder when present.
    "MINICPMO_TTS": ("1", "engine/models/minicpm_o/serving.py"),
    # Load the CausalMaskedDiffWithXvec + CausalHiFT 24 kHz neural vocoder when present.
    "MINICPMO_VOCODER": ("1", "engine/models/minicpm_o/serving.py"),
    # Enable the /v1/realtime full-duplex session engine when audio + TTS + vocoder are ready.
    "MINICPMO_DUPLEX": ("1", "engine/models/minicpm_o/serving.py"),
    # Optional directory for custom TVOC v1 voice presets (defaults to <pack>/assets/voices or state dir).
    "MINICPMO_VOICES_DIR": ("", "engine/models/minicpm_o/serving.py"),
}
