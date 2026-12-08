"""HC-Cascade v4.0 Qwen4-MoE family knobs: auto-joined into `engine.settings.KNOBS` and pinned by `manifest()`."""

KNOBS: dict[str, tuple] = {
    "HCCASCADE_PHASE_GATED": ("1", "engine/models/hc_cascade_qwen4_moe/config.py"),
    "HCCASCADE_SIDECAR_PREC": ("fp32", "engine/models/hc_cascade_qwen4_moe/config.py"),
    "HCCASCADE_ADAPTER_PATH": ("", "engine/models/hc_cascade_qwen4_moe/config.py"),
}
