"""Loop4-HC Qwen4-MoE family knobs: auto-joined into `engine.settings.KNOBS` and pinned by `manifest()`."""

KNOBS: dict[str, tuple] = {
    "LOOP4HC_NUM_PASSES": ("", "engine/models/loop4hc_qwen4_moe/config.py"),
    "LOOP4HC_LOOP_CD_OMEGA": ("", "engine/models/loop4hc_qwen4_moe/config.py"),
    "LOOP4HC_SIDECAR_PREC": ("fp32", "engine/models/loop4hc_qwen4_moe/config.py"),
    "LOOP4HC_CKPT_PATH": ("", "engine/models/loop4hc_qwen4_moe/config.py"),
}
