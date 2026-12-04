"""Qwen4-MoE family knobs: auto-joined into `engine.settings.KNOBS` and pinned by `manifest()`."""

KNOBS: dict[str, tuple] = {
    "QWEN4_GRAPHS": ("1", "engine/models/qwen4_moe/describe.py"),
    "QWEN4_DENSE_FMT": ("bf16", "engine/models/qwen4_moe/describe.py"),
    "QWEN4_EXPERTS_FMT": ("auto", "engine/models/qwen4_moe/names.py"),
    "QWEN4_HC_INT8": ("0", "engine/models/qwen4_moe/names.py"),
    "QWEN4_KV_FP8": ("0", "engine/models/qwen4_moe/describe.py"),
    "QWEN4_PLE_MODE": ("auto", "engine/models/qwen4_moe/ple.py"),
    "QWEN4_PLE_CACHE_GB": ("2", "engine/models/qwen4_moe/ple.py"),
    "QWEN4_DFLASH2_CKPT": ("", "engine/models/qwen4_moe/dflash2_head.py"),
    "QWEN4_DFLASH2_TAP": ("hc_mean", "engine/models/qwen4_moe/describe.py"),
    "QWEN4_DFLASH2_TREE": ("auto", "engine/models/qwen4_moe/dflash2_head.py"),
    "QWEN4_DFLASH2_PROJ": ("bf16", "engine/models/qwen4_moe/dflash2_head.py"),
    "QWEN4_DFLASH2_HEAD": ("bf16", "engine/models/qwen4_moe/dflash2_head.py"),
    "QWEN4_MTP_DEPTH": ("0", "engine/models/qwen4_moe/mtp_head.py"),
}
