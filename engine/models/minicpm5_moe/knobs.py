"""MiniCPM5-MoE family knobs: joined into `engine.settings.KNOBS` at import and pinned by `manifest()`."""

KNOBS: dict[str, tuple] = {
    "MINICPM5_GRAPHS": ("1", "engine/models/minicpm5_moe/describe.py"),
    "MINICPM5_DENSE_FMT": ("bf16", "engine/models/minicpm5_moe/describe.py"),
    "MINICPM5_PREFILL_DENSE": ("fp8", "engine/models/minicpm5_moe/describe.py"),
    "MINICPM5_EXPERTS_FMT": ("auto", "engine/models/minicpm5_moe/names.py"),
    "MINICPM5_KV_FP8": ("0", "engine/models/minicpm5_moe/describe.py"),
    "MINICPM5_DSPARK_CKPT": ("", "engine/models/minicpm5_moe/dspark_head.py"),
    "MINICPM5_DSPARK_PROJ": ("fp8", "engine/models/minicpm5_moe/dspark_head.py"),
    "MINICPM5_DSPARK_HEAD": ("nvfp4", "engine/models/minicpm5_moe/dspark_head.py"),
    "MINICPM5_DSPARK_MARKOV": ("cs", "engine/models/minicpm5_moe/dspark_head.py"),
    "MINICPM5_DSPARK_CONF": ("0", "engine/models/minicpm5_moe/dspark_head.py"),
    "MINICPM5_DSPARK_TAP": ("output", "engine/models/minicpm5_moe/describe.py"),
}
