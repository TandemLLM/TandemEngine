"""Inkling 2 family knobs: joined into engine.settings.KNOBS at import and pinned by Manifest.modules."""

KNOBS: dict[str, tuple] = {
    "INKLING2_GRAPHS": ("1", "engine/models/inkling2/describe.py"),
    "INKLING2_DENSE_FP8": ("1", "engine/models/inkling2/describe.py"),
    "INKLING2_PREFILL_DENSE": ("fp8", "engine/models/inkling2/describe.py"),
    "INKLING2_DFLASH2_CKPT": ("", "engine/models/inkling2/dflash2_head.py"),
    "INKLING2_DFLASH2_NVFP4": ("fp8", "engine/models/inkling2/dflash2_head.py"),
    "INKLING2_DFLASH2_HEAD": ("nvfp4", "engine/models/inkling2/dflash2_head.py"),
    "INKLING2_DFLASH2_EMBED_NORM": ("1", "engine/models/inkling2/dflash2_head.py"),
    "INKLING2_DFLASH2_TREE": ("auto", "engine/models/inkling2/dflash2_head.py"),
}
