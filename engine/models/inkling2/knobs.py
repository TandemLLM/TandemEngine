"""Inkling 2 family knobs: joined into engine.settings.KNOBS at import and pinned by Manifest.modules."""

KNOBS: dict[str, tuple] = {
    "INKLING2_GRAPHS": ("1", "engine/models/inkling2/describe.py"),
    "INKLING2_DSPARK": ("1", "engine/models/inkling2/describe.py"),
    "INKLING2_LOOP_PASSES": ("0", "engine/models/inkling2/describe.py"),
}
