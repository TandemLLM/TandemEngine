"""The `hc_cascade_qwen4_moe` family's entry in the model registry (`engine/models/__init__.py` discovers it)."""

from __future__ import annotations

import json
import os

from engine.models import Arch, register
from engine.models.hc_cascade_qwen4_moe.config import ARCHITECTURES, FAMILY_TYPES
from engine.models.qwen4_moe.spec import SERVE_SPEC


def detect(raw_or_path, path: str | None = None) -> bool:
    """Return True when a config mapping or checkpoint directory carries HC-Cascade v4.0 metadata or sidecar."""
    if path is not None:
        root = os.path.expanduser(str(path))
        if os.path.isdir(os.path.join(root, "hc_cascade")):
            return True
    if isinstance(raw_or_path, str):
        root = os.path.expanduser(raw_or_path)
        if os.path.isdir(os.path.join(root, "hc_cascade")):
            return True
        cp = os.path.join(root, "config.json")
        if os.path.isfile(cp):
            try:
                with open(cp, encoding="utf-8") as f:
                    raw = json.load(f)
            except Exception:  # noqa: BLE001
                return False
            return detect(raw)
        return False
    if not isinstance(raw_or_path, dict):
        return False
    if "hc_cascade" in raw_or_path and isinstance(raw_or_path["hc_cascade"], dict):
        return True
    names = [str(a) for a in (raw_or_path.get("architectures") or [])]
    if any(a in ARCHITECTURES for a in names):
        return True
    types = (
        str(raw_or_path.get("model_type") or ""),
        str((raw_or_path.get("text_config") or {}).get("model_type") or ""),
    )
    return any(t in FAMILY_TYPES for t in types if t)


ARCH = register(Arch(
    name="hc_cascade_qwen4_moe",
    architectures=ARCHITECTURES,
    model_types=FAMILY_TYPES,
    config="engine.models.hc_cascade_qwen4_moe.config:load_hc_cascade_qwen4_moe_config",
    engine="engine.methods.serving.serving:Serving",
    package="models/hc_cascade_qwen4_moe",
    serve="engine.models.hc_cascade_qwen4_moe.describe:serve",
    manifest="engine.models.hc_cascade_qwen4_moe.describe:manifest",
    rank=85,
    spec=SERVE_SPEC,
    uses=(
        "engine/models/qwen4_moe/config.py",
        "engine/models/qwen4_moe/csrc/kernels/qwen4_sm121.cu",
        "engine/models/qwen4_moe/describe.py",
        "engine/models/qwen4_moe/kernels.py",
        "engine/models/qwen4_moe/knobs.py",
        "engine/models/qwen4_moe/names.py",
        "engine/models/qwen4_moe/ple.py",
        "engine/models/qwen4_moe/spec.py",
        "engine/models/qwen4_moe/tokenizer.py",
    ),
))
