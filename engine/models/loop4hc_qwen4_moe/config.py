"""Loop4-HC Qwen4-MoE (`loop4hc_qwen4_moe`) checkpoint configuration parser.

Extends `Qwen4MoeConfig` while preserving the physical `num_hidden_layers` (e.g., 40)
so `qwen4_moe.names.load` loads frozen base weights untouched, and parses the
`loop4hc` sidecar metadata block + family knob overrides.
"""

from __future__ import annotations

import glob
import json
import math
import os
import struct
from dataclasses import dataclass, fields

from engine.config import resolve_snapshot
from engine.models.loop4hc_qwen4_moe import knobs as _knobs  # noqa: F401
from engine.models.qwen4_moe.config import (
    FAMILY_TYPES as _BASE_FAMILY_TYPES,
    Qwen4MoeConfig,
    config_from_dict as _base_config_from_dict,
)
from engine.settings import SETTINGS as _S

FAMILY_TYPES = ("loop4hc_qwen4_moe",)
ARCHITECTURES = ("Loop4HCQwen4MoeForConditionalGeneration", "Loop4HCQwen4MoeForCausalLM")

VALID_SIDECAR_PRECS = frozenset(("fp32", "bf16"))
_NONE_TOKENS = frozenset(("none", "off", "0", "false", "zero"))

_DEFAULT_SIDECAR_BY_PREC: dict[str, tuple[str, ...]] = {
    "fp32": (
        "loop4hc/loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors",
        "loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors",
        "loop4hc/loop4hc_v31_qwen4_35b_fp32.safetensors",
        "loop4hc_v31_qwen4_35b_fp32.safetensors",
        "loop4hc/loop4hc_v31_qwen4_35b_zero_lora_fp32.safetensors",
        "loop4hc_v31_qwen4_35b_zero_lora_fp32.safetensors",
        "loop4hc/sidecar_fp32.safetensors",
    ),
    "bf16": (
        "loop4hc/loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors",
        "loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors",
        "loop4hc/loop4hc_v31_qwen4_35b_bf16.safetensors",
        "loop4hc_v31_qwen4_35b_bf16.safetensors",
        "loop4hc/loop4hc_v31_qwen4_35b_zero_lora_bf16.safetensors",
        "loop4hc_v31_qwen4_35b_zero_lora_bf16.safetensors",
        "loop4hc/sidecar_bf16.safetensors",
    ),
}


@dataclass
class Loop4HCQwen4MoeConfig(Qwen4MoeConfig):
    """Qwen4-MoE config extended with Loop4-HC v3.0/v3.1 recurrent-depth sidecar parameters."""

    core_start: int = 12
    core_end: int = 28
    mixer_layers: tuple[int, ...] = (15, 19, 23, 27)
    num_passes: int = 3
    entry_rank: int = 128
    mixer_rank: int = 128
    query_dim: int = 64
    loop_cd_omega: float = 0.0
    sidecar_prec: str = "fp32"
    sidecar_path: str | None = None
    explicit_sidecar: bool = False
    use_rms_match_delta: bool = True
    bailout_max: float = 0.15

    @property
    def num_virtual_layers(self) -> int:
        return self.num_hidden_layers + (self.num_passes - 1) * (self.core_end - self.core_start)


def _probe_dir_for_sidecar(root: str, prec: str, l4_cfg: dict | None = None) -> tuple[str | None, str]:
    """Locate a bundled sidecar `.safetensors` inside `root`, preferring `prec`, and return `(path, resolved_prec)`."""
    other = "bf16" if prec == "fp32" else "fp32"
    l4 = l4_cfg if isinstance(l4_cfg, dict) else {}

    def _candidates(p: str) -> list[str]:
        out: list[str] = []
        rel = l4.get(f"sidecar_{p}")
        if isinstance(rel, str) and rel.strip():
            out.append(rel.strip())
        out.extend(_DEFAULT_SIDECAR_BY_PREC[p])
        return out

    for p in (prec, other):
        for rel in _candidates(p):
            cand = os.path.expanduser(rel) if os.path.isabs(os.path.expanduser(rel)) else os.path.join(root, rel)
            if os.path.isfile(cand):
                return os.path.abspath(cand), p

    # Fallback: discover any safetensors inside `<root>/loop4hc/` matching `prec` first.
    l4_dir = os.path.join(root, "loop4hc")
    if os.path.isdir(l4_dir):
        files = sorted(glob.glob(os.path.join(l4_dir, "*.safetensors")))
        for f in files:
            if prec in os.path.basename(f).lower():
                return os.path.abspath(f), prec
        if files:
            base_low = os.path.basename(files[0]).lower()
            inferred = "bf16" if "bf16" in base_low else ("fp32" if "fp32" in base_low else prec)
            return os.path.abspath(files[0]), inferred
    return None, prec


def _resolve_sidecar_path(
    model_path: str,
    l4_cfg: dict,
    prec: str,
    ckpt_override: str | None = None,
) -> tuple[str | None, bool, str]:
    """Return `(resolved_path_or_None, was_explicit_override, actual_prec)`."""
    raw = (ckpt_override if ckpt_override is not None else (_S.get("LOOP4HC_CKPT_PATH", "") or "")).strip()
    if raw:
        if raw.lower() in _NONE_TOKENS:
            return None, True, prec
        p = os.path.expanduser(raw)
        if os.path.isdir(p):
            found, actual = _probe_dir_for_sidecar(p, prec, l4_cfg)
            if found is not None:
                return found, True, actual
            raise FileNotFoundError(f"no Loop4-HC sidecar .safetensors found in directory {p!r}")
        base_low = os.path.basename(p).lower()
        actual = "bf16" if "bf16" in base_low else ("fp32" if "fp32" in base_low else prec)
        return os.path.abspath(p), True, actual

    if model_path and os.path.isdir(model_path):
        found, actual = _probe_dir_for_sidecar(model_path, prec, l4_cfg)
        if found is not None:
            return found, False, actual

    for p in (prec, "fp32", "bf16"):
        rel = l4_cfg.get(f"sidecar_{p}")
        if isinstance(rel, str) and rel.strip():
            expanded = os.path.expanduser(rel.strip())
            if os.path.isabs(expanded) and os.path.isfile(expanded):
                return os.path.abspath(expanded), False, p
    return None, False, prec


def _normalize_raw_for_base(raw: dict) -> dict:
    """Ensure `qwen4_moe.config.config_from_dict` accepts `loop4hc_qwen4_moe` model types cleanly."""
    top_mt = str(raw.get("model_type") or "")
    text = raw.get("text_config") if isinstance(raw.get("text_config"), dict) else None
    mt = str((text or raw).get("model_type") or top_mt)
    if top_mt in _BASE_FAMILY_TYPES or mt in _BASE_FAMILY_TYPES:
        return raw
    if top_mt not in FAMILY_TYPES and mt not in FAMILY_TYPES:
        raise ValueError(f"model_type {top_mt!r}/{mt!r} is not in {FAMILY_TYPES + _BASE_FAMILY_TYPES}")
    patched = dict(raw)
    if top_mt in FAMILY_TYPES or not top_mt:
        patched["model_type"] = "qwen4_moe"
    if text is not None:
        patched_text = dict(text)
        if str(patched_text.get("model_type") or "") in FAMILY_TYPES:
            patched_text["model_type"] = "qwen4_moe_text"
        patched["text_config"] = patched_text
    return patched


def _parse_bool(val, default: bool = True) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("0", "false", "no", "off"):
        return False
    if s in ("1", "true", "yes", "on"):
        return True
    raise ValueError(f"invalid boolean value {val!r}")


def _read_safetensors_meta(sidecar_path: str) -> dict:
    """Read `__metadata__` from a `.safetensors` header without loading tensors."""
    if not os.path.isfile(sidecar_path):
        return {}
    try:
        if os.path.getsize(sidecar_path) < 8:
            return {}
        with open(sidecar_path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            if hdr_len == 0 or hdr_len > 16 * 1024 * 1024:
                return {}
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        meta = hdr.get("__metadata__") if isinstance(hdr, dict) else None
        return meta if isinstance(meta, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _read_sidecar_meta(sidecar_path: str | None) -> dict:
    if not sidecar_path:
        return {}
    out = _read_safetensors_meta(sidecar_path)
    stem, _ = os.path.splitext(sidecar_path)
    jp = stem + ".json"
    if os.path.isfile(jp):
        try:
            with open(jp, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                out.update(data)
        except Exception:  # noqa: BLE001
            pass
    return out


def config_from_dict(
    raw: dict,
    path: str = "",
    gen_raw: dict | None = None,
    *,
    num_passes: int | None = None,
    loop_cd_omega: float | None = None,
    sidecar_prec: str | None = None,
    ckpt_path: str | None = None,
    use_rms_match_delta: bool | None = None,
    bailout_max: float | None = None,
) -> Loop4HCQwen4MoeConfig:
    """Parse and strictly validate a Loop4-HC Qwen4-MoE `config.json` mapping."""
    base_cfg = _base_config_from_dict(_normalize_raw_for_base(raw), path=path, gen_raw=gen_raw)
    l4 = raw.get("loop4hc")
    if l4 is None:
        l4 = {}
    if not isinstance(l4, dict):
        raise ValueError(f"config.json['loop4hc'] must be a mapping, got {type(l4).__name__}")

    prec_raw = (
        sidecar_prec
        if sidecar_prec is not None
        else (_S.get("LOOP4HC_SIDECAR_PREC", "fp32") or "fp32")
    ).strip().lower()
    if prec_raw not in VALID_SIDECAR_PRECS:
        raise ValueError(f"LOOP4HC_SIDECAR_PREC must be one of {sorted(VALID_SIDECAR_PRECS)}, got {prec_raw!r}")

    resolved_path, explicit_sidecar, actual_prec = _resolve_sidecar_path(path, l4, prec_raw, ckpt_override=ckpt_path)
    meta = _read_sidecar_meta(resolved_path)

    if num_passes is not None:
        eff_passes = int(num_passes)
    else:
        env_passes = (_S.get("LOOP4HC_NUM_PASSES", "") or "").strip()
        eff_passes = int(env_passes) if env_passes else int(l4.get("num_passes", 3))
    if eff_passes < 1:
        raise ValueError(f"num_passes must be >= 1, got {eff_passes}")

    if loop_cd_omega is not None:
        eff_omega = float(loop_cd_omega)
    else:
        env_omega = (_S.get("LOOP4HC_LOOP_CD_OMEGA", "") or "").strip()
        eff_omega = float(env_omega) if env_omega else float(l4.get("loop_cd_omega", 0.0))
    if not math.isfinite(eff_omega):
        raise ValueError(f"loop_cd_omega must be finite, got {eff_omega!r}")

    core_start = int(l4.get("core_start", meta.get("core_start", 12)))
    core_end = int(l4.get("core_end", meta.get("core_end", 28)))
    if not (0 <= core_start < core_end <= base_cfg.num_hidden_layers):
        raise ValueError(
            f"invalid core bounds [{core_start}, {core_end}) for num_hidden_layers={base_cfg.num_hidden_layers}"
        )

    raw_mixers = l4.get("mixer_layers", meta.get("mixer_layers", (15, 19, 23, 27)))
    mixer_layers = tuple(int(x) for x in raw_mixers)
    for lid in mixer_layers:
        if not (core_start <= lid < core_end):
            raise ValueError(f"mixer_layers entry {lid} outside core [{core_start}, {core_end})")
    if len(set(mixer_layers)) != len(mixer_layers):
        raise ValueError(f"duplicate entries in mixer_layers: {mixer_layers}")

    entry_rank = int(l4.get("entry_rank", meta.get("entry_rank", 128)))
    mixer_rank = int(l4.get("mixer_rank", meta.get("mixer_rank", 128)))
    query_dim = int(l4.get("query_dim", meta.get("query_dim", 64)))
    if entry_rank < 1 or mixer_rank < 1 or query_dim < 1:
        raise ValueError(
            f"invalid Loop4-HC dimensions entry_rank={entry_rank}, mixer_rank={mixer_rank}, query_dim={query_dim}"
        )

    if use_rms_match_delta is not None:
        eff_use_rms_match_delta = bool(use_rms_match_delta)
    elif "use_rms_match_delta" in l4 and l4["use_rms_match_delta"] is not None:
        eff_use_rms_match_delta = _parse_bool(l4["use_rms_match_delta"], True)
    elif "use_rms_match_delta" in meta and meta["use_rms_match_delta"] is not None:
        eff_use_rms_match_delta = _parse_bool(meta["use_rms_match_delta"], True)
    else:
        eff_use_rms_match_delta = True

    if bailout_max is not None:
        eff_bailout_max = float(bailout_max)
    else:
        raw_bmax = None
        for src in (l4, meta):
            for bk in ("bailout_max", "bailout_gate_max"):
                if bk in src and src[bk] is not None:
                    raw_bmax = src[bk]
                    break
            if raw_bmax is not None:
                break
        eff_bailout_max = float(raw_bmax) if raw_bmax is not None else 0.15
    if not math.isfinite(eff_bailout_max) or eff_bailout_max < 0.0:
        raise ValueError(f"bailout_max must be finite and >= 0, got {eff_bailout_max!r}")

    base_kw = {f.name: getattr(base_cfg, f.name) for f in fields(Qwen4MoeConfig)}
    top_mt = str(raw.get("model_type") or "")
    if top_mt in FAMILY_TYPES:
        base_kw["model_type"] = top_mt

    return Loop4HCQwen4MoeConfig(
        **base_kw,
        core_start=core_start,
        core_end=core_end,
        mixer_layers=mixer_layers,
        num_passes=eff_passes,
        entry_rank=entry_rank,
        mixer_rank=mixer_rank,
        query_dim=query_dim,
        loop_cd_omega=eff_omega,
        sidecar_prec=actual_prec,
        sidecar_path=resolved_path,
        explicit_sidecar=explicit_sidecar,
        use_rms_match_delta=eff_use_rms_match_delta,
        bailout_max=eff_bailout_max,
    )


def load_loop4hc_qwen4_moe_config(path: str) -> Loop4HCQwen4MoeConfig:
    snap = resolve_snapshot(path)
    with open(os.path.join(snap, "config.json"), encoding="utf-8") as f:
        raw = json.load(f)
    gen_raw = None
    gp = os.path.join(snap, "generation_config.json")
    if os.path.isfile(gp):
        try:
            with open(gp, encoding="utf-8") as gf:
                gen_raw = json.load(gf)
        except Exception:  # noqa: BLE001
            gen_raw = None
    return config_from_dict(raw, path=snap, gen_raw=gen_raw)
