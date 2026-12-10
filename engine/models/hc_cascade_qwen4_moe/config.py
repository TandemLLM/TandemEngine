"""HC-Cascade v4.0 Qwen4-MoE (`hc_cascade_qwen4_moe`) checkpoint configuration and sidecar loader.

Extends `Qwen4MoeConfig` while preserving strictly 40 physical layers (1.00x QSA KV, 1.00x GDN,
1.00x prefix cache), parses the `hc_cascade` sidecar configuration (from checkpoint `config.json`,
`<model_dir>/hc_cascade/config.json`, sidecar `.json`, or `.safetensors` `__metadata__`), and loads
the 200 unquantized FP32 adapter tensors (`FourStreamHCRouterRefine` L12..39 + `StatelessTwoHopMoECascade`
L12..27).
"""

from __future__ import annotations

import glob
import json
import math
import os
import struct
from dataclasses import asdict, dataclass, fields

from engine.config import resolve_snapshot
from engine.models.hc_cascade_qwen4_moe import knobs as _knobs  # noqa: F401
from engine.models.qwen4_moe.config import (
    FAMILY_TYPES as _BASE_FAMILY_TYPES,
    Qwen4MoeConfig,
    config_from_dict as _base_config_from_dict,
)
from engine.settings import SETTINGS as _S

FAMILY_TYPES = ("hc_cascade_qwen4_moe",)
ARCHITECTURES = ("HCCascadeQwen4MoeForConditionalGeneration", "HCCascadeQwen4MoeForCausalLM")

VALID_SIDECAR_PRECS = frozenset(("fp32", "bf16"))
_NONE_TOKENS = frozenset(("none", "off", "0", "false", "zero"))

_DEFAULT_SIDECAR_BY_PREC: dict[str, tuple[str, ...]] = {
    "fp32": (
        "hc_cascade/hc_cascade_v40_qwen4_35b_fp32.safetensors",
        "hc_cascade_v40_qwen4_35b_fp32.safetensors",
        "hc_cascade/sidecar_fp32.safetensors",
    ),
    "bf16": (
        "hc_cascade/hc_cascade_v40_qwen4_35b_bf16.safetensors",
        "hc_cascade_v40_qwen4_35b_bf16.safetensors",
        "hc_cascade/sidecar_bf16.safetensors",
    ),
}


@dataclass
class HCCascadeV4Config:
    """Architecture configuration for HC-Cascade v4.0 on Qwen4-MoE."""

    version: str = "hc-cascade-v4.0"
    base_model_id: str = "Qwen/Qwen4-35B-A3B"

    num_hidden_layers: int = 40
    hidden_size: int = 2048
    hc_count: int = 4
    num_experts: int = 256
    top_k: int = 8

    router_refine_start: int = 12
    router_refine_end: int = 40
    hop2_start: int = 12
    hop2_end: int = 28

    router_refine_rank: int = 16
    router_max_logit_delta: float = 2.0

    hop2_query_rank: int = 64
    hop2_router_rank: int = 16
    hop2_out_rank: int = 32
    hop2_u_gate_bias: float = -2.5
    hop2_gate_init: float = 0.55
    hop2_target_lanes: tuple[int, ...] = (2, 3)

    teacher_top_k: int = 24
    rms_eps: float = 1e-6

    @property
    def stream_dim(self) -> int:
        return int(self.hc_count) * int(self.hidden_size)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hop2_target_lanes"] = list(self.hop2_target_lanes)
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "HCCascadeV4Config":
        d = dict(data)
        if "hop2_target_lanes" in d and d["hop2_target_lanes"] is not None:
            raw_lanes = d["hop2_target_lanes"]
            if isinstance(raw_lanes, str):
                raw_lanes = json.loads(raw_lanes)
            d["hop2_target_lanes"] = tuple(int(x) for x in raw_lanes)
        int_fields = {
            "num_hidden_layers", "hidden_size", "hc_count", "num_experts", "top_k",
            "router_refine_start", "router_refine_end", "hop2_start", "hop2_end",
            "router_refine_rank", "hop2_query_rank", "hop2_router_rank", "hop2_out_rank",
            "teacher_top_k",
        }
        float_fields = {"router_max_logit_delta", "hop2_u_gate_bias", "hop2_gate_init", "rms_eps"}
        valid = {f.name for f in fields(cls)}
        kw = {}
        for k, v in d.items():
            if k not in valid or v is None:
                continue
            if k in int_fields:
                kw[k] = int(v)
            elif k in float_fields:
                kw[k] = float(v)
            else:
                kw[k] = v
        return cls(**kw)

    @classmethod
    def load_json(cls, path: str) -> "HCCascadeV4Config":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


@dataclass
class HCCascadeQwen4MoeConfig(Qwen4MoeConfig):
    """Qwen4-MoE config extended with HC-Cascade v4.0 adapter & phase-gating parameters."""

    router_refine_start: int = 12
    router_refine_end: int = 40
    hop2_start: int = 12
    hop2_end: int = 28

    router_refine_rank: int = 16
    router_max_logit_delta: float = 2.0

    hop2_query_rank: int = 64
    hop2_router_rank: int = 16
    hop2_out_rank: int = 32
    hop2_u_gate_bias: float = -2.5
    hop2_gate_init: float = 0.55
    hop2_target_lanes: tuple[int, ...] = (2, 3)

    phase_gated: bool = True
    sidecar_prec: str = "fp32"
    sidecar_path: str | None = None
    explicit_sidecar: bool = False

    @property
    def cascade_cfg(self) -> HCCascadeV4Config:
        return HCCascadeV4Config(
            num_hidden_layers=self.num_hidden_layers,
            hidden_size=self.hidden_size,
            hc_count=self.hc_count,
            num_experts=self.num_experts,
            top_k=self.num_experts_per_tok,
            router_refine_start=self.router_refine_start,
            router_refine_end=self.router_refine_end,
            hop2_start=self.hop2_start,
            hop2_end=self.hop2_end,
            router_refine_rank=self.router_refine_rank,
            router_max_logit_delta=self.router_max_logit_delta,
            hop2_query_rank=self.hop2_query_rank,
            hop2_router_rank=self.hop2_router_rank,
            hop2_out_rank=self.hop2_out_rank,
            hop2_u_gate_bias=self.hop2_u_gate_bias,
            hop2_gate_init=self.hop2_gate_init,
            hop2_target_lanes=self.hop2_target_lanes,
            rms_eps=self.rms_norm_eps,
        )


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


def _probe_dir_for_sidecar(root: str, prec: str, hc_cfg: dict | None = None) -> tuple[str | None, str]:
    """Locate a bundled HC-Cascade sidecar `.safetensors` inside `root`, preferring `prec`."""
    other = "bf16" if prec == "fp32" else "fp32"
    hc = hc_cfg if isinstance(hc_cfg, dict) else {}

    def _candidates(p: str) -> list[str]:
        out: list[str] = []
        rel = hc.get(f"sidecar_{p}")
        if isinstance(rel, str) and rel.strip():
            out.append(rel.strip())
        out.extend(_DEFAULT_SIDECAR_BY_PREC[p])
        return out

    for p in (prec, other):
        for rel in _candidates(p):
            exp = os.path.expanduser(rel)
            cand = exp if os.path.isabs(exp) else os.path.join(root, rel)
            if os.path.isfile(cand):
                return os.path.abspath(cand), p

    for search_dir in (os.path.join(root, "hc_cascade"), root):
        if not os.path.isdir(search_dir):
            continue
        files = sorted(glob.glob(os.path.join(search_dir, "*.safetensors")))
        # Do not mistake base model shards in `root` for a sidecar file.
        if search_dir == root:
            files = [f for f in files if "hc_cascade" in os.path.basename(f).lower() or "sidecar" in os.path.basename(f).lower()]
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
    hc_cfg: dict,
    prec: str,
    adapter_override: str | None = None,
) -> tuple[str | None, bool, str]:
    """Return `(resolved_path_or_None, was_explicit_override, actual_prec)`."""
    raw = (
        adapter_override
        if adapter_override is not None
        else (_S.get("HCCASCADE_ADAPTER_PATH", "") or "")
    ).strip()
    if raw:
        if raw.lower() in _NONE_TOKENS:
            return None, True, prec
        p = os.path.expanduser(raw)
        if os.path.isdir(p):
            found, actual = _probe_dir_for_sidecar(p, prec, hc_cfg)
            if found is not None:
                return found, True, actual
            raise FileNotFoundError(f"no HC-Cascade sidecar .safetensors found in directory {p!r}")
        base_low = os.path.basename(p).lower()
        actual = "bf16" if "bf16" in base_low else ("fp32" if "fp32" in base_low else prec)
        return os.path.abspath(p), True, actual

    if model_path and os.path.isdir(model_path):
        found, actual = _probe_dir_for_sidecar(model_path, prec, hc_cfg)
        if found is not None:
            return found, False, actual

    for p in (prec, "fp32", "bf16"):
        rel = hc_cfg.get(f"sidecar_{p}")
        if isinstance(rel, str) and rel.strip():
            expanded = os.path.expanduser(rel.strip())
            if os.path.isabs(expanded) and os.path.isfile(expanded):
                return os.path.abspath(expanded), False, p
    return None, False, prec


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


def _read_sidecar_meta(model_path: str, sidecar_path: str | None) -> dict:
    """Merge metadata from bundled `<model>/hc_cascade/config.json`, then `.safetensors` `__metadata__`,
    `<sidecar_dir>/config.json`, and sibling `.json` so an explicit sidecar takes precedence."""
    out: dict = {}
    if model_path and os.path.isdir(model_path):
        hc_json = os.path.join(model_path, "hc_cascade", "config.json")
        if os.path.isfile(hc_json):
            try:
                with open(hc_json, encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    out.update(data)
            except Exception:  # noqa: BLE001
                pass
    if sidecar_path:
        out.update(_read_safetensors_meta(sidecar_path))
        sdir = os.path.dirname(sidecar_path)
        for cand in (
            os.path.join(sdir, "config.json"),
            os.path.splitext(sidecar_path)[0] + ".json",
        ):
            if os.path.isfile(cand):
                try:
                    with open(cand, encoding="utf-8") as f:
                        data = json.load(f)
                    if isinstance(data, dict):
                        if "router_refine_start" in data:
                            out.update(data)
                        elif isinstance(data.get("hc_cascade"), dict):
                            out.update(data["hc_cascade"])
                except Exception:  # noqa: BLE001
                    pass
    return out


def _normalize_raw_for_base(raw: dict) -> dict:
    """Ensure `qwen4_moe.config.config_from_dict` accepts `hc_cascade_qwen4_moe` model types cleanly."""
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


def expected_adapter_keys(cfg: HCCascadeV4Config) -> list[str]:
    """Return the exact canonical list of adapter tensor keys for `cfg`."""
    keys: list[str] = []
    for lid in range(cfg.router_refine_start, min(cfg.router_refine_end, cfg.num_hidden_layers)):
        keys.append(f"router_refiners.{lid}.down_proj.weight")
        keys.append(f"router_refiners.{lid}.up_proj.weight")
    for lid in range(cfg.hop2_start, min(cfg.hop2_end, cfg.num_hidden_layers)):
        pfx = f"hop2_cascades.{lid}."
        keys.extend((
            pfx + "u_gate_w",
            pfx + "u_gate_b",
            pfx + "query_down",
            pfx + "query_up",
            pfx + "router_delta_down",
            pfx + "router_delta_up",
            pfx + "g_hop2",
            pfx + "out_down",
            pfx + "out_up",
        ))
    return keys


def load_hc_cascade_adapter_tensors(sidecar_path: str, cfg: HCCascadeV4Config | None = None) -> dict[str, "torch.Tensor"]:
    """Load and validate an HC-Cascade v4.0 adapter `.safetensors` file onto CPU."""
    from safetensors.torch import load_file

    if not os.path.isfile(sidecar_path):
        raise FileNotFoundError(f"HC-Cascade sidecar checkpoint not found: {sidecar_path!r}")
    sd = load_file(sidecar_path, device="cpu")
    if cfg is not None:
        want = set(expected_adapter_keys(cfg))
        got = set(sd.keys())
        missing = sorted(want - got)
        unexpected = sorted(got - want)
        if missing or unexpected:
            raise RuntimeError(
                f"HC-Cascade adapter tensor mismatch in {sidecar_path!r}: "
                f"missing={missing[:5]} ({len(missing)}), unexpected={unexpected[:5]} ({len(unexpected)})"
            )
    return sd


def config_from_dict(
    raw: dict,
    path: str = "",
    gen_raw: dict | None = None,
    *,
    phase_gated: bool | None = None,
    sidecar_prec: str | None = None,
    adapter_path: str | None = None,
) -> HCCascadeQwen4MoeConfig:
    """Parse and strictly validate an HC-Cascade v4.0 Qwen4-MoE `config.json` mapping."""
    base_cfg = _base_config_from_dict(_normalize_raw_for_base(raw), path=path, gen_raw=gen_raw)
    hc = raw.get("hc_cascade")
    if hc is None:
        hc = {}
    if not isinstance(hc, dict):
        raise ValueError(f"config.json['hc_cascade'] must be a mapping, got {type(hc).__name__}")

    prec_raw = (
        sidecar_prec
        if sidecar_prec is not None
        else (_S.get("HCCASCADE_SIDECAR_PREC", "fp32") or "fp32")
    ).strip().lower()
    if prec_raw not in VALID_SIDECAR_PRECS:
        raise ValueError(
            f"HCCASCADE_SIDECAR_PREC must be one of {sorted(VALID_SIDECAR_PRECS)}, got {prec_raw!r}"
        )

    resolved_path, explicit_sidecar, actual_prec = _resolve_sidecar_path(
        path, hc, prec_raw, adapter_override=adapter_path
    )
    meta = _read_sidecar_meta(path, resolved_path)
    merged = dict(meta)
    merged.update(hc)

    if phase_gated is not None:
        eff_phase_gated = bool(phase_gated)
    else:
        env_pg = (_S.get("HCCASCADE_PHASE_GATED", "") or "").strip()
        if env_pg:
            eff_phase_gated = _parse_bool(env_pg, True)
        elif "phase_gated" in merged and merged["phase_gated"] is not None:
            eff_phase_gated = _parse_bool(merged["phase_gated"], True)
        else:
            eff_phase_gated = True

    def _get_int(key: str, default: int) -> int:
        v = merged.get(key)
        return int(default) if v is None else int(v)

    def _get_float(key: str, default: float) -> float:
        v = merged.get(key)
        return float(default) if v is None else float(v)

    L = base_cfg.num_hidden_layers
    rr_start = _get_int("router_refine_start", 12)
    rr_end = _get_int("router_refine_end", L)
    h2_start = _get_int("hop2_start", 12)
    h2_end = _get_int("hop2_end", min(28, L))
    if not (0 <= rr_start <= rr_end <= L):
        raise ValueError(f"invalid router_refine bounds [{rr_start}, {rr_end}) for num_hidden_layers={L}")
    if not (0 <= h2_start <= h2_end <= L):
        raise ValueError(f"invalid hop2 bounds [{h2_start}, {h2_end}) for num_hidden_layers={L}")

    rr_rank = _get_int("router_refine_rank", 16)
    rr_max_delta = _get_float("router_max_logit_delta", 2.0)
    h2_q_rank = _get_int("hop2_query_rank", 64)
    h2_r_rank = _get_int("hop2_router_rank", 16)
    h2_o_rank = _get_int("hop2_out_rank", 32)
    h2_u_bias = _get_float("hop2_u_gate_bias", -2.5)
    h2_g_init = _get_float("hop2_gate_init", 0.55)
    if rr_rank < 1 or h2_q_rank < 1 or h2_r_rank < 1 or h2_o_rank < 1:
        raise ValueError(
            f"invalid HC-Cascade ranks: router_refine={rr_rank}, query={h2_q_rank}, "
            f"router_delta={h2_r_rank}, out={h2_o_rank}"
        )
    if not math.isfinite(rr_max_delta) or rr_max_delta < 0.0:
        raise ValueError(f"router_max_logit_delta must be finite and >= 0, got {rr_max_delta!r}")

    raw_lanes = merged.get("hop2_target_lanes", (2, 3))
    if isinstance(raw_lanes, str):
        raw_lanes = json.loads(raw_lanes)
    target_lanes = tuple(int(x) for x in raw_lanes)
    if not target_lanes or any(l < 0 or l >= base_cfg.hc_count for l in target_lanes):
        raise ValueError(f"invalid hop2_target_lanes={target_lanes} for hc_count={base_cfg.hc_count}")
    if len(set(target_lanes)) != len(target_lanes):
        raise ValueError(f"duplicate entries in hop2_target_lanes: {target_lanes}")

    base_kw = {f.name: getattr(base_cfg, f.name) for f in fields(Qwen4MoeConfig)}
    top_mt = str(raw.get("model_type") or "")
    if top_mt in FAMILY_TYPES:
        base_kw["model_type"] = top_mt

    return HCCascadeQwen4MoeConfig(
        **base_kw,
        router_refine_start=rr_start,
        router_refine_end=rr_end,
        hop2_start=h2_start,
        hop2_end=h2_end,
        router_refine_rank=rr_rank,
        router_max_logit_delta=rr_max_delta,
        hop2_query_rank=h2_q_rank,
        hop2_router_rank=h2_r_rank,
        hop2_out_rank=h2_o_rank,
        hop2_u_gate_bias=h2_u_bias,
        hop2_gate_init=h2_g_init,
        hop2_target_lanes=target_lanes,
        phase_gated=eff_phase_gated,
        sidecar_prec=actual_prec,
        sidecar_path=resolved_path,
        explicit_sidecar=explicit_sidecar,
    )


def load_hc_cascade_qwen4_moe_config(path: str) -> HCCascadeQwen4MoeConfig:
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
