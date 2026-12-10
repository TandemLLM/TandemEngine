"""HC-Cascade v4.0 Qwen4-MoE (`hc_cascade_qwen4_moe`) declarative model description on TandemEngine.

Preserves strictly 40 physical layers (`1.00x` QSA KV, `1.00x` GDN, `1.00x` prefix cache), exact
`Qwen4Tap` sites `[19, 23, 27, 31, 35]`, native `DFlash2` block-8 speculation, bundled 27-layer ViT,
and `KV_FP8`, while attaching:
  - `FourStreamHCRouterRefine` (`L12..39`, 28 layers, FP32)
  - `StatelessTwoHopMoECascade` (`L12..27`, 16 layers, FP32, orthogonal injection into HC lanes `(2, 3)`)

Dual-plan phase-gated execution (`phase_gated_cascade`):
  - Both `stock` and `cascade` plans share ONE `GenericState`, ONE set of packed base weights (zero
    duplicated VRAM), and ONE `GraphCache` (namespaced automatically by `plan.digest()`).
  - Chunk prefill (`regime == "chunk"`), short-prompt prefill, non-thinking requests, and answer-phase
    decode/verify (all staged `phase_mask == 0`) dispatch to the `stock` plan (`0.00 ms` cascade overhead,
    bitwise Stock `T=1`).
  - Thinking-phase decode/verify and mixed-phase blocks/multi-lane joint passes dispatch to the `cascade`
    plan with per-row staged `phase_mask` (`INT32`, width `1`), keeping `phase_mask == 0` rows bitwise
    identical to Stock `T=1` and `</think>` transitions bit-identical to token-by-token decode.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import torch

from engine.methods.formats.nvfp4 import NVFP4MoEBank
from engine.methods.manifest import Manifest
from engine.methods.ops.base import Op
from engine.methods.ops.linear import Linear
from engine.methods.ops.pick import Pick
from engine.methods.passes import plan as P
from engine.methods.passes.plan import Model, Site
from engine.methods.serving import build
from engine.models.adapter import Capabilities
from engine.models.hc_cascade_qwen4_moe import knobs as _knobs  # noqa: F401
from engine.models.hc_cascade_qwen4_moe.cascade import (
    HCCascadeHop2,
    HCCascadeMixerHC,
    HCCascadeMoEOp,
    HCCascadeRouterRefiner,
    PhaseStageContext,
)
from engine.models.hc_cascade_qwen4_moe.config import (
    HCCascadeQwen4MoeConfig,
    load_hc_cascade_adapter_tensors,
    load_hc_cascade_qwen4_moe_config,
)
from engine.models.qwen4_moe import describe as Q4D
from engine.models.qwen4_moe import names as N
from engine.models.qwen4_moe.config import FAMILY_TYPES as _BASE_FAMILY_TYPES
from engine.models.qwen4_moe.tokenizer import load_tokenizer as _qwen4_load_tokenizer
from engine.settings import SETTINGS as _S

BLOCK_ROWS = Q4D.BLOCK_ROWS
CHUNK_ROWS = Q4D.CHUNK_ROWS

PREFILL_TOK_S_EST = 5200.0
_UNSET = object()


@dataclass
class LoadedHCCascadeQwen4Moe(N.LoadedQwen4Moe):
    """Frozen Qwen4-MoE base weights paired with unquantized FP32 HC-Cascade v4.0 adapter tensors."""

    sidecar_tensors: dict[str, torch.Tensor] | None = None
    sidecar_path: str | None = None
    cascade_modules: dict = field(default_factory=dict)


def _load_base_weights(cfg: HCCascadeQwen4MoeConfig, device: str, log=print) -> tuple[N.LoadedQwen4Moe, dict]:
    """Load frozen base Qwen4-MoE weights via `qwen4_moe.names.load` (with standalone causal-LM fallback)."""
    snap = cfg.path
    with open(os.path.join(snap, "config.json"), encoding="utf-8") as f:
        raw_cfg = json.load(f)
    top_mt = str(raw_cfg.get("model_type") or "")
    text_mt = str((raw_cfg.get("text_config") or {}).get("model_type") or "")
    if top_mt in _BASE_FAMILY_TYPES or text_mt in _BASE_FAMILY_TYPES:
        _, loaded, timing = N.load(snap, device=device, log=log)
        return loaded, timing

    from safetensors import safe_open

    t0 = time.perf_counter()
    dev = torch.device(device)
    experts_fmt = (_S.get("QWEN4_EXPERTS_FMT", "auto") or "auto").strip().lower()
    hc_int8 = (_S.get("QWEN4_HC_INT8", "0") or "0").strip() == "1"
    single = os.path.join(snap, "model.safetensors")
    if os.path.isfile(single):
        raw: dict = {}
        with safe_open(single, framework="pt", device=str(dev)) as f:
            for k in f.keys():
                if N.canonical(k) is not None:
                    raw[k] = f.get_tensor(k)
        loaded = N.host_loaded(cfg, raw, experts_fmt=experts_fmt, hc_int8=hc_int8)
        raw.clear()
        dt = time.perf_counter() - t0
        if log:
            log(f"[load] HC-Cascade Qwen4-MoE base ({loaded.notes}): 1 shard in {dt:.2f}s")
        return loaded, {"total_s": round(dt, 3), "notes": loaded.notes}

    ip = os.path.join(snap, "model.safetensors.index.json")
    with open(ip, encoding="utf-8") as f:
        wm = json.load(f)["weight_map"]
    raw_all: dict = {}
    by_shard: dict[str, list[str]] = {}
    for k, sh in wm.items():
        if N.canonical(k) is not None:
            by_shard.setdefault(sh, []).append(k)
    for sh, keys in sorted(by_shard.items()):
        with safe_open(os.path.join(snap, sh), framework="pt", device=str(dev)) as sf:
            for k in keys:
                raw_all[k] = sf.get_tensor(k)
    loaded = N.host_loaded(cfg, raw_all, experts_fmt=experts_fmt, hc_int8=hc_int8)
    raw_all.clear()
    dt = time.perf_counter() - t0
    if log:
        log(f"[load] HC-Cascade Qwen4-MoE base ({loaded.notes}): {len(by_shard)} shards in {dt:.2f}s")
    return loaded, {"total_s": round(dt, 3), "notes": loaded.notes}


def load(path: str, device: str = "cpu", log=print) -> tuple[HCCascadeQwen4MoeConfig, LoadedHCCascadeQwen4Moe, dict]:
    """Load frozen Qwen4-MoE base weights + unquantized FP32 HC-Cascade v4.0 sidecar."""
    t0 = time.perf_counter()
    cfg = load_hc_cascade_qwen4_moe_config(path)
    base, timing = _load_base_weights(cfg, device=device, log=log)

    sidecar_tensors: dict[str, torch.Tensor] | None = None
    if cfg.sidecar_path is not None:
        sidecar_tensors = load_hc_cascade_adapter_tensors(cfg.sidecar_path, cfg.cascade_cfg)
        if log:
            mode_s = "phase-gated" if cfg.phase_gated else "uniform"
            log(
                f"[load] HC-Cascade v4.0 sidecar ({cfg.sidecar_prec}, {mode_s}, "
                f"{len(sidecar_tensors)} tensors): {cfg.sidecar_path}"
            )
    elif log:
        log("[load] HC-Cascade v4.0 running with zero-identity sidecar (exact Stock T=1 identity)")

    mode_tag = "pg" if cfg.phase_gated else "uni"
    notes = f"{base.notes}+hc-cascade-v40-{mode_tag}-{cfg.sidecar_prec if sidecar_tensors is not None else 'zero'}"
    loaded = LoadedHCCascadeQwen4Moe(
        W=base.W,
        experts=base.experts,
        ple_tables=base.ple_tables,
        ple_hashes=base.ple_hashes,
        mtp=base.mtp,
        mtp_experts=base.mtp_experts,
        has_vision=base.has_vision,
        idx=base.idx,
        notes=notes,
        sidecar_tensors=sidecar_tensors,
        sidecar_path=cfg.sidecar_path,
    )
    dt = time.perf_counter() - t0
    out_timing = dict(timing) if isinstance(timing, dict) else {}
    out_timing["total_s"] = round(dt, 3)
    out_timing["notes"] = notes
    return cfg, loaded, out_timing


class HCCascadeParts(Q4D.Parts):
    """Qwen4-MoE `Parts` with a shared `pack_cache` so `stock` and `cascade` plans share zero-copy weights."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pack_cache: dict = {}

    def _lin(self, key: str, quant_ok: bool = True, f32: bool = False) -> Linear:
        ck = ("lin", key, bool(quant_ok))
        w = self.pack_cache.get(ck)
        if w is None:
            w = self.W[key]
            if quant_ok:
                w = Q4D._maybe_quant_dense(w, self.dense_fmt, self.cuda)
            self.pack_cache[ck] = w
        return Linear(w, self.formats, f32=f32, label=key)

    def _moe_common(self, li: int) -> dict:
        m = f"layers.{li}.mlp."
        rt_w = self.W[m + "gate.weight"]
        sg_w = self.W[m + "shared_expert_gate.weight"]
        sgu_raw = self.W[m + "shared_expert.gate_up.weight"]
        router_shg_w = None
        sgu_inter = False
        if (
            self.sm12x and self.dtype == torch.bfloat16
            and torch.is_tensor(rt_w) and torch.is_tensor(sg_w)
            and rt_w.dtype == torch.bfloat16 and sg_w.dtype == torch.bfloat16
        ):
            ck = (li, "moe_router_shg")
            router_shg_w = self.pack_cache.get(ck)
            if router_shg_w is None:
                router_shg_w = self.pack_cache[ck] = torch.cat((rt_w, sg_w), dim=0).contiguous()
        if (
            self.sm12x and self.dense_fmt == "fp8"
            and torch.is_tensor(sgu_raw) and sgu_raw.dtype == torch.bfloat16
            and (sgu_raw.shape[1] % 64) == 0 and (sgu_raw.shape[0] % 16) == 0
        ):
            ck = (li, "moe_sgu_fp8")
            sgu_w = self.pack_cache.get(ck)
            if sgu_w is None:
                I_sh = int(sgu_raw.shape[0]) // 2
                w_inter = torch.stack((sgu_raw[:I_sh], sgu_raw[I_sh:]), dim=1).reshape(2 * I_sh, sgu_raw.shape[1]).contiguous()
                sgu_w = self.pack_cache[ck] = Q4D._FP8PCWeight.from_bf16(w_inter)
            sgu_lin = Linear(sgu_w, self.formats, label=m + "shared_expert.gate_up.weight")
            sgu_inter = True
        else:
            sgu_lin = self._lin(m + "shared_expert.gate_up.weight", quant_ok=True)
        return dict(
            layer=li,
            cfg=self.cfg,
            router_lin=self._lin(m + "gate.weight", quant_ok=False),
            bank=self.experts[li],
            shared_gate_up=sgu_lin,
            shared_down=self._lin(m + "shared_expert.down_proj.weight", quant_ok=True),
            shared_gate=self._lin(m + "shared_expert_gate.weight", quant_ok=False),
            dtype=self.dtype,
            router_shg_w=router_shg_w,
            shared_gu_interleaved=sgu_inter,
        )

    def moe_stock(self, li: int) -> Q4D.Qwen4MoEOp:
        return Q4D.Qwen4MoEOp(**self._moe_common(li))

    def moe_cascade(
        self,
        li: int,
        refiner: HCCascadeRouterRefiner | None,
        phase_ctx: PhaseStageContext,
        phase_gated: bool,
    ) -> HCCascadeMoEOp:
        return HCCascadeMoEOp(
            **self._moe_common(li),
            refiner=refiner,
            phase_ctx=phase_ctx,
            phase_gated=phase_gated,
        )

    def cascade_residual(self, phase_gated: bool) -> HCCascadeMixerHC:
        c = self.cfg
        hc_int8 = (_S.get("QWEN4_HC_INT8", "0") == "1")
        return HCCascadeMixerHC(
            c.hidden_size,
            c.hc_count,
            c.rms_norm_eps,
            dtype=self.dtype,
            fused_mix=(self.cuda and hc_int8),
            phase_gated=phase_gated,
        )


def _build_cascade_modules(
    cfg: HCCascadeQwen4MoeConfig,
    sidecar_tensors: dict[str, torch.Tensor] | None,
    dev: torch.device,
) -> tuple[dict[int, HCCascadeRouterRefiner], dict[int, HCCascadeHop2], dict]:
    """Instantiate all FP32 HC-Cascade v4.0 router refiners (`L12..39`) and Hop-2 modules (`L12..27`)."""
    refiners: dict[int, HCCascadeRouterRefiner] = {}
    hop2s: dict[int, HCCascadeHop2] = {}
    modules: dict = {}

    stream_dim = int(cfg.hc_count) * int(cfg.hidden_size)
    for lid in range(cfg.router_refine_start, min(cfg.router_refine_end, cfg.num_hidden_layers)):
        rr = HCCascadeRouterRefiner(
            stream_dim=stream_dim,
            num_experts=cfg.num_experts,
            rank=cfg.router_refine_rank,
            max_logit_delta=cfg.router_max_logit_delta,
        )
        if sidecar_tensors is not None:
            rr.load_from_tensors(sidecar_tensors, lid, dev)
        else:
            rr.to(dev)
            rr.zero_identity_()
        refiners[lid] = rr
        modules[f"router_refiners.{lid}"] = rr

    for lid in range(cfg.hop2_start, min(cfg.hop2_end, cfg.num_hidden_layers)):
        h2 = HCCascadeHop2(
            hc_count=cfg.hc_count,
            hidden_size=cfg.hidden_size,
            num_experts=cfg.num_experts,
            top_k=cfg.num_experts_per_tok,
            norm_topk_prob=cfg.norm_topk_prob,
            query_rank=cfg.hop2_query_rank,
            router_rank=cfg.hop2_router_rank,
            out_rank=cfg.hop2_out_rank,
            u_gate_bias=cfg.hop2_u_gate_bias,
            gate_init=cfg.hop2_gate_init,
            max_logit_delta=cfg.router_max_logit_delta,
            target_lanes=cfg.hop2_target_lanes,
            eps=cfg.rms_norm_eps,
        )
        if sidecar_tensors is not None:
            h2.load_from_tensors(sidecar_tensors, lid, dev)
        else:
            h2.to(dev)
            h2.zero_identity_()
        hop2s[lid] = h2
        modules[f"hop2_cascades.{lid}"] = h2

    return refiners, hop2s, modules


def describe(
    cfg: HCCascadeQwen4MoeConfig,
    loaded: N.LoadedQwen4Moe,
    device="cpu",
    max_len: int = 32768,
    dtype: torch.dtype | None = None,
    sidecar_tensors: dict[str, torch.Tensor] | None = None,
    tap_layers: tuple[int, ...] | None = None,
    tap_mode: str | None = None,
    kv_fp8: bool | None = None,
    dense_fmt: str | None = None,
) -> Model:
    """Build the 40-layer HC-Cascade v4.0 `Model` description (and paired zero-overhead `stock` twin)."""
    if dtype is None:
        ew = loaded.W.get("embed_tokens.weight")
        dtype = ew.dtype if (torch.is_tensor(ew) and ew.dtype in (torch.bfloat16, torch.float32)) else torch.bfloat16

    dev = torch.device(device)
    parts = HCCascadeParts(cfg, loaded, device=device, max_len=max_len, dtype=dtype, kv_fp8=kv_fp8, dense_fmt=dense_fmt)

    sc_tensors = sidecar_tensors
    if sc_tensors is None:
        sc_tensors = getattr(loaded, "sidecar_tensors", None)
    if sc_tensors is None and cfg.sidecar_path is not None:
        if os.path.isfile(cfg.sidecar_path):
            sc_tensors = load_hc_cascade_adapter_tensors(cfg.sidecar_path, cfg.cascade_cfg)
        elif cfg.explicit_sidecar:
            raise FileNotFoundError(f"HC-Cascade sidecar checkpoint not found: {cfg.sidecar_path!r}")

    refiners, hop2s, cascade_modules = _build_cascade_modules(cfg, sc_tensors, dev)
    if hasattr(loaded, "cascade_modules"):
        loaded.cascade_modules = cascade_modules
    if hasattr(loaded, "sidecar_tensors") and sidecar_tensors is None:
        loaded.sidecar_tensors = None

    taps = Q4D._tap_layers_for_dflash2() if tap_layers is None else tuple(int(x) for x in tap_layers)
    mode = (_S.get("QWEN4_DFLASH2_TAP", "hc_mean") if tap_mode is None else tap_mode).strip().lower()
    tap_at: dict[int, list[int]] = {}
    for k in taps:
        site_idx = 2 * (k + 1)
        if 0 <= site_idx < 2 * cfg.num_hidden_layers:
            tap_at.setdefault(site_idx, []).append(k)

    phase_ctx = PhaseStageContext(phase_gated=cfg.phase_gated)
    embed_op = parts.embed()
    head_op = parts.head()
    pick_op = Pick()
    end_fp8 = isinstance(head_op.w, Q4D._FP8PCWeight)
    end_nv4 = isinstance(head_op.w, N.NVFP4LinearWeight)
    end_kw = parts.hc_open("hyper_connection_mixer.", prequant_fp8=end_fp8, prequant_nv4=end_nv4)

    R_hc = cfg.hc_lowrank
    stock_sites: list[Site] = []
    cascade_sites: list[Site] = []

    for li in range(cfg.num_hidden_layers):
        attn_idx = 2 * li
        pre_ops: list[Op] = []
        if li == 0:
            pre_ops.append(parts.image_rows())
        for k in tap_at.get(attn_idx, ()):
            pre_ops.append(Q4D.Qwen4Tap(k, cfg.hc_count, cfg.hidden_size, mode=mode))
        if cfg.has_ple(li):
            pre_ops.append(parts.ple(li))

        attn_hc = f"layers.{li}.attn_hyper_connection."
        mlp_hc = f"layers.{li}.mlp_hyper_connection."
        if li + 1 < cfg.num_hidden_layers:
            next_layer_norm = None if cfg.has_ple(li + 1) else parts.W[f"layers.{li + 1}.attn_hyper_connection.hc_norm.weight"]
        else:
            next_layer_norm = parts.W["hyper_connection_mixer.hc_norm.weight"]

        attn_op = parts.qsa(li) if cfg.is_full(li) else parts.gdn(li)
        want_fp8_attn = (parts.dense_fmt == "fp8")
        want_nv4_moe = isinstance(parts.experts[li], NVFP4MoEBank)

        attn_site = Site(
            attn_op,
            pre=tuple(pre_ops),
            open=parts.hc_open(attn_hc, prequant_fp8=want_fp8_attn),
            close={"rank": R_hc, "next_norm": parts.W[mlp_hc + "hc_norm.weight"]},
        )
        stock_sites.append(attn_site)
        cascade_sites.append(attn_site)

        stock_moe = parts.moe_stock(li)
        mlp_open_stock = parts.hc_open(mlp_hc, prequant_fp8=want_fp8_attn, prequant_nv4=want_nv4_moe)
        stock_sites.append(Site(
            stock_moe,
            open=mlp_open_stock,
            close={"rank": R_hc, "next_norm": next_layer_norm},
        ))

        refiner = refiners.get(li)
        hop2 = hop2s.get(li)
        if refiner is not None or hop2 is not None:
            casc_moe = parts.moe_cascade(li, refiner, phase_ctx, cfg.phase_gated)
            mlp_open_casc = dict(mlp_open_stock)
            if refiner is not None:
                mlp_open_casc["capture_hc_norm"] = True
            mlp_close_casc: dict = {"rank": R_hc, "next_norm": next_layer_norm}
            if hop2 is not None:
                mlp_close_casc.update(
                    hop2=hop2,
                    hop2_gate_w=parts.W[f"layers.{li}.mlp.gate.weight"],
                    hop2_bank=parts.experts[li],
                    hop2_moe_op=casc_moe,
                    hop2_layer=li,
                )
            cascade_sites.append(Site(casc_moe, open=mlp_open_casc, close=mlp_close_casc))
        else:
            cascade_sites.append(Site(
                stock_moe,
                open=mlp_open_stock,
                close={"rank": R_hc, "next_norm": next_layer_norm},
            ))

    stock_model = Model(
        embed=embed_op,
        residual=parts.residual(),
        sites=stock_sites,
        end=end_kw,
        head=head_op,
        pick=pick_op,
        vocab=cfg.vocab_size,
        hidden=cfg.hidden_size,
        dtype=dtype,
        block_rows=BLOCK_ROWS,
        chunk_rows=CHUNK_ROWS,
    )
    cascade_model = Model(
        embed=embed_op,
        residual=parts.cascade_residual(cfg.phase_gated),
        sites=cascade_sites,
        end=end_kw,
        head=head_op,
        pick=pick_op,
        vocab=cfg.vocab_size,
        hidden=cfg.hidden_size,
        dtype=dtype,
        block_rows=BLOCK_ROWS,
        chunk_rows=CHUNK_ROWS,
    )
    cascade_model._hc_stock_model = stock_model
    cascade_model._hc_phase_ctx = phase_ctx
    cascade_model._hc_phase_gated = bool(cfg.phase_gated)
    cascade_model._hc_cfg = cfg
    return cascade_model


# ------------------------------------------------------------------ Dual-Plan Runtime & Phase Notification API
class _DualPlanDict(dict):
    """Transparent dual-plan map dispatching `stock` vs `cascade` plans on the same `GraphCache`."""

    def __init__(self, cascade_plans: dict, stock_model: Model, device, phase_gated: bool):
        super().__init__(cascade_plans)
        self._stock_model = stock_model
        self._device = device
        self._phase_gated = bool(phase_gated)
        self._stock: dict = {
            r: P.compile(stock_model, r, device)
            for r in ("row", "block")
        }
        self.pending_active: list[bool] = []
        self.override_active: bool | None = None
        self.last_used: str = "cascade"
        self.dispatch_counts: dict[str, int] = {"stock": 0, "cascade": 0}

    def _want_stock(self, regime: str) -> bool:
        if not self._phase_gated:
            return False
        if regime == "chunk":
            return True
        if self.override_active is not None:
            return not self.override_active
        if self.pending_active:
            return not any(self.pending_active)
        return False

    def _get_stock(self, regime: str) -> P.Plan:
        got = self._stock.get(regime)
        if got is None:
            got = self._stock[regime] = P.compile(self._stock_model, regime, self._device)
        return got

    def stock_plan(self, regime: str) -> P.Plan:
        return self._get_stock(regime)

    def cascade_plan(self, regime: str) -> P.Plan:
        if regime not in self:
            super().__setitem__(regime, P.compile(self._cascade_model, regime, self._device))
        return super().__getitem__(regime)

    def __getitem__(self, regime: str):
        if self._want_stock(regime):
            self.last_used = "stock"
            return self._get_stock(regime)
        self.last_used = "cascade"
        return super().__getitem__(regime)

    def get(self, regime: str, default=None):
        if self._want_stock(regime):
            self.last_used = "stock"
            return self._get_stock(regime)
        if regime in self:
            self.last_used = "cascade"
            return super().__getitem__(regime)
        return default


class _MonotonicMultiEntPool(Q4D._MultiEntPool):
    """Capture-unique `_MultiEntPool` eliminating cross-`cls` `_cap_map` aliasing and silent wrap-around."""

    def write(self, _key, arr) -> torch.Tensor:
        n = int(arr.shape[0])
        cap = bool(torch.cuda.is_current_stream_capturing())
        if cap:
            s = self._next_cap
            if s >= self.slots:
                raise RuntimeError(f"_MultiEntPool capture slot overflow ({s} >= {self.slots})")
            self._next_cap = s + 1
        else:
            self.ev.synchronize()
            s = 0
        self.h.numpy()[s, :n] = arr
        dst = self.d[s, :n]
        dst.copy_(self.h[s, :n], non_blocking=True)
        if not cap:
            self.ev.record()
        return dst


def _harden_multi_pools(min_slots: int = 257) -> None:
    """Upgrade every live `Q4D._MultiEntPool` to capture-unique slots sized past `max_graphs`."""
    want = int(min_slots)
    for pool in list(Q4D._MULTI_POOLS):
        pool.ev.synchronize()
        if type(pool) is not _MonotonicMultiEntPool:
            pool.__class__ = _MonotonicMultiEntPool
        if int(pool.slots) < want:
            dev = pool.d.device
            shape = (want, pool.max_lanes, pool.width) if pool.width > 1 else (want, pool.max_lanes)
            pool.slots = want
            pool.h = torch.zeros(shape, dtype=pool.dtype, pin_memory=True)
            pool.d = torch.zeros(shape, dtype=pool.dtype, device=dev)
            pool.ev = torch.cuda.Event()
            pool.ev.record()
            pool.reset()


def attach_dual_plan(rt) -> None:
    """Wire dual-plan (`stock` vs `cascade`) dispatch and per-state `phase_mask` staging onto `rt`."""
    if getattr(rt, "_hc_dual_plan_attached", False):
        return
    model = rt.model
    stock_model = getattr(model, "_hc_stock_model", None)
    phase_ctx = getattr(model, "_hc_phase_ctx", None)
    phase_gated = bool(getattr(model, "_hc_phase_gated", True))
    if stock_model is None or phase_ctx is None:
        return

    dual_plans = _DualPlanDict(rt.plans, stock_model, rt.device, phase_gated)
    dual_plans._cascade_model = model
    rt.plans = dual_plans

    orig_stage = rt.stage
    orig_rows = rt.rows
    orig_chunks = rt.chunks

    def _hc_stage(st, tokens, parents, key=None, trace=None, inputs=None):
        phase_ctx.staging_state = st
        try:
            part = orig_stage(st, tokens, parents, key=key, trace=trace, inputs=inputs)
        except BaseException:
            dual_plans.pending_active.clear()
            raise
        finally:
            phase_ctx.staging_state = None
        part._hc_any_active = bool(phase_ctx.last_any_active)
        dual_plans.pending_active.append(part._hc_any_active)
        return part

    def _hc_rows(parts, write=False, trace=None, graphs=None):
        any_active = (not phase_gated) or any(getattr(p, "_hc_any_active", True) for p in parts)
        dual_plans.override_active = any_active
        dual_plans.dispatch_counts["cascade" if any_active else "stock"] += 1
        try:
            return orig_rows(parts, write=write, trace=trace, graphs=graphs)
        finally:
            dual_plans.override_active = None
            dual_plans.pending_active.clear()

    def _hc_chunks(items, yield_=None, trace=None):
        dual_plans.dispatch_counts["stock" if phase_gated else "cascade"] += 1
        return orig_chunks(items, yield_=yield_, trace=trace)

    rt.stage = _hc_stage
    rt.rows = _hc_rows
    rt.chunks = _hc_chunks
    rt._hc_dual_plan_attached = True
    if rt.device.type == "cuda":
        _harden_multi_pools()


def _make_set_reasoning_phase(srv):
    def set_reasoning_phase(active: bool, end_id=_UNSET, end_text=_UNSET) -> None:
        st = srv.st
        act = bool(active)
        st._hc_phase_in_think = act
        srv.reasoning_phase = act
        if end_id is not _UNSET:
            st._hc_think_end_id = None if end_id is None else int(end_id)
        if end_text is not _UNSET:
            st._hc_think_end_text = tuple(int(x) for x in (end_text or ()))

    return set_reasoning_phase


def attach_phase_api(srv) -> None:
    """Attach dual-plan runtime + model-agnostic `set_reasoning_phase` on `srv` and all future side slots."""
    attach_dual_plan(srv.fn)
    if not hasattr(srv, "set_reasoning_phase"):
        srv.set_reasoning_phase = _make_set_reasoning_phase(srv)
    srv.set_reasoning_phase(False)
    if getattr(srv, "gc", None) is not None:
        srv.gc.max_graphs = max(int(getattr(srv.gc, "max_graphs", 64)), 128)
    if hasattr(srv, "side_slot") and not getattr(srv, "_hc_side_slot_wrapped", False):
        orig_side_slot = srv.side_slot

        def _side_slot_with_phase(max_len: int, drafter0=None):
            e2, d2 = orig_side_slot(max_len, drafter0)
            e2.set_reasoning_phase = _make_set_reasoning_phase(e2)
            e2.set_reasoning_phase(False)
            if getattr(e2, "gc", None) is not None:
                e2.gc.max_graphs = max(int(getattr(e2.gc, "max_graphs", 64)), 128)
            if d2 is not None and getattr(d2, "head", None) is not None and getattr(d2, "cut", None) is not None:
                d2.head._cut_ref = d2.cut
            return e2, d2

        srv.side_slot = _side_slot_with_phase
        srv._hc_side_slot_wrapped = True


# ------------------------------------------------------------------ Serving, Precapture & Manifest
CAPS = Capabilities(
    caches=True,
    side_slots=True,
    anchor_grid=CHUNK_ROWS,
    shadow=False,
    joint_verify=True,
    joint_plain=True,
    side_lane=False,
    conductor={"notes": False},
)

MODULES = (
    "engine/models/hc_cascade_qwen4_moe/arch.py",
    "engine/models/hc_cascade_qwen4_moe/cascade.py",
    "engine/models/hc_cascade_qwen4_moe/config.py",
    "engine/models/hc_cascade_qwen4_moe/describe.py",
    "engine/models/hc_cascade_qwen4_moe/knobs.py",
    "engine/models/qwen4_moe/config.py",
    "engine/models/qwen4_moe/describe.py",
    "engine/models/qwen4_moe/kernels.py",
    "engine/models/qwen4_moe/knobs.py",
    "engine/models/qwen4_moe/names.py",
    "engine/models/qwen4_moe/ple.py",
    "engine/models/qwen4_moe/spec.py",
    "engine/models/qwen4_moe/tokenizer.py",
    "engine/methods/formats/base.py",
    "engine/methods/formats/bf16.py",
    "engine/methods/formats/mxfp8.py",
    "engine/methods/formats/nvfp4.py",
    "engine/methods/ops/base.py",
    "engine/methods/ops/embed.py",
    "engine/methods/ops/head.py",
    "engine/methods/ops/image_rows.py",
    "engine/methods/ops/linear.py",
    "engine/methods/ops/mix_gdn.py",
    "engine/methods/ops/norm_gated.py",
    "engine/methods/ops/pick.py",
    "engine/methods/ops/tap.py",
    "engine/methods/passes/plan.py",
    "engine/methods/passes/runtime.py",
    "engine/methods/passes/stage.py",
    "engine/methods/passes/state.py",
    "engine/methods/serving/build.py",
    "engine/methods/serving/serving.py",
    "engine/gdn.py",
    "engine/vision.py",
    "tools/fn_kernels.py",
    "tools/fn_seq_kernels.py",
    "tools/gdn_prefill_kernels.py",
    "tools/k_mxfp8_moe.py",
    "tools/k_nvfp4_moe.py",
    "tools/k_sm121_mma.py",
    "tools/kv_fp8.py",
)


def manifest() -> Manifest:
    return Manifest(arch="hc_cascade_qwen4_moe", modules=MODULES)


def _profile_of(path: str) -> str:
    abs_p = os.path.abspath(path)
    low = os.path.basename(abs_p).lower()
    full_low = abs_p.lower()
    if "nvfp4" in low:
        return "hc-cascade-v40-qwen4-35b-a3b-nvfp4"
    if "fp8" in low:
        return "hc-cascade-v40-qwen4-35b-a3b-fp8"
    if "nvfp4" in full_low:
        return "hc-cascade-v40-qwen4-35b-a3b-nvfp4"
    if "fp8" in full_low:
        return "hc-cascade-v40-qwen4-35b-a3b-fp8"
    return f"hc-cascade-v40-qwen4-35b-a3b-{low}"


FAMILY = build.Family(
    label="HC-Cascade v4.0 Qwen4-35B-A3B",
    model_id="hc-cascade-qwen4-35b-a3b",
    caps=CAPS,
    manifest=manifest,
    load=load,
    describe=describe,
    profile_of=_profile_of,
    prefill_tok_s=PREFILL_TOK_S_EST,
    graphs=lambda: _S.get("QWEN4_GRAPHS", "1") == "1",
    head=Q4D._head_hook,
    vision=Q4D._vision_hook,
    tokenizer=_qwen4_load_tokenizer,
    weights_info={
        "format": "nvfp4+fp8-ple+fp8-dense+fp32-hc-cascade-v40",
        "kv_cache": "fp8/bf16 (10 QSA 16Q/2KV D=256 physical layers, 1.00x KV + 30 GDN states)",
    },
)


def _hc_cascade_precapture(srv, drafter) -> None:
    """Prewarm SM121a workspaces and pre-capture class-0 graphs for both `stock` and `cascade` plans."""
    rt = srv.fn
    if rt.device.type != "cuda" or srv.gc is None:
        return
    try:
        from engine.models.qwen4_moe import kernels as KQ
        from tools.k_sm121_mma import _ensure_fi_swizzled_bank_scales
        if KQ.is_sm12x_cuda(rt.device):
            KQ.prewarm_workspaces(rt.device)
            seen: set[int] = set()
            for site in rt.model.sites:
                bank = getattr(site.op, "bank", None)
                if bank is not None and hasattr(bank, "w13_scale_2") and id(bank) not in seen:
                    seen.add(id(bank))
                    _ensure_fi_swizzled_bank_scales(bank)
    except Exception:  # noqa: BLE001
        pass

    phase_gated = bool(getattr(rt.model, "_hc_phase_gated", True))
    set_phase = getattr(srv, "set_reasoning_phase", None)
    srv.restart()
    srv._ensure(1024)
    if set_phase is not None:
        set_phase(False)
    rt.prompt(srv.st, [100 + (i % 997) for i in range(1024)], head="last")
    srv.restart()
    srv._ensure(BLOCK_ROWS + 8)

    widths = (2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32)
    phases = (False, True) if (phase_gated and set_phase is not None) else (True,)
    for active in phases:
        if set_phase is not None:
            set_phase(active)
        rt.decode(1, srv.st, key=srv._key(1), graphs=srv.gc)
        for b in widths:
            if b <= BLOCK_ROWS:
                rt.verify([1] * b, list(range(-1, b - 1)), srv.st, key=srv._key(b), graphs=srv.gc)
    if set_phase is not None:
        set_phase(False)
    srv.restart()


def serve(a, ctx):
    out = build.serve(a, ctx, FAMILY)
    eng = out.get("engine")
    rt = getattr(eng, "fn", None)
    loaded = getattr(eng, "loaded", None)
    dr = out.get("drafter")
    if dr is not None and getattr(dr, "head", None) is not None and getattr(dr, "cut", None) is not None:
        dr.head._cut_ref = dr.cut
    if eng is not None:
        attach_phase_api(eng)
    if eng is not None and loaded is not None:
        eng.resident_files = loaded.resident_files
    if rt is not None and rt.device.type == "cuda":
        fc = Q4D._make_qwen4_fast_commit(rt)
        if fc is not None:
            rt._fast_commit_fn = fc
    if rt is not None and rt.device.type == "cuda" and FAMILY.graphs():
        from engine.methods.passes.graphs import GraphCache
        from engine.models.graph_set import GraphSet
        rt._joint_graphs = True
        rt._joint_gc = rt.joint_graphs = GraphCache(GraphSet(), warmups=0, max_graphs=128)
        rt._joint_gc.add_on_drop(Q4D.reset_multi_pools)
        _harden_multi_pools(max(257, 2 * int(rt._joint_gc.max_graphs) + 1))
        rt._joint_prefill = bool(getattr(rt.model, "_hc_phase_gated", True))
        rt._short_prompt_graphs = True
        rt._joint_policy = {
            "max_rows": BLOCK_ROWS,
            "shares": {2: 8, 3: 8, 4: 8, 5: 6, 6: 5, 7: 4, 8: 4},
        }
        rt._precapture_fn = _hc_cascade_precapture
    return out
