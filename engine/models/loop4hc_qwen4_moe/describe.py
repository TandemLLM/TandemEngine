"""Loop4-HC Qwen4-MoE (`loop4hc_qwen4_moe`) declarative model description on TandemEngine ops/passes/serving.

Unrolls the frozen physical Qwen4-MoE trunk (`L0..L39`) into `40 + (T - 1) * (core_end - core_start)`
virtual layers (`72` for `T = 3`, `core = L12..27`), sharing all frozen physical weights & packed
FP8 dense weights via a physical-layer `pack_cache` (zero duplicated base weight VRAM) while giving
every virtual layer its own independent GDN recurrent state (`54` for `T = 3`) and QSA paged KV /
indexer pool cache (`18` for `T = 3`).

Between recurrent passes and at the 4 QSA core exits (`L15, L19, L23, L27`), unquantized FP32
Depth-AttnRes bridges (`WorkspaceEntry`, `CrossPassMixer`, optional `LoopCD-Hidden`) execute
strictly inside bound `Loop4HCMixerHC.close_step` steps with bitwise row-invariant FP32 Triton
kernels for `M <= 32` (`row` / `block` regimes) and low-HBM BF16-TC chunked bridges (or FP32 cuBLAS
for float32 inputs) for `M > 32`.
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
from engine.methods.ops.mix_gdn import MixGDN
from engine.methods.ops.pick import Pick
from engine.methods.passes.plan import Model, Site
from engine.methods.serving import build
from engine.methods.serving.serving import WS_CAP_BASE, WS_LINE_FLOOR
from engine.models.adapter import Capabilities, CostModel
from engine.models.loop4hc_qwen4_moe import knobs as _knobs  # noqa: F401
from engine.models.loop4hc_qwen4_moe.bridge import (
    Loop4HCMixerHC,
    Loop4HCPreFoldedCrossPassMixer,
    Loop4HCPreFoldedWorkspaceEntry,
    LoopAction,
)
from engine.models.loop4hc_qwen4_moe.config import Loop4HCQwen4MoeConfig, load_loop4hc_qwen4_moe_config
from engine.models.qwen4_moe import describe as Q4D
from engine.models.qwen4_moe import names as N
from engine.models.qwen4_moe.config import FAMILY_TYPES as _BASE_FAMILY_TYPES
from engine.models.qwen4_moe.tokenizer import load_tokenizer as _qwen4_load_tokenizer
from engine.settings import SETTINGS as _S

BLOCK_ROWS = Q4D.BLOCK_ROWS
CHUNK_ROWS = Q4D.CHUNK_ROWS

# Measured GB10 live priors for T=3 (72 virtual layers: 54 GDN + 18 QSA).
PREFILL_TOK_S_EST = 2880.0
DECODE_TOK_S_EST = 30.4
# Transient `lbuf` (704 MiB) + concurrent bridge chunk scratch (~384 MiB) at `M = 4096, T = 3`.
_LBUF_WORKSPACE_BYTES = 1152 * (1 << 20)


@dataclass
class LoadedLoop4HCQwen4Moe(N.LoadedQwen4Moe):
    """Frozen Qwen4-MoE base weights paired with unquantized Loop4-HC sidecar tensors."""

    sidecar_tensors: dict[str, torch.Tensor] | None = None
    sidecar_path: str | None = None
    bridge_modules: dict = field(default_factory=dict)


def _load_base_weights(cfg: Loop4HCQwen4MoeConfig, device: str, log=print) -> tuple[N.LoadedQwen4Moe, dict]:
    """Load frozen base Qwen4-MoE weights via `qwen4_moe.names.load` (with standalone causal-LM fallback)."""
    snap = cfg.path
    with open(os.path.join(snap, "config.json"), encoding="utf-8") as f:
        raw_cfg = json.load(f)
    top_mt = str(raw_cfg.get("model_type") or "")
    text_mt = str((raw_cfg.get("text_config") or {}).get("model_type") or "")
    if top_mt in _BASE_FAMILY_TYPES or text_mt in _BASE_FAMILY_TYPES:
        _, loaded, timing = N.load(snap, device=device, log=log)
        return loaded, timing

    # Standalone `model_type="loop4hc_qwen4_moe"` checkpoint without `text_config.model_type="qwen4_moe_text"`.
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
            log(f"[load] Loop4-HC Qwen4-MoE base ({loaded.notes}): 1 shard in {dt:.2f}s")
        return loaded, {"total_s": round(dt, 3), "notes": loaded.notes}

    # Sharded fallback when `model_type` is exclusively `loop4hc_qwen4_moe`.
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
        log(f"[load] Loop4-HC Qwen4-MoE base ({loaded.notes}): {len(by_shard)} shards in {dt:.2f}s")
    return loaded, {"total_s": round(dt, 3), "notes": loaded.notes}


def _load_sidecar_file(sidecar_path: str) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    if not os.path.isfile(sidecar_path):
        raise FileNotFoundError(f"Loop4-HC sidecar checkpoint not found: {sidecar_path!r}")
    return load_file(sidecar_path, device="cpu")


def load(path: str, device: str = "cpu", log=print) -> tuple[Loop4HCQwen4MoeConfig, LoadedLoop4HCQwen4Moe, dict]:
    """Load frozen Qwen4-MoE base weights + unquantized Loop4-HC Depth-AttnRes sidecar."""
    t0 = time.perf_counter()
    cfg = load_loop4hc_qwen4_moe_config(path)
    base, timing = _load_base_weights(cfg, device=device, log=log)

    sidecar_tensors: dict[str, torch.Tensor] | None = None
    if cfg.num_passes > 1:
        if cfg.sidecar_path is not None:
            sidecar_tensors = _load_sidecar_file(cfg.sidecar_path)
            if log:
                log(
                    f"[load] Loop4-HC sidecar ({cfg.sidecar_prec}, T={cfg.num_passes}, "
                    f"omega={cfg.loop_cd_omega:.3f}, {len(sidecar_tensors)} tensors): {cfg.sidecar_path}"
                )
        elif log:
            log(
                f"[load] Loop4-HC running with zero-identity sidecar "
                f"(T={cfg.num_passes}, exact Stock T=1 identity)"
            )

    notes = f"{base.notes}+loop4hc-t{cfg.num_passes}-{cfg.sidecar_prec if sidecar_tensors is not None else 'zero'}"
    loaded = LoadedLoop4HCQwen4Moe(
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


class Loop4HCParts(Q4D.Parts):
    """Qwen4-MoE `Parts` with physical-layer `pack_cache` (zero weight duplication) and virtual state IDs."""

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

    def residual(
        self,
        *,
        save_anchor_on_begin: bool = False,
        bridge_modules: dict | None = None,
    ) -> Loop4HCMixerHC:
        c = self.cfg
        hc_int8 = (_S.get("QWEN4_HC_INT8", "0") == "1")
        return Loop4HCMixerHC(
            c.hidden_size,
            c.hc_count,
            c.rms_norm_eps,
            mixer_layers=c.mixer_layers,
            dtype=self.dtype,
            fused_mix=(self.cuda and hc_int8),
            save_anchor_on_begin=save_anchor_on_begin,
            bridge_modules=bridge_modules,
        )

    def ple_virtual(self, virt_li: int, phys_li: int) -> Q4D.Qwen4PLEOp:
        p = f"layers.{phys_li}.ple."
        kw = self.W[p + "key_proj.weight"]
        vw = self.W[p + "value_proj.weight"]
        kv_proj = None
        if (
            self.sm12x and self.dense_fmt == "fp8"
            and torch.is_tensor(kw) and torch.is_tensor(vw)
            and kw.dtype == torch.bfloat16 and vw.dtype == torch.bfloat16
            and (kw.shape[1] % 64) == 0 and ((kw.shape[0] + vw.shape[0]) % 8) == 0
        ):
            ck = (phys_li, "ple_kv_fp8")
            kv_w = self.pack_cache.get(ck)
            if kv_w is None:
                kv_w = self.pack_cache[ck] = Q4D._FP8PCWeight.from_bf16(torch.cat((kw, vw), dim=0).contiguous())
            kv_proj = Linear(kv_w, self.formats, label=p + "kv_proj.weight")
        return Q4D.Qwen4PLEOp(
            layer=virt_li,
            cfg=self.cfg,
            ng_hash=self.loaded.ple_hashes[phys_li],
            table=self.loaded.ple_tables[phys_li],
            key_proj=Linear(kw, self.formats, label=p + "key_proj.weight") if kv_proj is not None else self._lin(p + "key_proj.weight", quant_ok=True),
            value_proj=Linear(vw, self.formats, label=p + "value_proj.weight") if kv_proj is not None else self._lin(p + "value_proj.weight", quant_ok=True),
            norm_key=self.W[p + "norm_key.weight"],
            norm_query=self.W[p + "norm_query.weight"],
            norm_conv=self.W[p + "norm_conv.weight"],
            conv_w=self.W[p + "conv1d.weight"],
            dtype=self.dtype,
            kv_proj=kv_proj,
        )

    def gdn_virtual(self, virt_li: int, phys_li: int) -> MixGDN:
        c = self.cfg
        la = f"layers.{phys_li}.linear_attn."
        cls = Q4D.Qwen4GDNOp if (self.sm12x and self.dtype == torch.bfloat16) else MixGDN
        return cls(
            layer=virt_li,
            qkvz=self._lin(la + "qkvz.weight", quant_ok=True),
            ab=self._lin(la + "ab.weight", quant_ok=False),
            out=self._lin(la + "out_proj.weight", quant_ok=True),
            conv_weight=self.W[la + "conv1d.weight"],
            a_log=self.W[la + "A_log"],
            dt_bias=self.W[la + "dt_bias"],
            norm=self.W[la + "norm.weight"],
            key_heads=c.linear_num_key_heads,
            value_heads=c.linear_num_value_heads,
            key_dim=c.linear_key_head_dim,
            value_dim=c.linear_value_head_dim,
            eps=c.rms_norm_eps,
            sigmoid_gate=(c.output_gate_type == "sigmoid"),
            dtype=self.dtype,
            commit="parked",
            capture_commit=True,
            norm_rows=Q4D._fp32_gated_norm if self.dtype == torch.float32 else None,
            kernels=Q4D._Qwen4GDNKernels if (self.cuda and self.dtype == torch.bfloat16) else None,
        )

    def qsa_virtual(self, virt_li: int, phys_li: int) -> Q4D.Qwen4QSAAttnOp:
        sa = f"layers.{phys_li}.self_attn."
        qkv_w = self.W[sa + "qkv.weight"]
        iqk_w = self.W[sa + "indexer.index_qk_proj.weight"]
        qkv_iqk = None
        if (
            self.sm12x and self.dense_fmt == "fp8"
            and torch.is_tensor(qkv_w) and torch.is_tensor(iqk_w)
            and qkv_w.dtype == torch.bfloat16 and iqk_w.dtype == torch.bfloat16
            and (qkv_w.shape[1] % 64) == 0 and ((qkv_w.shape[0] + iqk_w.shape[0]) % 8) == 0
        ):
            ck = (phys_li, "qsa_qkv_iqk_fp8")
            fused = self.pack_cache.get(ck)
            if fused is None:
                fused = self.pack_cache[ck] = Q4D._FP8PCWeight.from_bf16(torch.cat((qkv_w, iqk_w), dim=0).contiguous())
            qkv_iqk = Linear(fused, self.formats, label=sa + "qkv_iqk.weight")
        return Q4D.Qwen4QSAAttnOp(
            layer=virt_li,
            cfg=self.cfg,
            qkv=Linear(qkv_w, self.formats, label=sa + "qkv.weight") if qkv_iqk is not None else self._lin(sa + "qkv.weight", quant_ok=True),
            o_proj=self._lin(sa + "o_proj.weight", quant_ok=True),
            index_qk=Linear(iqk_w, self.formats, label=sa + "indexer.index_qk_proj.weight") if qkv_iqk is not None else self._lin(sa + "indexer.index_qk_proj.weight", quant_ok=True),
            q_norm=self.W[sa + "q_norm.weight"],
            k_norm=self.W[sa + "k_norm.weight"],
            iq_norm=self.W[sa + "indexer.q_layernorm.weight"],
            ik_norm=self.W[sa + "indexer.k_layernorm.weight"],
            cos=self.cos,
            sin=self.sin,
            dtype=self.dtype,
            kv_fp8=self.kv_fp8,
            max_len=self.max_len,
            qkv_iqk=qkv_iqk,
        )

    def moe_virtual(self, virt_li: int, phys_li: int) -> Q4D.Qwen4MoEOp:
        m = f"layers.{phys_li}.mlp."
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
            ck = (phys_li, "moe_router_shg")
            router_shg_w = self.pack_cache.get(ck)
            if router_shg_w is None:
                router_shg_w = self.pack_cache[ck] = torch.cat((rt_w, sg_w), dim=0).contiguous()
        if (
            self.sm12x and self.dense_fmt == "fp8"
            and torch.is_tensor(sgu_raw) and sgu_raw.dtype == torch.bfloat16
            and (sgu_raw.shape[1] % 64) == 0 and (sgu_raw.shape[0] % 16) == 0
        ):
            ck = (phys_li, "moe_sgu_fp8")
            sgu_w = self.pack_cache.get(ck)
            if sgu_w is None:
                I_sh = int(sgu_raw.shape[0]) // 2
                w_inter = torch.stack((sgu_raw[:I_sh], sgu_raw[I_sh:]), dim=1).reshape(2 * I_sh, sgu_raw.shape[1]).contiguous()
                sgu_w = self.pack_cache[ck] = Q4D._FP8PCWeight.from_bf16(w_inter)
            sgu_lin = Linear(sgu_w, self.formats, label=m + "shared_expert.gate_up.weight")
            sgu_inter = True
        else:
            sgu_lin = self._lin(m + "shared_expert.gate_up.weight", quant_ok=True)
        return Q4D.Qwen4MoEOp(
            layer=virt_li,
            cfg=self.cfg,
            router_lin=self._lin(m + "gate.weight", quant_ok=False),
            bank=self.experts[phys_li],
            shared_gate_up=sgu_lin,
            shared_down=self._lin(m + "shared_expert.down_proj.weight", quant_ok=True),
            shared_gate=self._lin(m + "shared_expert_gate.weight", quant_ok=False),
            dtype=self.dtype,
            router_shg_w=router_shg_w,
            shared_gu_interleaved=sgu_inter,
        )


def _build_bridges(
    cfg: Loop4HCQwen4MoeConfig,
    sidecar_tensors: dict[str, torch.Tensor] | None,
    dev: torch.device,
) -> tuple[list[Loop4HCPreFoldedWorkspaceEntry], list[dict[int, Loop4HCPreFoldedCrossPassMixer]], torch.Tensor | None, dict]:
    """Instantiate and pre-fold all FP32 Depth-AttnRes bridges for passes `p = 1 .. T - 1`."""
    T = cfg.num_passes
    if T <= 1:
        return [], [], None, {}

    workspace_entries: list[Loop4HCPreFoldedWorkspaceEntry] = []
    cross_pass_mixers: list[dict[int, Loop4HCPreFoldedCrossPassMixer]] = []
    shared_bufs: dict[str, torch.Tensor] = {}
    bridge_modules: dict = {}

    for p in range(1, T):
        p_idx, rem_idx = p - 1, T - 1 - p
        we = Loop4HCPreFoldedWorkspaceEntry(
            hc_count=cfg.hc_count,
            hidden_size=cfg.hidden_size,
            rank=cfg.entry_rank,
            query_dim=cfg.query_dim,
            num_candidates=p + 1,
            eps=cfg.rms_norm_eps,
            use_rms_match_delta=cfg.use_rms_match_delta,
            bailout_max=cfg.bailout_max,
        )
        if sidecar_tensors is not None:
            we.load_from_ckpt(sidecar_tensors, p_idx=p_idx, rem_idx=rem_idx, dev=dev, shared=shared_bufs)
        else:
            we.to(dev)
            we.zero_identity_()
        workspace_entries.append(we)
        bridge_modules[f"workspace_entry.p{p}"] = we

        pm: dict[int, Loop4HCPreFoldedCrossPassMixer] = {}
        for mlid in cfg.mixer_layers:
            mx = Loop4HCPreFoldedCrossPassMixer(
                hc_count=cfg.hc_count,
                hidden_size=cfg.hidden_size,
                rank=cfg.mixer_rank,
                query_dim=cfg.query_dim,
                num_candidates=p + 1,
                eps=cfg.rms_norm_eps,
                use_rms_match_delta=cfg.use_rms_match_delta,
                bailout_max=cfg.bailout_max,
            )
            if sidecar_tensors is not None:
                mx.load_from_ckpt(sidecar_tensors, layer_id=mlid, p_idx=p_idx, rem_idx=rem_idx, dev=dev, shared=shared_bufs)
            else:
                mx.to(dev)
                mx.zero_identity_()
            pm[mlid] = mx
            bridge_modules[f"cross_pass_mixer.p{p}.l{mlid}"] = mx
        cross_pass_mixers.append(pm)

    omega_buf = torch.tensor([float(cfg.loop_cd_omega)], dtype=torch.float32, device=dev)
    bridge_modules["loop_cd_omega_buf"] = omega_buf
    return workspace_entries, cross_pass_mixers, omega_buf, bridge_modules


def _virtual_schedule(cfg: Loop4HCQwen4MoeConfig) -> list[tuple[int, int, int, str]]:
    """Return `[(virt_li, phys_li, pass_idx, stage), ...]` of length `cfg.num_virtual_layers`."""
    cs, ce, T, L = cfg.core_start, cfg.core_end, cfg.num_passes, cfg.num_hidden_layers
    sched: list[tuple[int, int, int, str]] = []
    for phys_li in range(0, cs):
        sched.append((len(sched), phys_li, 0, "prelude"))
    for p in range(T):
        for phys_li in range(cs, ce):
            sched.append((len(sched), phys_li, p, "core"))
    for phys_li in range(ce, L):
        sched.append((len(sched), phys_li, 0, "coda"))
    assert len(sched) == cfg.num_virtual_layers
    return sched


def describe(
    cfg: Loop4HCQwen4MoeConfig,
    loaded: N.LoadedQwen4Moe,
    device="cpu",
    max_len: int = 32768,
    dtype: torch.dtype | None = None,
    sidecar_tensors: dict[str, torch.Tensor] | None = None,
    kv_fp8: bool | None = None,
    dense_fmt: str | None = None,
) -> Model:
    """Build the unrolled Loop4-HC `Model` description (host CPU run = exact torch reference)."""
    if dtype is None:
        ew = loaded.W.get("embed_tokens.weight")
        dtype = ew.dtype if (torch.is_tensor(ew) and ew.dtype in (torch.bfloat16, torch.float32)) else torch.bfloat16

    dev = torch.device(device)
    P = Loop4HCParts(cfg, loaded, device=device, max_len=max_len, dtype=dtype, kv_fp8=kv_fp8, dense_fmt=dense_fmt)

    sc_tensors = sidecar_tensors
    if sc_tensors is None:
        sc_tensors = getattr(loaded, "sidecar_tensors", None)
    if sc_tensors is None and cfg.num_passes > 1 and cfg.sidecar_path is not None:
        if os.path.isfile(cfg.sidecar_path):
            sc_tensors = _load_sidecar_file(cfg.sidecar_path)
        elif cfg.explicit_sidecar:
            raise FileNotFoundError(f"Loop4-HC sidecar checkpoint not found: {cfg.sidecar_path!r}")

    workspace_entries, cross_pass_mixers, omega_buf, bridge_modules = _build_bridges(cfg, sc_tensors, dev)
    if hasattr(loaded, "bridge_modules"):
        loaded.bridge_modules = bridge_modules
    if hasattr(loaded, "sidecar_tensors") and sidecar_tensors is None:
        loaded.sidecar_tensors = None

    T = cfg.num_passes
    cs, ce = cfg.core_start, cfg.core_end
    mixer_set = frozenset(cfg.mixer_layers)
    omega = float(cfg.loop_cd_omega)
    sched = _virtual_schedule(cfg)

    R_hc = cfg.hc_lowrank
    sites: list[Site] = []
    for idx, (virt_li, phys_li, pass_idx, stage) in enumerate(sched):
        pre_ops: list[Op] = []
        if virt_li == 0:
            pre_ops.append(P.image_rows())
        if cfg.has_ple(phys_li) and pass_idx == 0:
            pre_ops.append(P.ple_virtual(virt_li, phys_li))

        attn_hc = f"layers.{phys_li}.attn_hyper_connection."
        mlp_hc = f"layers.{phys_li}.mlp_hyper_connection."

        loop_action: LoopAction | None = None
        if T > 1:
            if stage == "prelude" and phys_li == cs - 1:
                loop_action = LoopAction(save_anchor=True, pass_idx=0, phys_layer=phys_li)
            elif stage == "core":
                is_mixer = phys_li in mixer_set
                is_exit = (phys_li == ce - 1)
                if pass_idx == 0:
                    if is_mixer or is_exit:
                        loop_action = LoopAction(
                            save_tap_layer=phys_li if is_mixer else None,
                            save_exit=is_exit,
                            workspace_entry=workspace_entries[0] if is_exit else None,
                            pass_idx=0,
                            phys_layer=phys_li,
                        )
                else:
                    is_last_pass = (pass_idx == T - 1)
                    if is_mixer or is_exit:
                        loop_action = LoopAction(
                            mixer_layer=phys_li if is_mixer else None,
                            mixer=cross_pass_mixers[pass_idx - 1][phys_li] if is_mixer else None,
                            save_tap_layer=(phys_li if (is_mixer and not is_last_pass) else None),
                            clear_tap_layer=(phys_li if (is_mixer and is_last_pass) else None),
                            save_exit=(is_exit and not is_last_pass),
                            workspace_entry=(workspace_entries[pass_idx] if (is_exit and not is_last_pass) else None),
                            loop_cd_omega_buf=(omega_buf if (is_exit and is_last_pass and omega != 0.0) else None),
                            loop_cd_omega=(omega if (is_exit and is_last_pass) else 0.0),
                            clear_lbuf=(is_exit and is_last_pass),
                            pass_idx=pass_idx,
                            phys_layer=phys_li,
                        )

        mutates_h = (loop_action is not None) and loop_action.mutates_h
        if mutates_h:
            next_layer_norm = None
        elif idx + 1 < len(sched):
            _, next_phys, next_pass, _ = sched[idx + 1]
            next_has_ple = cfg.has_ple(next_phys) and next_pass == 0
            next_layer_norm = None if next_has_ple else P.W[f"layers.{next_phys}.attn_hyper_connection.hc_norm.weight"]
        else:
            next_layer_norm = P.W["hyper_connection_mixer.hc_norm.weight"]

        attn_op = P.qsa_virtual(virt_li, phys_li) if cfg.is_full(phys_li) else P.gdn_virtual(virt_li, phys_li)
        want_fp8_attn = (P.dense_fmt == "fp8")
        want_nv4_moe = isinstance(P.experts[phys_li], NVFP4MoEBank)

        sites.append(Site(
            attn_op,
            pre=tuple(pre_ops),
            open=P.hc_open(attn_hc, prequant_fp8=want_fp8_attn),
            close={"rank": R_hc, "next_norm": P.W[mlp_hc + "hc_norm.weight"]},
        ))
        mlp_close = {"rank": R_hc, "next_norm": next_layer_norm}
        if loop_action is not None:
            mlp_close["loop_action"] = loop_action
        sites.append(Site(
            P.moe_virtual(virt_li, phys_li),
            open=P.hc_open(mlp_hc, prequant_fp8=want_fp8_attn, prequant_nv4=want_nv4_moe),
            close=mlp_close,
        ))

    head_op = P.head()
    end_fp8 = isinstance(head_op.w, Q4D._FP8PCWeight)
    end_nv4 = isinstance(head_op.w, N.NVFP4LinearWeight)
    return Model(
        embed=P.embed(),
        residual=P.residual(save_anchor_on_begin=(cs == 0 and T > 1), bridge_modules=bridge_modules),
        sites=sites,
        end=P.hc_open("hyper_connection_mixer.", prequant_fp8=end_fp8, prequant_nv4=end_nv4),
        head=head_op,
        pick=Pick(),
        vocab=cfg.vocab_size,
        hidden=cfg.hidden_size,
        dtype=dtype,
        block_rows=BLOCK_ROWS,
        chunk_rows=CHUNK_ROWS,
    )


# ------------------------------------------------------------------ Serving, CostModel & Manifest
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
    "engine/models/loop4hc_qwen4_moe/arch.py",
    "engine/models/loop4hc_qwen4_moe/bridge.py",
    "engine/models/loop4hc_qwen4_moe/config.py",
    "engine/models/loop4hc_qwen4_moe/describe.py",
    "engine/models/loop4hc_qwen4_moe/knobs.py",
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
    return Manifest(arch="loop4hc_qwen4_moe", modules=MODULES)


def _head_hook(srv):
    from engine.methods.mtp_drafter import NoHead
    return None, NoHead()


def _profile_of(path: str) -> str:
    low = os.path.basename(os.path.abspath(path)).lower()
    ver = "v31" if ("v31" in low or "v3.1" in low) else "v30"
    if "nvfp4" in low:
        return f"loop4hc-{ver}-qwen4-35b-a3b-nvfp4"
    if "fp8" in low:
        return f"loop4hc-{ver}-qwen4-35b-a3b-fp8"
    return f"loop4hc-{ver}-qwen4-35b-a3b-{low}"


def _cost_model(srv) -> CostModel:
    """State and workspace pricing over all unrolled virtual layers (54 GDN + 18 QSA at T=3)."""
    sec = sum(t.numel() * t.element_size() for t in srv.st.sections().values())
    row = sum(t.numel() // t.shape[ax] * t.element_size() for _, t, ax in srv.st.views())
    g = srv._ws_geometry()
    cap = max(g["cap"], WS_CAP_BASE + _LBUF_WORKSPACE_BYTES)

    def _ws_rows(n_ctx: int, rows: int, line: bool = True) -> int:
        base = srv._workspace_rows(n_ctx, rows, line=line)
        t = min(max(1, int(rows)), g["chunk_rows"])
        extra = int(_LBUF_WORKSPACE_BYTES * (t / max(1, g["chunk_rows"])))
        return min(base + extra, cap)

    return CostModel(
        section_bytes=sec,
        view_bytes_per_token=row,
        parts={"recurrent": sec, "conv": 0},
        prefill_tok_s=PREFILL_TOK_S_EST,
        workspace_floor=WS_LINE_FLOOR + _LBUF_WORKSPACE_BYTES,
        workspace_per_token=g["line_row"],
        workspace_cap=cap,
        workspace_rows=_ws_rows,
    )


FAMILY = build.Family(
    label="Loop4-HC Qwen4-35B-A3B",
    model_id="loop4hc-qwen4-35b-a3b",
    caps=CAPS,
    manifest=manifest,
    load=load,
    describe=describe,
    profile_of=_profile_of,
    prefill_tok_s=PREFILL_TOK_S_EST,
    graphs=lambda: _S.get("QWEN4_GRAPHS", "1") == "1",
    head=_head_hook,
    vision=Q4D._vision_hook,
    tokenizer=_qwen4_load_tokenizer,
    cost=_cost_model,
    weights_info={
        "format": "nvfp4+fp8-ple+fp8-dense+fp32-loop4hc-sidecar",
        "kv_cache": "bf16 (18 QSA 16Q/2KV D=256 virtual layers + 54 GDN states at T=3)",
    },
)


def serve(a, ctx):
    out = build.serve(a, ctx, FAMILY)
    eng = out.get("engine")
    rt = getattr(eng, "fn", None)
    loaded = getattr(eng, "loaded", None)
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
        rt._joint_gc = rt.joint_graphs = GraphCache(GraphSet(), warmups=0, max_graphs=64)
        rt._joint_gc.add_on_drop(Q4D.reset_multi_pools)
        rt._joint_prefill = False
        rt._short_prompt_graphs = True
        rt._joint_policy = {
            "max_rows": BLOCK_ROWS,
            "shares": {2: 8, 3: 8, 4: 8, 5: 6, 6: 5, 7: 4, 8: 4},
        }
        rt._precapture_fn = Q4D._qwen4_precapture
    return out
