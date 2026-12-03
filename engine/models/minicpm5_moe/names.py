"""MiniCPM5-MoE checkpoint loader & tensor canonicalizer (BF16 / NVFP4 compressed-tensors & ModelOpt / on-the-fly MXFP8 & NVFP4)."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import torch

from engine.methods.formats.mxfp8 import MXFP8MoEBank
from engine.methods.formats.nvfp4 import NVFP4MoEBank, dequant_nvfp4_block16
from engine.models.minicpm5_moe.config import MiniCPM5MoeConfig, load_minicpm5_config
from engine.settings import SETTINGS as _S

PREFIX = "model."


def canonical(key: str) -> str | None:
    """Strip `model.` prefix from Hugging Face MiniCPM5-MoE tensor keys."""
    if key.startswith(("model.visual.", "visual.", "vision_tower.", "audio.", "model.audio.")):
        return None
    if key.startswith(PREFIX):
        return key[len(PREFIX):]
    return key


@dataclass
class PlainExperts:
    """3D BF16/FP32 routed expert bank: `w13 [E, 2I, H]` (gate rows first, then up), `w2 [E, H, I]`."""
    w13: torch.Tensor
    w2: torch.Tensor
    E: int
    clamp: tuple[float, float] | None = None
    interleaved: bool = False


@dataclass
class NVFP4LinearWeight:
    """Block-16 NVFP4 2D linear weight (`[N, K//2]` uint8 + `[N, K//16]` e4m3fn + `[N]` fp32 row outer scale)."""
    w_q: torch.Tensor
    w_sf: torch.Tensor
    w_rs: torch.Tensor
    w_bf16: torch.Tensor | None = None
    _fi_nv4: object = field(default=None, repr=False)

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.w_q.shape[0]), int(self.w_q.shape[1]) * 2)

    @property
    def N(self) -> int:
        return int(self.w_q.shape[0])

    @property
    def K(self) -> int:
        return int(self.w_q.shape[1]) * 2

    @property
    def device(self):
        return self.w_q.device

    @property
    def dtype(self):
        return self.w_q.dtype

    def numel(self) -> int:
        return int(self.w_q.numel())

    def element_size(self) -> int:
        return 1

    def dequant(self, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        if self.w_bf16 is not None and self.w_bf16.dtype == dtype:
            return self.w_bf16
        return dequant_nvfp4_block16(
            self.w_q, self.w_sf.view(torch.float8_e4m3fn), self.w_rs[:, None], out_dtype=dtype
        )

    def ensure_fi_nv4(self):
        if self._fi_nv4 is not None:
            return self._fi_nv4
        import flashinfer
        N, K = self.N, self.K
        Np = ((N + 127) // 128) * 128
        # Materialize BF16 once only if needed for FlashInfer chunk prefill padding / unified global scale.
        wp = self.dequant(torch.bfloat16)
        if Np != N:
            pad = torch.zeros((Np, K), dtype=torch.bfloat16, device=self.device)
            pad[:N].copy_(wp)
            wp = pad
        else:
            wp = wp.contiguous()
        amax = wp.abs().amax().float().clamp(min=1e-12)
        gs_b = (2688.0 / amax).reshape(1).contiguous()
        inv_gs_b = (1.0 / gs_b).contiguous()
        wb, wsf = flashinfer.fp4_quantize(wp, gs_b, sf_vec_size=16, is_sf_swizzled_layout=True)
        bkd = "cutlass" if (N <= 2560 and K >= 3072) else "b12x"
        self._fi_nv4 = (wb.t(), wsf.t(), inv_gs_b, Np, bkd)
        return self._fi_nv4


@dataclass
class LoadedMiniCPM5:
    W: dict
    experts: dict
    idx: object = None
    notes: str = "bf16"


def _pop_nvfp4_linear(W: dict, base: str) -> NVFP4LinearWeight | None:
    """Pop either compressed-tensors (`weight_packed`/`weight_scale`/`weight_global_scale`) or ModelOpt NVFP4 linear."""
    if f"{base}.weight_packed" in W:
        q = W.pop(f"{base}.weight_packed").view(torch.uint8).contiguous()
        sf = W.pop(f"{base}.weight_scale").view(torch.uint8).contiguous()
        gs = W.pop(f"{base}.weight_global_scale").float().reshape(-1)
        W.pop(f"{base}.input_global_scale", None)
        outer = (1.0 / gs.clamp(min=1e-12))
        N = int(q.shape[0])
        rs = outer.expand(N).contiguous() if outer.numel() == 1 else outer.contiguous()
        return NVFP4LinearWeight(w_q=q, w_sf=sf, w_rs=rs)
    if f"{base}.weight_scale_2" in W and f"{base}.weight" in W and W[f"{base}.weight"].dtype == torch.uint8:
        q = W.pop(f"{base}.weight").view(torch.uint8).contiguous()
        sf = W.pop(f"{base}.weight_scale").view(torch.uint8).contiguous()
        s2 = W.pop(f"{base}.weight_scale_2").float().reshape(-1)
        W.pop(f"{base}.input_scale", None)
        N = int(q.shape[0])
        rs = s2.expand(N).contiguous() if s2.numel() == 1 else s2.contiguous()
        return NVFP4LinearWeight(w_q=q, w_sf=sf, w_rs=rs)
    return None


def _concat_nvfp4(a: NVFP4LinearWeight, b: NVFP4LinearWeight) -> NVFP4LinearWeight:
    return NVFP4LinearWeight(
        w_q=torch.cat((a.w_q, b.w_q), dim=0).contiguous(),
        w_sf=torch.cat((a.w_sf, b.w_sf), dim=0).contiguous(),
        w_rs=torch.cat((a.w_rs, b.w_rs), dim=0).contiguous(),
    )


def _deinterleave_q_proj(cfg: MiniCPM5MoeConfig, W: dict, li: int) -> None:
    """Split MiniCPM5's interleaved `q_proj` `[Hq*2*D, H]` into `q` `[Hq*D, H]` and `q_gate` `[Hq*D, H]`, then fuse `qkv`."""
    sa = f"layers.{li}.self_attn."
    Hq, D = cfg.num_attention_heads, cfg.head_dim
    qk = sa + "q_proj.weight"
    if qk in W and torch.is_tensor(W[qk]):
        qw_full = W.pop(qk)
        if qw_full.shape[0] != Hq * 2 * D:
            raise ValueError(f"{qk}: expected {Hq * 2 * D} rows (interleaved q|g), got {tuple(qw_full.shape)}")
        qg = qw_full.view(Hq, 2, D, qw_full.shape[1])
        q_w = qg[:, 0].reshape(Hq * D, qw_full.shape[1])
        g_w = qg[:, 1].reshape(Hq * D, qw_full.shape[1])
        W[sa + "q_gate.weight"] = g_w.contiguous()
        kw = W.pop(sa + "k_proj.weight")
        vw = W.pop(sa + "v_proj.weight")
        W[sa + "qkv.weight"] = torch.cat((q_w, kw, vw), dim=0).contiguous()
        return
    # Also support NVFP4-quantized q_proj if a checkpoint ever quantizes attention.
    q_nv = _pop_nvfp4_linear(W, sa + "q_proj")
    if q_nv is not None:
        if q_nv.N != Hq * 2 * D:
            raise ValueError(f"{sa}q_proj: expected {Hq * 2 * D} rows, got {q_nv.N}")
        k_half = q_nv.w_q.shape[1]
        k_sf = q_nv.w_sf.shape[1]
        qv = q_nv.w_q.view(Hq, 2, D, k_half)
        sfv = q_nv.w_sf.view(Hq, 2, D, k_sf)
        rsv = q_nv.w_rs.view(Hq, 2, D)
        q_only = NVFP4LinearWeight(
            qv[:, 0].reshape(Hq * D, k_half).contiguous(),
            sfv[:, 0].reshape(Hq * D, k_sf).contiguous(),
            rsv[:, 0].reshape(Hq * D).contiguous(),
        )
        g_only = NVFP4LinearWeight(
            qv[:, 1].reshape(Hq * D, k_half).contiguous(),
            sfv[:, 1].reshape(Hq * D, k_sf).contiguous(),
            rsv[:, 1].reshape(Hq * D).contiguous(),
        )
        W[sa + "q_gate.weight"] = g_only
        k_nv = _pop_nvfp4_linear(W, sa + "k_proj")
        v_nv = _pop_nvfp4_linear(W, sa + "v_proj")
        if k_nv is not None and v_nv is not None:
            W[sa + "qkv.weight"] = _concat_nvfp4(_concat_nvfp4(q_only, k_nv), v_nv)
        else:
            W[sa + "q_proj.weight"] = q_only


def _fuse_dense_mlp(W: dict, prefix: str) -> None:
    """Fuse `gate_proj` + `up_proj` into `gate_up` and wrap any NVFP4 dense projections."""
    g_nv = _pop_nvfp4_linear(W, prefix + "gate_proj")
    u_nv = _pop_nvfp4_linear(W, prefix + "up_proj")
    d_nv = _pop_nvfp4_linear(W, prefix + "down_proj")
    if g_nv is not None and u_nv is not None:
        W[prefix + "gate_up.weight"] = _concat_nvfp4(g_nv, u_nv)
    elif g_nv is not None:
        W[prefix + "gate_proj.weight"] = g_nv
    elif u_nv is not None:
        W[prefix + "up_proj.weight"] = u_nv
    elif (prefix + "gate_proj.weight") in W and (prefix + "up_proj.weight") in W:
        gw = W.pop(prefix + "gate_proj.weight")
        uw = W.pop(prefix + "up_proj.weight")
        W[prefix + "gate_up.weight"] = torch.cat((gw, uw), dim=0).contiguous()
    if d_nv is not None:
        W[prefix + "down_proj.weight"] = d_nv


def _quant_mxfp8_block32(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-wise [1, 32] block MXFP8 (e4m3fn + ue8m0 exponent scales) quantization for a 2D or 3D weight."""
    orig_shape = w.shape
    K = orig_shape[-1]
    assert K % 32 == 0, f"MXFP8 requires K % 32 == 0, got {K}"
    wf = w.float().view(*orig_shape[:-1], K // 32, 32)
    amax = wf.abs().amax(dim=-1).clamp(min=1e-30)
    # Choose power-of-2 scale `2**exp` >= amax / 448 so no values overflow e4m3fn.
    exp = torch.ceil(torch.log2(amax / 448.0)).clamp(min=-127.0, max=127.0).to(torch.int32)
    scale = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)
    q = (wf / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(*orig_shape).contiguous()
    u8_exp = (exp + 127).to(torch.uint8).contiguous()
    return q, u8_exp


def _quant_nvfp4_expert_tensor(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `[E, N, K]` BF16 expert weights to NVFP4 (`[E, N, K//2]` uint8, `[E, N, K//16]` e4m3fn, `[E]` fp32 outer)."""
    E, N, K = w.shape
    assert K % 16 == 0, f"NVFP4 requires K % 16 == 0, got {K}"
    # Process in slices of 32 experts so peak temporary fp32 buffer stays < 256 MB even on 160-expert layers.
    qs, sfs, s2s = [], [], []
    step = 32
    for e0 in range(0, E, step):
        e1 = min(E, e0 + step)
        ec = e1 - e0
        wf = w[e0:e1].float().view(ec, N, K // 16, 16)
        amax = wf.abs().amax(dim=(1, 2, 3)).clamp(min=1e-12)
        s2 = amax / (448.0 * 6.0)  # [ec]
        gmax = wf.abs().amax(dim=-1).clamp(min=1e-12)  # [ec, N, K//16]
        ms = (gmax / (6.0 * s2[:, None, None])).clamp(min=1e-6, max=448.0).to(torch.float8_e4m3fn)
        eff = ms.float() * s2[:, None, None]
        scaled = (wf / eff.unsqueeze(-1)).clamp(-6.0, 6.0).reshape(ec * N, K // 16, 16)
        q_chunk = _encode_e2m1_packed(scaled).view(ec, N, K // 2)
        qs.append(q_chunk)
        sfs.append(ms)
        s2s.append(s2)
    return torch.cat(qs, dim=0).contiguous(), torch.cat(sfs, dim=0).contiguous(), torch.cat(s2s, dim=0).contiguous()


_E2M1_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def _encode_e2m1_packed(x: torch.Tensor) -> torch.Tensor:
    """Encode fp32 `[N, K//16, 16]` in `[-6, 6]` to packed uint8 `[N, K//2]` (even in low nibble, odd in high)."""
    N, ng, _ = x.shape
    flat = x.reshape(N, ng * 16)
    sign = (flat < 0).to(torch.uint8) << 3
    ax = flat.abs()
    grid = _E2M1_POS.to(device=x.device)
    # Midpoints between consecutive E2M1 magnitudes: [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
    mids = 0.5 * (grid[:-1] + grid[1:])
    mag = torch.bucketize(ax, mids).to(torch.uint8)
    nib = (sign | mag).view(N, (ng * 16) // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def _pack_nvfp4_experts_layer(W: dict, li: int, E: int) -> NVFP4MoEBank | None:
    """Detect and stack native NVFP4 routed experts (`compressed-tensors` or ModelOpt) into interleaved `NVFP4MoEBank`."""
    p = f"layers.{li}.mlp.experts."
    is_ct = f"{p}0.gate_proj.weight_packed" in W
    is_mo = (not is_ct) and (f"{p}0.gate_proj.weight_scale_2" in W)
    if not (is_ct or is_mo):
        return None

    w13_q_list, w13_sf_list, w13_s2_list = [], [], []
    w2_q_list, w2_sf_list, w2_s2_list = [], [], []
    for e in range(E):
        ep = f"{p}{e}."
        g = _pop_nvfp4_linear(W, ep + "gate_proj")
        u = _pop_nvfp4_linear(W, ep + "up_proj")
        d = _pop_nvfp4_linear(W, ep + "down_proj")
        assert g is not None and u is not None and d is not None, f"incomplete NVFP4 expert {ep}"
        # Harmonize gate & up outer scales into one per-expert outer scale so `NVFP4MoEBank` carries a single `w13_scale_2[e]`.
        sg = g.w_rs[0].float()
        su = u.w_rs[0].float()
        s13 = torch.maximum(sg, su).clamp(min=1e-12)
        g_sf = g.w_sf.view(torch.float8_e4m3fn)
        u_sf = u.w_sf.view(torch.float8_e4m3fn)
        if not torch.equal(sg, s13):
            g_sf = (g_sf.float() * (sg / s13)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        if not torch.equal(su, s13):
            u_sf = (u_sf.float() * (su / s13)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        # Interleave rows `[g_0, u_0, g_1, u_1, ...]` to satisfy `sm121_mma.cu:8657` (`use_fast = interleaved && ...`).
        I_ex = g.w_q.shape[0]
        w13_q = torch.stack((g.w_q, u.w_q), dim=1).reshape(2 * I_ex, g.w_q.shape[1])
        w13_sf = torch.stack((g_sf, u_sf), dim=1).reshape(2 * I_ex, g_sf.shape[1])
        w13_q_list.append(w13_q)
        w13_sf_list.append(w13_sf)
        w13_s2_list.append(s13)
        w2_q_list.append(d.w_q)
        w2_sf_list.append(d.w_sf.view(torch.float8_e4m3fn))
        w2_s2_list.append(d.w_rs[0].float())

    return NVFP4MoEBank(
        w13=torch.stack(w13_q_list, dim=0).contiguous(),
        w13_scale=torch.stack(w13_sf_list, dim=0).contiguous(),
        w13_scale_2=torch.stack(w13_s2_list, dim=0).contiguous(),
        w2=torch.stack(w2_q_list, dim=0).contiguous(),
        w2_scale=torch.stack(w2_sf_list, dim=0).contiguous(),
        w2_scale_2=torch.stack(w2_s2_list, dim=0).contiguous(),
        E=E,
        clamp=None,
        interleaved=True,
    )


def _pack_one_layer(cfg: MiniCPM5MoeConfig, W: dict, experts: dict, kinds: set[str], li: int, experts_fmt: str) -> None:
    E = cfg.n_routed_experts
    _deinterleave_q_proj(cfg, W, li)
    o_nv = _pop_nvfp4_linear(W, f"layers.{li}.self_attn.o_proj")
    if o_nv is not None:
        W[f"layers.{li}.self_attn.o_proj.weight"] = o_nv

    if cfg.is_dense(li):
        _fuse_dense_mlp(W, f"layers.{li}.mlp.")
        return

    gk = f"layers.{li}.mlp.gate.weight"
    bk = f"layers.{li}.mlp.gate.e_score_correction_bias"
    if gk in W and W[gk].dtype != torch.float32:
        W[gk] = W[gk].float().contiguous()
    if bk in W and W[bk].dtype != torch.float32:
        W[bk] = W[bk].float().contiguous()

    if cfg.n_shared_experts > 0:
        _fuse_dense_mlp(W, f"layers.{li}.mlp.shared_experts.")

    nv_bank = _pack_nvfp4_experts_layer(W, li, E)
    if nv_bank is not None:
        experts[li] = nv_bank
        kinds.add("nvfp4")
        return

    p = f"layers.{li}.mlp.experts."
    if f"{p}0.gate_proj.weight" not in W:
        raise KeyError(f"missing routed experts for layer {li} (expected {p}0.gate_proj.weight)")

    if experts_fmt == "nvfp4":
        w13_rows = [
            torch.stack((W.pop(f"{p}{e}.gate_proj.weight"), W.pop(f"{p}{e}.up_proj.weight")), dim=1)
            .reshape(-1, cfg.hidden_size)
            for e in range(E)
        ]
        w13_plain = torch.stack(w13_rows, dim=0)
        del w13_rows
        w2_plain = torch.stack([W.pop(f"{p}{e}.down_proj.weight") for e in range(E)], dim=0)
        w13_q, w13_sf, w13_s2 = _quant_nvfp4_expert_tensor(w13_plain)
        w2_q, w2_sf, w2_s2 = _quant_nvfp4_expert_tensor(w2_plain)
        del w13_plain, w2_plain
        experts[li] = NVFP4MoEBank(
            w13=w13_q, w13_scale=w13_sf, w13_scale_2=w13_s2,
            w2=w2_q, w2_scale=w2_sf, w2_scale_2=w2_s2,
            E=E, clamp=None, interleaved=True,
        )
        kinds.add("nvfp4-otf")
    elif experts_fmt == "mxfp8":
        w13_plain = torch.stack(
            [torch.cat((W.pop(f"{p}{e}.gate_proj.weight"), W.pop(f"{p}{e}.up_proj.weight")), dim=0) for e in range(E)],
            dim=0,
        )
        w2_plain = torch.stack([W.pop(f"{p}{e}.down_proj.weight") for e in range(E)], dim=0)
        w13_q, w13_sf = _quant_mxfp8_block32(w13_plain)
        w2_q, w2_sf = _quant_mxfp8_block32(w2_plain)
        del w13_plain, w2_plain
        experts[li] = MXFP8MoEBank(
            w13=w13_q, w13_scale=w13_sf,
            w2=w2_q, w2_scale=w2_sf,
            E=E, clamp=None, interleaved=False,
        )
        kinds.add("mxfp8-otf")
    else:
        w13_plain = torch.stack(
            [torch.cat((W.pop(f"{p}{e}.gate_proj.weight"), W.pop(f"{p}{e}.up_proj.weight")), dim=0) for e in range(E)],
            dim=0,
        ).contiguous()
        w2_plain = torch.stack([W.pop(f"{p}{e}.down_proj.weight") for e in range(E)], dim=0).contiguous()
        experts[li] = PlainExperts(w13=w13_plain, w2=w2_plain, E=E, clamp=None, interleaved=False)
        kinds.add(str(w13_plain.dtype).replace("torch.", ""))


def _pack_all(cfg: MiniCPM5MoeConfig, raw_W: dict, experts_fmt: str = "auto") -> tuple[dict, dict, str]:
    W = dict(raw_W)
    experts: dict[int, object] = {}
    kinds: set[str] = set()
    for li in range(cfg.num_hidden_layers):
        _pack_one_layer(cfg, W, experts, kinds, li, experts_fmt)

    lm_nv = _pop_nvfp4_linear(W, "lm_head")
    if lm_nv is not None:
        W["lm_head.weight"] = lm_nv

    return W, experts, "+".join(sorted(kinds)) or "bf16"


def host_loaded(cfg: MiniCPM5MoeConfig, tensors: dict, dtype: torch.dtype | None = None,
                experts_fmt: str = "auto") -> LoadedMiniCPM5:
    """Wrap raw state_dict tensors (HF or canonical keys) into `LoadedMiniCPM5`."""
    canon: dict = {}
    for k, v in tensors.items():
        ck = canonical(k)
        if ck is None:
            continue
        if (
            dtype is not None
            and torch.is_tensor(v)
            and torch.is_floating_point(v)
            and v.dtype not in (torch.float8_e4m3fn, torch.float8_e8m0fnu)
            and not ck.endswith(("mlp.gate.weight", "mlp.gate.e_score_correction_bias",
                                 "weight_scale", "weight_scale_2", "weight_global_scale", "input_global_scale"))
        ):
            canon[ck] = v.to(dtype)
        else:
            canon[ck] = v
    W, experts, notes = _pack_all(cfg, canon, experts_fmt=experts_fmt)
    canon.clear()
    return LoadedMiniCPM5(W=W, experts=experts, idx=None, notes=notes)


def load(path: str, device: str = "cpu", log=print) -> tuple[MiniCPM5MoeConfig, LoadedMiniCPM5, dict]:
    """Load MiniCPM5-MoE safetensors shards onto `device`, streaming per-layer to bound peak VRAM."""
    from safetensors import safe_open
    t0 = time.perf_counter()
    cfg = load_minicpm5_config(path)
    snap = cfg.path
    experts_fmt = (_S.get("MINICPM5_EXPERTS_FMT", "auto") or "auto").strip().lower()
    ip = os.path.join(snap, "model.safetensors.index.json")
    if os.path.isfile(ip):
        with open(ip, encoding="utf-8") as f:
            wm = json.load(f)["weight_map"]
        shards = sorted(set(wm.values()))
        # Group keys by layer so each layer is quantized and its raw BF16 experts freed before reading the next.
        layer_keys: dict[int, list[tuple[str, str]]] = {i: [] for i in range(cfg.num_hidden_layers)}
        other_keys: list[tuple[str, str]] = []
        for k, sh in wm.items():
            ck = canonical(k)
            if ck is None:
                continue
            if ck.startswith("layers."):
                li = int(ck.split(".", 2)[1])
                if 0 <= li < cfg.num_hidden_layers:
                    layer_keys[li].append((k, sh))
            else:
                other_keys.append((k, sh))
        handles = {sh: safe_open(os.path.join(snap, sh), framework="pt", device=str(device)) for sh in shards}
        try:
            W: dict = {}
            experts: dict[int, object] = {}
            kinds: set[str] = set()
            for k, sh in other_keys:
                W[canonical(k)] = handles[sh].get_tensor(k)
            for li in range(cfg.num_hidden_layers):
                for k, sh in layer_keys[li]:
                    W[canonical(k)] = handles[sh].get_tensor(k)
                _pack_one_layer(cfg, W, experts, kinds, li, experts_fmt)
            lm_nv = _pop_nvfp4_linear(W, "lm_head")
            if lm_nv is not None:
                W["lm_head.weight"] = lm_nv
        finally:
            handles.clear()
        loaded = LoadedMiniCPM5(W=W, experts=experts, idx=None, notes="+".join(sorted(kinds)) or "bf16")
    else:
        shards = ["model.safetensors"]
        raw: dict = {}
        with safe_open(os.path.join(snap, shards[0]), framework="pt", device=str(device)) as f:
            for k in f.keys():
                if canonical(k) is not None:
                    raw[k] = f.get_tensor(k)
        loaded = host_loaded(cfg, raw, experts_fmt=experts_fmt)
        raw.clear()
    dt = time.perf_counter() - t0
    if log:
        log(f"[load] MiniCPM5-MoE ({loaded.notes}): {len(shards)} shards in {dt:.2f}s")
    return cfg, loaded, {"total_s": round(dt, 3), "notes": loaded.notes}
