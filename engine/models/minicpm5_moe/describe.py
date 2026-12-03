"""MiniCPM5-MoE (`minicpm5_moe`) model description on TandemEngine ops/passes/serving.

Pure declarative model description (`engine/methods/serving/serving:Serving` / `JointServing` — no bespoke
`engine.py` or separate reference file):
  - `embed_tokens` -> 28 layers of (`AttnGQA` gated 32Q/2KV D=128 no QK-norm + `DenseMLP` L0 / `MoE` L1..27
    with FP32 DeepSeek-V3 sigmoid+bias top-16/160 router, routed experts, and 1 shared SwiGLU expert)
    -> `norm` -> `lm_head` -> `Pick`.
  - On SM121a CUDA (`sm_121a`):
    * NVFP4 routed experts (`interleaved=True`) run `nvfp4_moe_sm121_decode` (`nvfp4_fc1_reg_v3_kernel`,
      row-invariant `M=1 == M=2..64`) and `nvfp4_moe_sm121_prefill` (FlashInfer CUTLASS TMA group GEMM).
    * MXFP8 routed experts run `mxfp8_moe_sm121_decode` / `mxfp8_moe_sm121_prefill`.
    * Dense projections (`qkv`, `q_gate`, `o`, `lm_head`, L0 & shared MLP) support BF16, load-time FP8
      (`fp8_mma_linear_rows_cuda`, 245+ GB/s), or NVFP4 (`nvfp4_linear_mma_rows_cuda` + FlashInfer FP4).
    * Optional DSpark drafter (`MINICPM5_DSPARK_CKPT`) attaches graph-safe ring `Tap(layer_id, device_buf=True)`
      at `target_layer_ids = [1, 7, 13, 19, 25]`.
"""

from __future__ import annotations

import os
import types

import torch
import torch.nn.functional as F

from engine.methods.formats.base import Format, Product
from engine.methods.formats.bf16 import Plain
from engine.methods.formats.mxfp8 import MXFP8MoEBank
from engine.methods.formats.nvfp4 import NVFP4MoEBank
from engine.methods.manifest import Manifest
from engine.methods.ops.attn_gqa import AttnGQA
from engine.methods.ops.base import Op, Props, Step, check_regime, composite
from engine.methods.ops.embed import Embed
from engine.methods.ops.head import Head
from engine.methods.ops.linear import Linear
from engine.methods.ops.mlp_dense import DenseMLP
from engine.methods.ops.pick import Pick
from engine.methods.ops.residual_add import ResidualAdd
from engine.methods.ops.route_topk import RouteTopK
from engine.methods.ops.tap import Tap
from engine.methods.passes.plan import Model, Site
from engine.methods.serving import build
from engine.models.adapter import Capabilities
from engine.models.minicpm5_moe import knobs as _knobs  # noqa: F401
from engine.models.minicpm5_moe import names as N
from engine.models.minicpm5_moe.config import MiniCPM5MoeConfig
from engine.settings import SETTINGS as _S
from tools import k_rope_prep as KR

BLOCK_ROWS = 64
CHUNK_ROWS = 4096

_R = Props(True, "R", True)
_G = Props(False, "G", False)


# ------------------------------------------------------------------ dense linear helpers & formats
def host_rows(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False) -> torch.Tensor:
    """Row-wise linear projection on CPU so decode and verify rows are bitwise identical."""
    dt = torch.float32 if f32 else x.dtype
    if x.shape[0] == 0:
        y = torch.empty((0, w.shape[0]), dtype=dt, device=x.device)
    elif x.shape[0] == 1:
        y = F.linear(x.float(), w.float()) if f32 else F.linear(x, w if w.dtype == x.dtype else w.to(x.dtype))
    else:
        if f32:
            wf = w.float()
            y = torch.cat([F.linear(x[i:i + 1].float(), wf) for i in range(x.shape[0])], dim=0)
        else:
            wc = w if w.dtype == x.dtype else w.to(x.dtype)
            y = torch.cat([F.linear(x[i:i + 1], wc) for i in range(x.shape[0])], dim=0)
    if f32 and y.dtype != torch.float32:
        y = y.float()
    return y if out is None else out.copy_(y)


def dev_rows(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False) -> torch.Tensor:
    """Row-invariant CUDA linear for `M <= BLOCK_ROWS` so `M=1 == M=2..64` bitwise."""
    xc = x.contiguous()
    if xc.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and (xc.shape[1] & 7) == 0:
        from tools.k_nvfp4_moe import bf16_linear_rows_cuda
        return bf16_linear_rows_cuda(xc, w, out=out, f32=f32)
    if xc.shape[0] <= 1:
        y = F.linear(xc.float(), w.float()) if f32 else F.linear(xc, w if w.dtype == xc.dtype else w.to(xc.dtype))
    else:
        if f32:
            wf = w.float()
            y = torch.cat([F.linear(xc[i:i + 1].float(), wf) for i in range(xc.shape[0])], dim=0)
        else:
            wc = w if w.dtype == xc.dtype else w.to(xc.dtype)
            y = torch.cat([F.linear(xc[i:i + 1], wc) for i in range(xc.shape[0])], dim=0)
    return y if out is None else out.copy_(y)


class _FP8PCWeight:
    """Per-output-channel static FP8 E4M3 weight for SM121a MMA decode (`M <= 64`) + `_scaled_mm` FP8 chunk GEMM."""

    __slots__ = ("N", "K", "w_u8", "w_fp8_t", "scale", "scale_t", "dtype", "device")

    def __init__(self, w_fp8: torch.Tensor, scale: torch.Tensor):
        self.N = int(w_fp8.shape[0])
        self.K = int(w_fp8.shape[1])
        self.w_u8 = w_fp8.view(torch.uint8)
        self.w_fp8_t = w_fp8.t()
        self.scale = scale.view(-1).contiguous()
        self.scale_t = scale.view(1, -1).contiguous()
        self.dtype = torch.float8_e4m3fn
        self.device = w_fp8.device

    @classmethod
    def from_bf16(cls, w: torch.Tensor) -> "_FP8PCWeight":
        wf = w.float()
        sc = (wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 448.0).contiguous()
        q = (wf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        return cls(q, sc)

    def dequant(self, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return (self.w_u8.view(torch.float8_e4m3fn).float() * self.scale[:, None]).to(dtype)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.N, self.K)

    def numel(self) -> int:
        return int(self.w_u8.numel())

    def element_size(self) -> int:
        return 1


class FP32RouterFormat(Format):
    """Exact fp32 router linear (`x.float() @ w.float().T`), row-invariant on CUDA for decode/verify and cuBLAS fp32 on chunks."""

    name = "fp32_router"

    def handles(self, w) -> bool:
        return torch.is_tensor(w) and w.dtype == torch.float32

    def bind(self, w: torch.Tensor, regime: str, device=None, rows: int | None = None) -> Product:
        check_regime(regime)
        chunk = (regime == "chunk")
        wf = w.contiguous()

        def prod(x: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False) -> torch.Tensor:
            M = int(x.shape[0])
            if M == 0:
                y = torch.empty((0, wf.shape[0]), dtype=torch.float32, device=x.device)
                return y if out is None else out.copy_(y)
            if not chunk or M <= BLOCK_ROWS:
                return KR.fp32_linear_rows(x, wf, out=out)
            y = F.linear(x.float(), wf)
            return y if out is None else out.copy_(y)

        return Product(
            prod, _R if not chunk else Props(False, "G", False),
            launches=("linear_f32",) if chunk else ("fp32_linear_rows",),
            scalars={"format": self.name, "N": int(wf.shape[0]), "K": int(wf.shape[1])},
        )


class FP8PCFormat(Format):
    """SM121a row-invariant per-channel FP8 MMA linear for decode/verify + cuBLAS BF16 for large chunks."""

    name = "fp8_pc"

    def handles(self, w) -> bool:
        return isinstance(w, _FP8PCWeight)

    def bind(self, w: _FP8PCWeight, regime: str, device=None, rows: int | None = None) -> Product:
        check_regime(regime)
        chunk = (regime == "chunk")

        def prod(x: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False) -> torch.Tensor:
            M = int(x.shape[0])
            if M == 0:
                dt = torch.float32 if f32 else x.dtype
                return torch.empty((0, w.N), dtype=dt, device=x.device) if out is None else out
            if x.is_cuda and (not chunk or M <= BLOCK_ROWS):
                from tools.k_sm121_mma import fp8_mma_linear_rows_cuda
                return fp8_mma_linear_rows_cuda(x.contiguous(), w.w_u8, w.scale, out=out, f32=f32)
            if x.is_cuda and x.dtype == torch.bfloat16 and (w.K & 7) == 0 and (w.N & 7) == 0:
                from tools.k_sm121_mma import quant_fp8_rows_cuda
                x_fp8, sx = quant_fp8_rows_cuda(x.contiguous())
                y = torch._scaled_mm(x_fp8, w.w_fp8_t, scale_a=sx, scale_b=w.scale_t, out_dtype=torch.bfloat16)
                if f32:
                    y = y.float()
                return y if out is None else out.copy_(y)
            wb = w.dequant(dtype=x.dtype)
            y = F.linear(x, wb) if x.is_cuda else host_rows(x, wb, f32=f32)
            if f32 and y.dtype != torch.float32:
                y = y.float()
            return y if out is None else out.copy_(y)

        return Product(
            prod, _R if not chunk else Props(False, "G", False),
            launches=("linear",) if chunk else ("fp8_mma_linear_rows",),
            scalars={"format": self.name, "N": w.N, "K": w.K},
        )


class NVFP4LinearFormat(Format):
    """NVFP4 block-16 linear weight (`NVFP4LinearWeight`) on SM121a MMA decode + FlashInfer/BF16 prefill + CPU ref."""

    name = "nvfp4_lin"

    def handles(self, w) -> bool:
        return isinstance(w, N.NVFP4LinearWeight)

    def bind(self, w: N.NVFP4LinearWeight, regime: str, device=None, rows: int | None = None) -> Product:
        check_regime(regime)
        chunk = (regime == "chunk")
        pf_mode = (_S.get("MINICPM5_PREFILL_DENSE", "fp8") or "fp8").strip().lower()

        def prod(x: torch.Tensor, out: torch.Tensor | None = None, f32: bool = False) -> torch.Tensor:
            M = int(x.shape[0])
            if M == 0:
                dt = torch.float32 if f32 else x.dtype
                return torch.empty((0, w.N), dtype=dt, device=x.device) if out is None else out
            if not x.is_cuda:
                wd = w.dequant(dtype=torch.float32 if f32 else x.dtype)
                return host_rows(x, wd, out=out, f32=f32)
            if not chunk or M <= BLOCK_ROWS:
                from tools.k_sm121_mma import is_sm12x_cuda, nvfp4_linear_mma_rows_cuda
                if is_sm12x_cuda(x.device) and (w.K % 128) == 0:
                    return nvfp4_linear_mma_rows_cuda(x.contiguous(), w.w_q, w.w_sf, w.w_rs, out=out, f32=f32)
            if not f32 and x.dtype == torch.bfloat16 and M >= 256 and pf_mode == "nvfp4" and (w.K % 128) == 0:
                import flashinfer
                wb_t, wsf_t, inv_gs_b, Np, bkd = w.ensure_fi_nv4()
                amax_a = x.abs().amax().float().clamp(min=1e-12)
                gs_a = (2688.0 / amax_a).reshape(1).contiguous()
                xa, xsf = flashinfer.fp4_quantize(x.contiguous(), gs_a, sf_vec_size=16, is_sf_swizzled_layout=True)
                y_full = flashinfer.mm_fp4(
                    xa, wb_t, xsf, wsf_t, (inv_gs_b / gs_a).contiguous(), torch.bfloat16,
                    block_size=16, use_8x4_sf_layout=False, backend=bkd,
                )
                y = y_full[:, :w.N] if Np != w.N else y_full
                return y if out is None else out.copy_(y)
            wd = w.dequant(dtype=x.dtype)
            y = F.linear(x, wd)
            if f32:
                y = y.float()
            return y if out is None else out.copy_(y)

        return Product(
            prod, _R if not chunk else Props(False, "G", False),
            launches=("nvfp4_chunk",) if chunk else ("nvfp4_linear_mma_rows",),
            scalars={"format": self.name, "N": w.N, "K": w.K},
        )


# ------------------------------------------------------------------ MoE op (NVFP4 / MXFP8 / Plain + shared expert)
def _plain_moe_rows(x: torch.Tensor, ids: torch.Tensor, wts: torch.Tensor, bank: N.PlainExperts) -> torch.Tensor:
    """Row-invariant BF16/FP32 routed MoE (`M=1 == M=K` bitwise on both CPU and CUDA; graph-safe on CUDA)."""
    if x.is_cuda and x.dtype == torch.bfloat16 and KR.HAVE_TRITON:
        return KR.moe_bf16_rows(x, ids, wts, bank.w13, bank.w2)
    M, H = x.shape
    S = ids.shape[1]
    I = bank.w13.shape[1] // 2
    dt = x.dtype
    out_rows = []
    for m in range(M):
        xm = x[m:m + 1]
        # Sum in ascending expert id order in fp32 for strict determinism
        pairs = sorted(((int(ids[m, s].item()), float(wts[m, s].item())) for s in range(S)), key=lambda t: t[0])
        acc = torch.zeros((1, H), dtype=torch.float32, device=x.device)
        for ex, wt in pairs:
            gu = F.linear(xm, bank.w13[ex].to(dt))
            act = F.silu(gu[:, :I]) * gu[:, I:]
            down = F.linear(act, bank.w2[ex].to(dt)).float()
            acc = acc + down * wt
        out_rows.append(acc.to(dt))
    return torch.cat(out_rows, dim=0)


def _plain_moe_chunk(x: torch.Tensor, ids: torch.Tensor, wts: torch.Tensor, bank: N.PlainExperts) -> torch.Tensor:
    """Grouped expert GEMM for BF16/FP32 prompt chunks."""
    M, H = x.shape
    S = ids.shape[1]
    I = bank.w13.shape[1] // 2
    dt = x.dtype
    flat = ids.reshape(-1).long()
    yd = torch.empty((M * S, H), dtype=torch.float32, device=x.device)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=bank.E).tolist()
    o = 0
    for ex, cnt in enumerate(counts):
        if not cnt:
            continue
        pairs = order[o:o + cnt]
        o += cnt
        xm = x.index_select(0, pairs // S)
        gu = F.linear(xm, bank.w13[ex].to(dt))
        yd[pairs] = F.linear(F.silu(gu[:, :I]) * gu[:, I:], bank.w2[ex].to(dt)).float()
    if x.is_cuda and dt == torch.bfloat16:
        from tools import fn_kernels as FK
        return FK.moe_combine(yd, ids.to(torch.int32).contiguous(), wts.contiguous())
    from engine.methods.ops.mlp_combine import combine_reference
    return combine_reference(yd, ids, wts, dt)


def _mxfp8_moe_reference(x: torch.Tensor, ids: torch.Tensor, wts: torch.Tensor, bank: MXFP8MoEBank) -> torch.Tensor:
    M, H = x.shape
    S = ids.shape[1]
    I = bank.w13.shape[1] // 2
    dt = x.dtype
    out_rows = []
    for m in range(M):
        xm = x[m:m + 1]
        pairs = sorted(((int(ids[m, s].item()), float(wts[m, s].item())) for s in range(S)), key=lambda t: t[0])
        acc = torch.zeros((1, H), dtype=torch.float32, device=x.device)
        for ex, wt in pairs:
            w13, w2 = bank.dequant_expert(ex, dtype=dt)
            gu = F.linear(xm, w13)
            act = F.silu(gu[:, :I]) * gu[:, I:]
            down = F.linear(act, w2).float()
            acc = acc + down * wt
        out_rows.append(acc.to(dt))
    return torch.cat(out_rows, dim=0)


class MiniCPM5MoEOp(Op):
    """Fused routed MoE (`RouteTopK` + SM121a NVFP4/MXFP8 or Plain experts) + optional shared `DenseMLP`."""

    name = "mlp.moe_fused"

    def __init__(self, layer: int, route: RouteTopK, bank, shared: DenseMLP | None = None):
        self.layer = int(layer)
        self.route = route
        self.bank = bank
        self.shared = shared

    def weights(self) -> dict:
        out = {"bank": self.bank}
        out.update({f"route.{k}": v for k, v in self.route.weights().items()})
        if self.shared is not None:
            out.update({f"shared.{k}": v for k, v in self.shared.weights().items()})
        return out

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        chunk = (regime == "chunk")
        route_s = self.route.bind(regime, device, rows)[0]
        shared_s = self.shared.bind(regime, device, rows)[0] if self.shared is not None else None
        bank = self.bank
        is_nv4 = isinstance(bank, NVFP4MoEBank)
        is_mx8 = isinstance(bank, MXFP8MoEBank)
        # Pre-size SM121a decode workspaces once to max BLOCK_ROWS * K_top so CUDA graphs never reallocate buffers.
        if (is_nv4 or is_mx8) and not chunk and device is not None and torch.device(device).type == "cuda":
            dev_t = torch.device(device)
            from tools.k_sm121_mma import _get_mxfp8_dec_ws, _get_nvfp4_dec_ws, is_sm12x_cuda
            if is_sm12x_cuda(dev_t):
                from tools.k_nvfp4_moe import _decode_ws
                I_ex = int(bank.w13.shape[1]) // 2
                H_ex = int(bank.w2.shape[1])
                max_pairs = BLOCK_ROWS * int(self.route.k)
                _decode_ws(dev_t, bank.E, max_pairs, I_ex, H_ex)
                if is_nv4:
                    _get_nvfp4_dec_ws(dev_t, BLOCK_ROWS, max_pairs, bank.E, H_ex, I_ex)
                else:
                    _get_mxfp8_dec_ws(dev_t, BLOCK_ROWS, max_pairs, bank.E, H_ex, I_ex)

        def experts_run(ctx, n, ids, wts):
            M, H = n.shape
            S = ids.shape[1]
            I = bank.w13.shape[1] // 2
            if is_nv4:
                if n.is_cuda and n.dtype == torch.bfloat16:
                    from tools.k_nvfp4_moe import _decode_ws
                    from tools.k_sm121_mma import is_sm12x_cuda, nvfp4_moe_sm121_decode, nvfp4_moe_sm121_prefill
                    if is_sm12x_cuda(n.device):
                        if chunk and M > BLOCK_ROWS:
                            return nvfp4_moe_sm121_prefill(n, ids, wts, bank, gate_cap=0.0, up_cap=0.0)
                        ws = _decode_ws(n.device, bank.E, M * S, I, H)
                        return nvfp4_moe_sm121_decode(
                            n, ids, wts, bank, ws[0], ws[1], ws[2], ws[3], ws[4],
                            gate_cap=0.0, up_cap=0.0,
                        )
                from tools.k_nvfp4_moe import nvfp4_moe_reference
                if not n.is_cuda and M > 1:
                    return torch.cat([
                        nvfp4_moe_reference(n[i:i + 1], ids[i:i + 1], wts[i:i + 1], bank, gate_cap=0.0, up_cap=0.0)
                        for i in range(M)
                    ], dim=0)
                return nvfp4_moe_reference(n, ids, wts, bank, gate_cap=0.0, up_cap=0.0)

            if is_mx8:
                if n.is_cuda and n.dtype == torch.bfloat16:
                    from tools.k_nvfp4_moe import _decode_ws
                    from tools.k_sm121_mma import is_sm12x_cuda, mxfp8_moe_sm121_decode, mxfp8_moe_sm121_prefill
                    if is_sm12x_cuda(n.device):
                        if chunk and M > BLOCK_ROWS:
                            return mxfp8_moe_sm121_prefill(n, ids, wts, bank, gate_cap=0.0, up_cap=0.0)
                        ws = _decode_ws(n.device, bank.E, M * S, I, H)
                        return mxfp8_moe_sm121_decode(
                            n, ids, wts, bank, ws[0], ws[1], ws[2], ws[3], ws[4],
                            gate_cap=0.0, up_cap=0.0,
                        )
                return _mxfp8_moe_reference(n, ids, wts, bank)

            if chunk and M > BLOCK_ROWS:
                return _plain_moe_chunk(n, ids, wts, bank)
            return _plain_moe_rows(n, ids, wts, bank)

        ex_props = Props(True, "R", False) if not chunk else _G
        ex_launch = "nvfp4_moe" if is_nv4 else ("mxfp8_moe" if is_mx8 else "plain_moe")
        ex_s = Step(
            self.name, f"{self.name}.experts/{regime}", experts_run, ex_props,
            launches=(ex_launch,), scalars={"layer": self.layer, "bank": type(bank).__name__, "E": bank.E},
        )

        def run(ctx, n):
            ids, wts = route_s(ctx, n)
            y = ex_s(ctx, n, ids, wts)
            if shared_s is not None:
                y = y + shared_s(ctx, n)
            return y

        return [composite(self.name, f"{self.name}/{regime}", run, (route_s, ex_s, shared_s),
                          scalars={"layer": self.layer, "shared": shared_s is not None})]


# ------------------------------------------------------------------ description builder
def _attn_group():
    from tools import kv_fp8
    return types.SimpleNamespace(
        prep=KR.qk_prep,
        rows=KR.attn_rows,
        class_of=KR.class_of,
        chunk=KR.chunk_attention,
        quant=kv_fp8.kv_quant2,
        dequant_cat=kv_fp8.kv_dequant_cat,
        anc=KR.ANC,
    )


def _maybe_quant_dense(w, dense_fmt: str, is_cuda: bool):
    """Optionally quantize a BF16 dense projection on CUDA (`fp8` or `nvfp4`) at load time."""
    if not is_cuda or not torch.is_tensor(w) or w.dtype != torch.bfloat16:
        return w
    if dense_fmt == "fp8" and (w.shape[1] % 64) == 0:
        return _FP8PCWeight.from_bf16(w)
    if dense_fmt == "nvfp4" and (w.shape[1] % 128) == 0:
        from tools.k_sm121_mma import is_sm12x_cuda, quant_nvfp4_rows_cuda
        if is_sm12x_cuda(w.device):
            q, sf, rs = quant_nvfp4_rows_cuda(w.contiguous())
            return N.NVFP4LinearWeight(w_q=q, w_sf=sf, w_rs=rs, w_bf16=w)
    return w


def _tap_layers_for_dspark() -> tuple[int, ...]:
    ckpt = (_S.get("MINICPM5_DSPARK_CKPT") or "").strip()
    if not ckpt or not os.path.isdir(ckpt):
        return ()
    cfg_path = os.path.join(ckpt, "config.json")
    if not os.path.isfile(cfg_path):
        return ()
    import json
    with open(cfg_path, encoding="utf-8") as f:
        raw = json.load(f)
    return tuple(int(x) for x in (raw.get("target_layer_ids") or ()))


class Parts:
    """All ops of one loaded `MiniCPM5MoeConfig` + `LoadedMiniCPM5`."""

    def __init__(self, cfg: MiniCPM5MoeConfig, loaded: N.LoadedMiniCPM5, device="cpu",
                 max_len: int = 32768, dtype: torch.dtype = torch.bfloat16,
                 kv_fp8: bool | None = None, dense_fmt: str | None = None):
        self.cfg = cfg
        self.loaded = loaded
        self.W = loaded.W
        self.experts = loaded.experts
        self.device = torch.device(device)
        self.cuda = (self.device.type == "cuda")
        self.dtype = dtype
        self.kv_fp8 = (_S.get("MINICPM5_KV_FP8", "0") == "1") if kv_fp8 is None else bool(kv_fp8)
        self.dense_fmt = ((_S.get("MINICPM5_DENSE_FMT", "bf16") or "bf16").strip().lower()
                          if dense_fmt is None else dense_fmt.strip().lower())
        row_fn = dev_rows if self.cuda else host_rows
        self.formats = [
            FP8PCFormat(),
            NVFP4LinearFormat(),
            Plain(rows=row_fn, rows_max=BLOCK_ROWS, cast=(not self.cuda), chunk="linear" if self.cuda else "rows"),
        ]
        self.router_formats = [
            FP32RouterFormat(),
            Plain(rows=row_fn, rows_max=BLOCK_ROWS, cast=True, chunk="linear" if self.cuda else "rows"),
        ]
        self.cos, self.sin = KR.rope_tables(max_len + BLOCK_ROWS + 8, cfg.head_dim, cfg.rope_theta, self.device, dtype=dtype)
        self.attn_g = _attn_group()
        self.staging = None
        if self.kv_fp8:
            kst = torch.zeros(cfg.num_key_value_heads, BLOCK_ROWS + 1, cfg.head_dim, dtype=dtype, device=self.device)
            self.staging = types.SimpleNamespace(
                kst=kst, vst=torch.zeros_like(kst),
                kix=torch.arange(BLOCK_ROWS + 1, device=self.device),
            )

    def _lin(self, key: str, quant_ok: bool = True, f32: bool = False) -> Linear:
        w = self.W[key]
        if quant_ok and not f32:
            wq = _maybe_quant_dense(w, self.dense_fmt, self.cuda)
            if wq is not w:
                # Replace original BF16 tensor in W so peak VRAM does not hold duplicate dense weights.
                self.W[key] = wq
                w = wq
        return Linear(w, self.router_formats if f32 else self.formats, f32=f32, label=key)

    def embed(self) -> Embed:
        return Embed(self.W["embed_tokens.weight"])

    def residual(self) -> ResidualAdd:
        return ResidualAdd(KR.add_rms, self.cfg.rms_norm_eps)

    def norm(self, li: int) -> torch.Tensor:
        if li < self.cfg.num_hidden_layers:
            return self.W[f"layers.{li}.input_layernorm.weight"]
        return self.W["norm.weight"]

    def post_norm(self, li: int) -> torch.Tensor:
        return self.W[f"layers.{li}.post_attention_layernorm.weight"]

    def attn(self, li: int) -> AttnGQA:
        c = self.cfg
        sa = f"layers.{li}.self_attn."
        qkv = self._lin(sa + "qkv.weight", quant_ok=True)
        gate = self._lin(sa + "q_gate.weight", quant_ok=True)
        out = self._lin(sa + "o_proj.weight", quant_ok=True)
        return AttnGQA(
            layer=li, qkv=qkv, out=out,
            heads=c.num_attention_heads, kv_heads=c.num_key_value_heads, head_dim=c.head_dim,
            q_norm=None, k_norm=None, cos=self.cos, sin=self.sin, eps=c.rms_norm_eps,
            group=self.attn_g, kv_fp8=self.kv_fp8, staging=self.staging,
            dtype=self.dtype, gate=gate,
        )

    def dense_mlp(self, prefix: str, width: int) -> DenseMLP:
        down = self._lin(prefix + "down_proj.weight", quant_ok=True)
        if (prefix + "gate_up.weight") in self.W:
            gu = self._lin(prefix + "gate_up.weight", quant_ok=True)
            return DenseMLP(down, width, gate_up=gu, act=KR.silu_mul, label=prefix + "mlp")
        g = self._lin(prefix + "gate_proj.weight", quant_ok=True)
        u = self._lin(prefix + "up_proj.weight", quant_ok=True)
        return DenseMLP(down, width, gate=g, up=u, label=prefix + "mlp")

    def router(self, li: int) -> RouteTopK:
        c = self.cfg
        m = f"layers.{li}.mlp."
        bias = self.W[m + "gate.e_score_correction_bias"]
        logits = self._lin(m + "gate.weight", quant_ok=False, f32=True)
        rt = RouteTopK(
            select=None, logits=logits, k=c.num_experts_per_tok, rule="sigmoid",
            bias=bias, renorm=True, scale=c.routed_scaling_factor, eps=1e-20,
            score_dtype=torch.float32, logits_dtype=torch.float32, label=m + "router",
        )
        if self.cuda:
            from tools import k_route_groups as KRG
            rt.select = KRG.bound(bias, c.num_experts_per_tok, (1, 1, 1), c.routed_scaling_factor, True, 1e-20)
        else:
            sel = lambda x, _rt=rt: _rt.reference(None, x)
            sel.__qualname__ = "route_topk.reference"
            rt.select = sel
        return rt

    def mlp(self, li: int):
        c = self.cfg
        m = f"layers.{li}.mlp."
        if c.is_dense(li):
            return self.dense_mlp(m, c.intermediate_size)
        shared = self.dense_mlp(m + "shared_experts.", c.shared_intermediate_size) if c.n_shared_experts > 0 else None
        return MiniCPM5MoEOp(layer=li, route=self.router(li), bank=self.experts[li], shared=shared)

    def head(self) -> Head:
        w = _maybe_quant_dense(self.W["lm_head.weight"], self.dense_fmt, self.cuda)
        return Head(w, self.formats)


def describe(cfg: MiniCPM5MoeConfig, loaded: N.LoadedMiniCPM5, device="cpu", max_len: int = 32768,
             dtype: torch.dtype = torch.bfloat16, tap_layers: tuple[int, ...] | None = None,
             tap_mode: str | None = None, kv_fp8: bool | None = None,
             dense_fmt: str | None = None) -> Model:
    """Build the full `Model` description (host CPU run = exact torch reference)."""
    P = Parts(cfg, loaded, device=device, max_len=max_len, dtype=dtype, kv_fp8=kv_fp8, dense_fmt=dense_fmt)
    taps = _tap_layers_for_dspark() if tap_layers is None else tuple(int(x) for x in tap_layers)
    mode = (_S.get("MINICPM5_DSPARK_TAP", "output") if tap_mode is None else tap_mode).strip().lower()
    # Map target_layer_ids -> site index before which the residual stream is tapped.
    # Each layer li occupies two sites: attn at 2*li, mlp at 2*li + 1.
    # - "entry": residual entering layer k (= output of layer k - 1) -> before site 2 * k
    # - "output": residual leaving layer k (= entering layer k + 1) -> before site 2 * (k + 1)
    tap_at: dict[int, list[int]] = {}
    for k in taps:
        site_idx = (2 * k) if mode == "entry" else (2 * (k + 1))
        if 0 <= site_idx < 2 * cfg.num_hidden_layers:
            tap_at.setdefault(site_idx, []).append(k)

    sites: list[Site] = []
    for li in range(cfg.num_hidden_layers):
        attn_idx = 2 * li
        pre_ops = tuple(Tap(k, device_buf=True) for k in tap_at.get(attn_idx, ()))
        pre_kw = {"pre": pre_ops, "pre_seam": {"norm": P.norm(li)}} if pre_ops else {}
        sites.append(Site(P.attn(li), close={"next_norm": P.post_norm(li)}, **pre_kw))
        sites.append(Site(P.mlp(li), close={"next_norm": P.norm(li + 1)}))

    return Model(
        embed=P.embed(), residual=P.residual(), sites=sites, head=P.head(), pick=Pick(),
        vocab=cfg.vocab_size, hidden=cfg.hidden_size, dtype=dtype,
        begin={"norm": P.norm(0)}, block_rows=BLOCK_ROWS, chunk_rows=CHUNK_ROWS,
    )


# ------------------------------------------------------------------ Serving & Manifest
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
    "engine/models/minicpm5_moe/arch.py",
    "engine/models/minicpm5_moe/config.py",
    "engine/models/minicpm5_moe/describe.py",
    "engine/models/minicpm5_moe/dspark_head.py",
    "engine/models/minicpm5_moe/knobs.py",
    "engine/models/minicpm5_moe/names.py",
    "engine/models/minicpm5_moe/spec.py",
    "engine/models/minicpm5_moe/tokenizer.py",
    "engine/methods/formats/base.py",
    "engine/methods/formats/bf16.py",
    "engine/methods/formats/mxfp8.py",
    "engine/methods/formats/nvfp4.py",
    "engine/methods/ops/attn_gqa.py",
    "engine/methods/ops/base.py",
    "engine/methods/ops/embed.py",
    "engine/methods/ops/head.py",
    "engine/methods/ops/linear.py",
    "engine/methods/ops/mlp_combine.py",
    "engine/methods/ops/mlp_dense.py",
    "engine/methods/ops/pick.py",
    "engine/methods/ops/residual_add.py",
    "engine/methods/ops/route_topk.py",
    "engine/methods/ops/tap.py",
    "engine/methods/passes/plan.py",
    "engine/methods/passes/runtime.py",
    "engine/methods/passes/stage.py",
    "engine/methods/passes/state.py",
    "engine/methods/serving/build.py",
    "engine/methods/serving/serving.py",
    "tools/k_mxfp8_moe.py",
    "tools/k_nvfp4_moe.py",
    "tools/k_rope_prep.py",
    "tools/k_route_groups.py",
    "tools/k_sm121_mma.py",
    "tools/kv_fp8.py",
)


def manifest() -> Manifest:
    return Manifest(arch="minicpm5_moe", modules=MODULES)


def _head_hook(srv):
    loaded = getattr(srv, "loaded", None)
    cfg = getattr(srv, "cfg", None)
    ckpt = (_S.get("MINICPM5_DSPARK_CKPT") or "").strip()
    if loaded is None or cfg is None or not ckpt or not os.path.isdir(ckpt):
        from engine.methods.mtp_drafter import NoHead
        return None, NoHead()
    from engine.models.minicpm5_moe.dspark_head import build_dspark_head
    return build_dspark_head(srv, cfg, loaded, ckpt)


def _profile_of(path: str) -> str:
    low = os.path.basename(os.path.abspath(path)).lower()
    if "nvfp4" in low:
        return "minicpm5-15b-a2.5b-nvfp4"
    if "mxfp8" in low:
        return "minicpm5-15b-a2.5b-mxfp8"
    return f"minicpm5-15b-a2.5b-{low}"


def _load_tokenizer(path: str):
    from engine.models.minicpm5_moe.tokenizer import load_tokenizer
    return load_tokenizer(path)


FAMILY = build.Family(
    label="MiniCPM5-15B-A2.5B",
    model_id="minicpm5-15b-a2.5b",
    caps=CAPS,
    manifest=manifest,
    load=N.load,
    describe=describe,
    profile_of=_profile_of,
    prefill_tok_s=8500.0,   # measured served 8K prefill on DGX Spark GB10 (8,546 tok/s; 2K 10,069 tok/s)
    graphs=lambda: _S.get("MINICPM5_GRAPHS", "1") == "1",
    head=_head_hook,
    tokenizer=_load_tokenizer,
    weights_info={"format": "nvfp4+mxfp8+bf16", "kv_cache": "bf16 (28 GQA 32Q/2KV layers, 28 KiB/tok)"},
)


def _minicpm5_fast_commit(st, path: list[int]) -> bool:
    """Zero-launch fast commit for pure GQA prefix paths (`path == [0..n-1]`): KV rows are already in place."""
    n = len(path)
    if n == 0 or path == list(range(n)):
        st.length += n
        st.block = None
        return True
    return False


def _minicpm5_precapture(srv, drafter) -> None:
    """Pre-interleave NVFP4 FlashInfer scales, warm prefill once, and pre-capture class-0 decode/verify graphs."""
    rt = srv.fn
    if rt.device.type != "cuda" or srv.gc is None:
        return
    try:
        from tools.k_sm121_mma import _ensure_fi_swizzled_bank_scales, is_sm12x_cuda
        if is_sm12x_cuda(rt.device):
            seen: set[int] = set()
            for site in rt.model.sites:
                bank = getattr(site.op, "bank", None)
                if bank is not None and hasattr(bank, "w13_scale_2") and id(bank) not in seen:
                    seen.add(id(bank))
                    _ensure_fi_swizzled_bank_scales(bank)
    except Exception:  # noqa: BLE001
        pass
    srv.restart()
    srv._ensure(256)
    rt.prompt(srv.st, [1] * 256, head="last")
    srv.restart()
    srv._ensure(BLOCK_ROWS + 8)
    rt.decode(1, srv.st, key=srv._key(1), graphs=srv.gc)
    for b in (2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 56, 64):
        if b <= BLOCK_ROWS:
            rt.verify([1] * b, list(range(-1, b - 1)), srv.st, key=srv._key(b), graphs=srv.gc)
    srv.restart()


def serve(a, ctx):
    out = build.serve(a, ctx, FAMILY)
    eng = out.get("engine")
    rt = getattr(eng, "fn", None)
    if rt is not None:
        rt._fast_commit_fn = _minicpm5_fast_commit
    if rt is not None and rt.device.type == "cuda" and FAMILY.graphs():
        from engine.methods.passes.graphs import GraphCache
        from engine.models.graph_set import GraphSet
        rt._joint_graphs = True
        rt._joint_gc = rt.joint_graphs = GraphCache(GraphSet(), warmups=0)
        rt._joint_prefill = True
        rt._short_prompt_graphs = True
        rt._joint_policy = {
            "max_rows": BLOCK_ROWS,
            "shares": {2: 14, 3: 14, 4: 14, 5: 12, 6: 10, 7: 9, 8: 8},
        }
        rt._precapture_fn = _minicpm5_precapture
    return out
