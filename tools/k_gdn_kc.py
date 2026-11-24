"""The gated delta rule with a decay a key channel: the row kernels of `mix.gdn`'s channel form (ENG-601).

tools/fn_seq_kernels' `gdn_pre` and `gdn_rows` bodies, copied (csrc/k_gdn_kc/kc.cu), with what the channel form
changes:

  gdn_pre    the depthwise causal conv (4 taps) and SiLU over a row's window as fn_seq_kernels'; the gates from
             fp32 gate rows ab [M, H 128 + H], read as they come: g = lower sigmoid(exp(A_log[h]) (f + dt_bias[h, k]))
             one a (head, key channel), beta = sigmoid(b) one a head, rounded to bf16 when asked
  gdn_rows   the delta rule row after row on fn_seq_kernels' tile layout and reductions, each key row of the state
             decayed by its own exp(g[h, k]); the parked rows (`pre`) walked in first and written back, their count
             read on the device and zeroed after the launch, in the same pass (a captured graph keeps both)
  flush      the parked rows alone: `gdn_rows` over no rows

A row's arithmetic does not depend on the other rows of its block or on where they are, so a block's rows are the
one-row calls' rows and a fold is the walked commit's state (fn_seq_kernels' "Verify twins"). Heads are 128 wide.

The copy, not an edit of seq.cu: fn_seq_kernels is in the fingerprint of every family that reaches it, and a copy
is reached by none. It is built with fn_seq_kernels' arch flags (`arch_flags("fn_seq_kernels")`), so tools/gpu is
not edited either; its own `INLINE` entry comes with the next release that moves every fingerprint.

`REFERENCE` is the same contract on `mix.gdn`'s torch references (engine/methods/ops/mix_gdn.py), for the host and
the tests: the same call sites, the references' bits.

Built on first use for the device (CUDA via torch.utils.cpp_extension).
"""

from __future__ import annotations

import os
import sys
import types

if os.path.dirname(os.path.dirname(os.path.abspath(__file__))) not in sys.path:
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from engine import native_build as nb  # noqa: E402
from tools import gpu as _gpu  # noqa: E402
from engine.settings import SETTINGS as _S  # noqa: E402

#: a head's key and value dims (the tile layout)
DK = 128
#: the forms the kernels take (mix.gdn's options)
DECAY, GATE = "channel", "bounded"

_CUDA = nb.source(__file__, "kc.cu")

_CPP = nb.source(__file__, "kc.cpp")

_MOD = None


def _module():
    global _MOD
    if _MOD is None:
        tag = nb.tag(_CPP, _CUDA)
        _MOD = nb.load(f"k_gdn_kc_{tag}", cpp_sources=[_CPP], cuda_sources=[_CUDA],
                       functions=["kc_set_pdl", "kc_pre", "kc_rows"],
                       extra_cuda_cflags=["-O3", "-lineinfo", *_gpu.arch_flags("fn_seq_kernels")],
                       verbose=False)
        _MOD.kc_set_pdl(int(_S.get("FN_PDL") == "1" and _gpu.profile().pdl()))
    return _MOD


def _form(decay, gate, lower, beta_dtype) -> bool:
    if decay != DECAY or gate != GATE or lower is None:
        raise ValueError(f"the channel kernels take decay={DECAY!r}, gate={GATE!r} with a lower bound "
                         f"(got {decay!r}, {gate!r}, {lower!r})")
    if beta_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"beta in fp32 or rounded to bf16, not {beta_dtype}")
    return beta_dtype == torch.bfloat16


def gdn_pre(x, conv_state, conv_w, src, ab, a_log, dt_bias, shift: bool = False, decay: str = DECAY,
            gate: str = GATE, lower=None, beta_dtype=torch.float32, out=None):
    """x [M, >= C] bf16 (the q | k | v rows before the conv), conv_state [1, C, 3] bf16, conv_w [C, 4] bf16, src
    int32 [M, 3] (the taps at distance 3, 2, 1: a row, or -1 - state column), ab fp32 [M, H 128 + H] (the decay's gate
    rows, then beta's), a_log fp32 [H], dt_bias fp32 [H 128] -> (y [M, C] bf16 = silu(conv), g [M, H, 128] fp32,
    beta [M, H] fp32). `shift` (one row): the window advances in place, as the decode step's."""
    bb = _form(decay, gate, lower, beta_dtype)
    M, C, H = x.shape[0], conv_w.shape[0], a_log.numel()
    y = out if out is not None else torch.empty(M, C, dtype=torch.bfloat16, device=x.device)
    g = torch.empty(M, H, DK, dtype=torch.float32, device=x.device)
    beta = torch.empty(M, H, dtype=torch.float32, device=x.device)
    _module().kc_pre(x, conv_state, conv_w.reshape(C, -1), src, y, ab, a_log, dt_bias, g, beta, float(lower), bb,
                     bool(shift))
    return y, g, beta


def gdn_rows(qkv, key_dim: int, g, beta, S, scratch, ctl, rep: int, write: bool, out=None, pre=None):
    """The delta rule over M rows of qkv [M, 2 key_dim + H 128] bf16 (q | k | v after the conv), g [M, H, 128] fp32,
    beta [M, H] fp32, S [1, H, 128, 128] fp32 (the entry state; written with `write`), scratch fp32 [slots, H, 128,
    128], ctl int32 [M, 2] (load, save) -> out [M, H, 128] bf16. `pre` = (rows [P, C] bf16, g [P, H, 128], beta
    [P, H], n int32 [1] on the device): the n parked rows walked into S first and S written back, then n zeroed."""
    M, H = qkv.shape[0], S.shape[-3]
    if out is None:
        out = torch.empty(M, H, DK, dtype=torch.bfloat16, device=qkv.device)
    pr, pg, pb, pn = pre if pre is not None else (None, None, None, None)
    _module().kc_rows(qkv, key_dim, 2 * key_dim, g, beta, S, scratch, ctl, out, rep, bool(write), pr, pg, pb, pn)
    if pn is not None:
        pn.zero_()
    return out


def _none_rows(pre, H):
    pr, pg, pb, _ = pre
    return (pr[:0], torch.empty(0, H, DK, dtype=torch.float32, device=pr.device),
            torch.empty(0, H, dtype=torch.float32, device=pr.device),
            torch.empty(0, 2, dtype=torch.int32, device=pr.device))


def flush(S, pre, key_dim: int, rep: int) -> None:
    """The parked rows `pre` walked into S and zeroed (a `gdn_rows` call over no rows)."""
    H = S.shape[-3]
    q, g, b, c = _none_rows(pre, H)
    gdn_rows(q, key_dim, g, b, S, torch.empty(0, dtype=torch.float32, device=S.device), c, rep, False, pre=pre)


# ------------------------------------------------------------------------------ the references
def _pre_reference(x, conv_state, conv_w, src, ab, a_log, dt_bias, shift: bool = False, decay: str = DECAY,
                   gate: str = GATE, lower=None, beta_dtype=torch.float32, out=None):
    from engine.methods.ops.mix_gdn import gdn_pre_reference
    y, g, beta = gdn_pre_reference(x, conv_state, conv_w, src, ab, a_log, dt_bias, shift=shift, decay=decay,
                                   gate=gate, lower=lower, beta_dtype=beta_dtype)
    return (y if out is None else out.copy_(y)), g, beta


def _walk_reference(S, pre, key_dim: int, rep: int) -> None:
    from engine.methods.ops.mix_gdn import _gdn_step
    pr, pg, pb, pn = pre
    n = int(pn[0])
    if n:
        H, Dk, Dv = S.shape[-3:]
        s = S.view(H, Dk, Dv).float()
        for r in range(n):
            s, _ = _gdn_step(s, pr[r], key_dim, Dk, pg[r], pb[r], rep)
        S.view(H, Dk, Dv).copy_(s)
    pn.zero_()


def _rows_reference(qkv, key_dim: int, g, beta, S, scratch, ctl, rep: int, write: bool, out=None, pre=None):
    from engine.methods.ops.mix_gdn import gdn_rows_reference_ctl
    if pre is not None:
        _walk_reference(S, pre, key_dim, rep)
    o = gdn_rows_reference_ctl(qkv, key_dim, g, beta, S, scratch, ctl, rep, write)
    return o if out is None else out.copy_(o)


#: the kernels' contract on mix.gdn's torch references (any head width, any device)
REFERENCE = types.SimpleNamespace(__name__="k_gdn_kc.reference", gdn_pre=_pre_reference, gdn_rows=_rows_reference,
                                  flush=_walk_reference)
#: the device kernels, as `MixGDN(kernels=...)` takes them
KERNELS = types.SimpleNamespace(__name__="k_gdn_kc", gdn_pre=gdn_pre, gdn_rows=gdn_rows, flush=flush)
