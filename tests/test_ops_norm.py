"""ENG-498 (R24): the norms and the residual seam on the CPU (the row kernels in the Triton interpreter).

  1  `residual.add` with LFM2.5's group: `open` is add_rms without an add, `close` add_rms with the sublayer's output
     and the next norm, two addends Flint's add2_rms, each bit for bit; a close takes no producer's step (the plain
     stream has none) and a residual binds only at a site
  2  twins: the seam's rows are one-row calls' rows (one program a row)
  3  `norm.rms`: with a kernel, the kernel's bits; its reference is Hy4-flash's reference norm bit for bit, and the
     grouped (1 + w) form is the per-group norm
  4  `norm.gated` off a device is its reference, row by row

Run: python tests/test_ops_norm.py
"""

from __future__ import annotations

import os
import sys
import unittest
import types

os.environ.setdefault("TRITON_INTERPRET", "1")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from engine.methods.ops.norm_gated import NormGated, gated_reference  # noqa: E402
from engine.methods.ops.norm_rms import NormRMS, rms_reference  # noqa: E402
from engine.methods.ops.residual_add import ResidualAdd  # noqa: E402

H = 256


def _t(M, seed, dtype=torch.bfloat16, n=H):
    g = torch.Generator().manual_seed(seed * 101 + M)
    return torch.randn(M, n, generator=g).to(dtype)


def _same(a, b, what):
    if isinstance(a, tuple):
        assert len(a) == len(b), what
        for x, y in zip(a, b):
            _same(x, y, what)
        return
    assert a.dtype == b.dtype and a.shape == b.shape, (what, a.dtype, b.dtype, a.shape, b.shape)
    assert torch.equal(a, b), (what, (a.float() - b.float()).abs().max().item())


def _triton():
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


def test_the_seam_is_the_groups_kernels():
    if not _triton():
        raise unittest.SkipTest("no Triton (the row kernels run in its interpreter here)")
    from engine.models.flint import kernels as FLK
    from engine.models.lfm2_moe import kernels as K
    eps = 1e-5
    res = ResidualAdd(K.add_rms, eps, add2=FLK.add2_rms)
    w = _t(1, 9)[0]
    for M in (1, 2, 17, 33):
        h, d, d2 = _t(M, 1), _t(M, 2), _t(M, 3)
        _same(res.open("block", norm=w)(None, h), K.add_rms(h, None, w, eps), f"open M={M}")
        _same(res.close("block", next_norm=w)(None, h, d), K.add_rms(h, d, w, eps), f"close M={M}")
        _same(res.close("chunk", next_norm=w)(None, h, (d, d2)), FLK.add2_rms(h, d, d2, w, eps), f"two addends M={M}")
    for bad, why in ((lambda: res.close("row", absorb=object(), next_norm=w), "no producer"),
                     (lambda: res.bind("row"), "at a site"),
                     (lambda: ResidualAdd(K.add_rms, eps).close("row", next_norm=w)(None, h, (d, d2)), "two-addend")):
        try:
            bad()
        except (ValueError, TypeError) as e:
            assert why in str(e), (why, str(e))
        else:
            raise AssertionError(why)


def test_the_seam_twins():
    if not _triton():
        raise unittest.SkipTest("no Triton (the row kernels run in its interpreter here)")
    from engine.models.lfm2_moe import kernels as K
    close = ResidualAdd(K.add_rms, 1e-5).close("block", next_norm=_t(1, 7)[0])
    h, d = _t(24, 4), _t(24, 5)
    block = close(None, h, d)
    lone = [close(None, h[i:i + 1], d[i:i + 1]) for i in range(24)]
    _same(block, tuple(torch.cat([x[j] for x in lone]) for j in range(2)), "24 rows against 24 one-row calls")


def test_rms_norm():
    from engine.models.hy4_flash.ref import Hy4FlashRef
    eps = 1e-5
    x, w = _t(6, 1, torch.float32, 32), _t(1, 2, torch.float32, 32)[0]
    bare = types.SimpleNamespace(cfg=types.SimpleNamespace(rms_norm_eps=eps), dtype=torch.float32)
    _same(NormRMS(w, eps).bind("row")[0](None, x), Hy4FlashRef.rms(bare, x, w), "Hy4-flash's reference norm")
    got = NormRMS(w, eps, plus_one=True, group=8).bind("chunk")[0](None, x)
    v = x.view(6, 4, 8)
    want = (v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps)).view(6, 32) * (1 + w)
    _same(got, want, "grouped, (1 + w)")
    _same(NormRMS(w, eps, kernel=lambda a, b, e: a * 2).bind("block")[0](None, x), x * 2, "a kernel")
    _same(rms_reference(x, None, eps), NormRMS(None, eps).bind("row")[0](None, x), "no weight")


def test_gated_norm_off_a_device():
    o, z, w = _t(9, 1, n=128), _t(9, 2, n=128), _t(1, 3, n=128)[0]
    for sg in (False, True):
        st = NormGated(w, 1e-6, sigmoid=sg).bind("block", "cpu")[0]
        got = st(None, o, z)
        _same(got, gated_reference(o, z, w, 1e-6, sg), f"sigmoid={sg}")
        _same(got, torch.cat([st(None, o[i:i + 1], z[i:i + 1]) for i in range(9)]), "rows alone")


if __name__ == "__main__":
    from scriptmode import run
    run(globals())
