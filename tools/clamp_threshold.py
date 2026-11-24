"""The SwiGLU clamp as a gate limit before the expert kernels (ENG-591, E0).

A clamped SwiGLU computes min(silu(g), L) * clamp(u, -L, L). The expert kernels compute
bf16(bf16(silu(g)) * u) with silu(g) = g / (1.0f + expf(-g)) in fp32 (tools/csrc/fn_kernels/kernels.cu:833,
tools/csrc/fn_prefill_kernels/prefill.cu:67; built without fast math). The up clamp is a plain clamp, as L is
exact in bf16. The gate clamp can be taken on the input, as min(g, g*), when a bf16 value g* has
bf16(silu(g*)) == L and

    bf16(silu(min(g, g*))) == min(bf16(silu(g)), L)    for every gate value g that is not NaN.

This checks that on all 65,536 bf16 bit patterns, with the C library's expf and fp32 arithmetic as the kernels
have it (each fp32 add and divide is computed in double and rounded once, which is exact for one operation).
It checks it again with each expf result moved by up to 2 ulp, input by input (CUDA's expf bound), so a device
expf within that bound gives the same answer. A limit with no such g* prints "no threshold": that clamp needs
the kernel's own output clamp.

    python tools/clamp_threshold.py [--limits 4,5,7] [--json OUT]

Exit 0 when every limit has a threshold that holds, 1 otherwise. Standard library only.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import math
import platform
import struct
import sys

#: CUDA's expf is at most 2 ulp from the exact value
ULP_BAND = 2


def _expf():
    names = ["libm.so.6"] if sys.platform.startswith("linux") else []
    found = ctypes.util.find_library("m")
    if found:
        names.append(found)
    lib = None
    for name in names:
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            continue
    f = (lib or ctypes.CDLL(None)).expf
    f.argtypes, f.restype = [ctypes.c_float], ctypes.c_float
    return f


EXPF = _expf()


def f32(x: float) -> float:
    """x rounded to fp32 (to nearest, ties to even)."""
    if math.isinf(x) or math.isnan(x):
        return x
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:                     # struct refuses exactly the values that round to inf
        return math.copysign(math.inf, x)


def rounded_exp(x: float) -> float:
    """exp in double, rounded once to fp32 (the correctly rounded expf but for a double rounding)."""
    try:
        return f32(math.exp(x))
    except OverflowError:
        return math.inf


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def from_f32_bits(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u))[0]


def bf16_value(bits: int) -> float:
    return from_f32_bits(bits << 16)


def bfr(x: float) -> float:
    """__float2bfloat16_rn: fp32 to bf16 to nearest, ties to even; NaN stays NaN."""
    if math.isnan(x):
        return x
    u = f32_bits(x)
    return from_f32_bits(((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16)


def moved(x: float, k: int) -> float:
    """The fp32 value k steps from x (expf's results are >= 0); 0 and inf stay where a step would leave the range."""
    if k == 0 or math.isinf(x) or math.isnan(x):
        return x
    return from_f32_bits(min(max(0, f32_bits(x) + k), 0x7F7FFFFF))


def silu(g: float, k: int = 0) -> float:
    """The kernels' bf16(silu(g)), with expf's result moved k ulp."""
    d = f32(1.0 + moved(float(EXPF(-g)), k))
    if math.isinf(g) and math.isinf(d):
        return math.nan
    return bfr(f32(g / d))


def clamp_max(x: float, lim: float) -> float:
    """torch.clamp(x, max=lim): NaN stays NaN."""
    return x if math.isnan(x) or x <= lim else lim


def same(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or a == b


def check(L: float, gates: list[float], s0: dict, lo: dict, hi: dict) -> dict:
    hit = sorted(g for g in gates if s0[g] == L)
    out = {"L": L, "solutions": hit}
    if not hit:
        return {**out, "g_star": None, "verdict": "no threshold"}
    gs = hit[0]
    bad = [g for g in gates if not same(s0[min(g, gs)], clamp_max(s0[g], L))]
    band_bad = [g for g in gates
                if not ((lo[g] == L and hi[g] == L) if g == gs else
                        (hi[g] <= L or math.isnan(hi[g])) if g < gs else lo[g] >= L)]
    b = f32_bits(gs) >> 16
    below, above = bf16_value(b - 1), bf16_value(b + 1)
    return {**out, "g_star": gs, "g_star_bits": f"0x{b:04x}",
            "silu_fp32_at_g_star": f32(gs / f32(1.0 + float(EXPF(-gs)))),
            "below": {"g": below, "bf16_silu": s0[below]}, "above": {"g": above, "bf16_silu": s0[above]},
            "mismatches": len(bad), "first_mismatches": bad[:8],
            "band_ulp": ULP_BAND, "band_mismatches": len(band_bad), "first_band_mismatches": band_bad[:8],
            "verdict": "threshold" if not bad and not band_bad else "threshold fails"}


def main(argv: list[str]) -> int:
    limits = [4.0, 5.0, 7.0]
    if "--limits" in argv:
        limits = [float(x) for x in argv[argv.index("--limits") + 1].split(",")]
    out_path = argv[argv.index("--json") + 1] if "--json" in argv else None
    every = [bf16_value(b) for b in range(1 << 16)]
    gates = sorted({g for g in every if not math.isnan(g)})        # +0 and -0 compare equal: one value
    s0, lo, hi = {}, {}, {}
    for g in gates:
        vals = [silu(g, k) for k in range(-ULP_BAND, ULP_BAND + 1)]
        s0[g] = vals[ULP_BAND]
        nums = [v for v in vals if not math.isnan(v)]
        lo[g], hi[g] = (min(nums), max(nums)) if nums else (math.nan, math.nan)
    drift = sum(1 for g in gates if rounded_exp(-g) != float(EXPF(-g)))
    lv = platform.libc_ver()
    libc = f"{lv[0]} {lv[1]}" if lv[0] else f"macOS {platform.mac_ver()[0]}"
    res = {"host": f"{platform.machine()}-{sys.platform}", "libc": libc,
           "python": platform.python_version(), "patterns": len(every),
           "nan_patterns": sum(1 for g in every if math.isnan(g)), "gate_values": len(gates),
           "expf_differs_from_rounded_exp": drift, "limits": [check(L, gates, s0, lo, hi) for L in limits]}
    print(f"{res['host']} ({res['libc']}), python {res['python']}: {res['patterns']} bf16 patterns, "
          f"{res['nan_patterns']} NaN left out, {res['gate_values']} gate values (+0 and -0 as one); "
          f"libm expf differs from the rounded double exp on {drift} of them")
    print(f"{'L':<7}{'g*':<10}{'bits':<8}{'silu below':<12}{'silu above':<12}{'mismatches':<12}"
          f"{'+-2 ulp':<9}verdict")
    for r in res["limits"]:
        if r["g_star"] is None:
            print(f"{r['L']:<7g}{'-':<10}{'-':<8}{'-':<12}{'-':<12}{'-':<12}{'-':<9}no threshold")
            continue
        print(f"{r['L']:<7g}{r['g_star']:<10g}{r['g_star_bits']:<8}{r['below']['bf16_silu']:<12g}"
              f"{r['above']['bf16_silu']:<12g}{r['mismatches']:<12d}{r['band_mismatches']:<9d}{r['verdict']}"
              + (f" (every solution: {r['solutions']})" if len(r["solutions"]) > 1 else ""))
    if out_path:
        with open(out_path, "w") as f:
            json.dump(res, f, indent=1, sort_keys=True)
    return 0 if all(r["verdict"] == "threshold" for r in res["limits"]) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
