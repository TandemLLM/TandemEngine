"""LingSante-3.1-air-VL's tiny model as a suite case (ENG-599, WP8b layer B): the release's layer kinds on 4 layers (KDA
on 0 to 2, the gated latent attention on 3; layer 0 dense, MoE on 1 to 3 with the release's three SwiGLU-limit
classes), random weights in the release's names and stored dtypes (tests/test_lingsante_describe.py's TINY and
`release_tensors` at its gain, ENG-595), through the description itself (engine/models/lingsante/describe.py) and
its host kernel group on the generic runtime. Vocabulary 128 (the generic serving tests' prompts); the rest is TINY.

    config()                           the tiny config (engine/models/lingsante/config.py)
    loaded(perturb=False)              the release in the pack's form (`describe.host_loaded`), bf16
    tensors(loaded)                    every tensor it holds, by name (the banks' as experts.<layer>.w13 / w2)
    describe(loaded, max_len)          the served description over it
    family(describe=None, perturb=False, **over)
                                       the description's FAMILY with the tiny loader in place of the pack's
    runtime(loaded=None, max_len=256)  the description on the runtime
    build(perturb=False)               the family suite's driver
"""

from __future__ import annotations

import dataclasses

NEEDS = "host"
#: a weight every row of every call reads: the norm that opens layer 0 (the residual's begin)
PERTURB = "layers.0.input_layernorm.weight"
#: the vocabulary of the generic serving tests (their prompts and their token arithmetic)
VOCAB = 128
#: the experts' gate and up scale of tests/test_lingsante_describe.py's model (its SwiGLU limits fire)
GAIN = 3.0

_CFG = None
_LOADED: dict = {}


def config():
    global _CFG
    if _CFG is None:
        from engine.models.lingsante.config import config_from_dict
        from test_lingsante_describe import TINY
        _CFG = config_from_dict({**TINY, "vocab_size": VOCAB})
    return _CFG


def loaded(perturb: bool = False):
    """The tiny release in the pack's form (cached; one ulp of PERTURB when `perturb`)."""
    if perturb not in _LOADED:
        from engine.models.lingsante import describe as D
        from families.base import one_ulp
        from test_lingsante_describe import release_tensors
        L = D.host_loaded(config(), release_tensors(config(), 0, GAIN))
        if perturb:
            one_ulp(L.W[PERTURB])
        _LOADED[perturb] = L
    return _LOADED[perturb]


def tensors(L) -> dict:
    out = dict(L.W)
    for li, b in L.experts.items():
        out[f"experts.{li}.w13"], out[f"experts.{li}.w2"] = b.w13, b.w2
    return out


def describe(L, max_len: int = 256):
    from engine.models.lingsante import describe as D
    return D.describe(config(), L, "cpu", max_len)


def family(describe=None, perturb: bool = False, **over):
    """The description's own record (describe.FAMILY) with the tiny model's loader; `describe(loaded, max_len)` in
    place of the served description where a test hands one in."""
    from engine.models.lingsante import describe as D
    fn = describe or globals()["describe"]

    def load(path, device, log):
        return config(), loaded(perturb), {"total_s": 0.0}

    def desc(cfg, L, device, max_len):
        return fn(L, max_len)
    return dataclasses.replace(D.FAMILY, **{"load": load, "describe": desc, **over})


def runtime(L=None, max_len: int = 256):
    from engine.methods.passes.runtime import Runtime
    return Runtime(describe(loaded() if L is None else L, max_len), "cpu", max_len)


def build(perturb: bool = False):
    from families.runtime import RuntimeDriver
    return RuntimeDriver("lingsante", runtime(loaded(perturb)), 128)
