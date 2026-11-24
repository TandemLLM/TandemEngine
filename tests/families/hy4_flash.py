"""Hy4-flash's tiny model on its engine: tests/test_hy4_engine.py's `tiny()` (fp32, tests/hy4_tiny.py's config and
weights), on the CPU's row pass. Hy4 has no pass over several lanes: each lane verifies alone. The cache state is
`Hy4CacheState`'s."""

from __future__ import annotations

import types

from families.base import Driver, layout, one_ulp

NEEDS = "torch"
#: a weight the row pass reads at every call (`self.w`, the first layer's attention norm)
PERTURB = "layers.0.input_layernorm.weight"


class Hy4Driver(Driver):
    family = "hy4_flash"
    joint_kind = "lone"

    def __init__(self, eng):
        self.eng = eng

    def lane(self):
        return self.eng.new_state()

    def prefill(self, st, tokens):
        import torch
        return self.eng.prefill(torch.tensor(tokens), st, head="last")[-1].float().clone()

    def decode(self, st, token):
        return self.eng.step(int(token), st)[0].float().clone()

    def verify(self, st, tokens, parents):
        lg, _ = self.eng.rows(list(tokens), list(parents), st)
        return lg.float().clone()

    def commit(self, st, path):
        self.eng.commit(st, list(path))

    def state(self, st):
        from engine.models.hy4_flash.serving import Hy4CacheState
        cs = Hy4CacheState(types.SimpleNamespace(st=st))
        return layout(cs.sections(), cs.views(), st.length)

    def length(self, st):
        return st.length


def build(perturb: bool = False) -> Driver:
    import torch
    import tests.test_hy4_engine as TE
    if perturb:
        # a fresh engine (the test module's cached one stays as built)
        kept = TE._T.pop(torch.float32, None)
        cfg, _, eng = TE.tiny()
        TE._T.pop(torch.float32)
        if kept is not None:
            TE._T[torch.float32] = kept
        one_ulp(eng.W[PERTURB])
    else:
        cfg, _, eng = TE.tiny()
    return Hy4Driver(eng)
