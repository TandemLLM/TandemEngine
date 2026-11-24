"""The bailing_hybrid family's entry in the model registry (engine/models/__init__.py discovers it): LingSante-3.1-air-VL's
text model, served from its description by the generic serving object (ENG-599)."""

from engine.models import Arch, register
from engine.models.lingsante.spec import SPEC

ARCH = register(Arch(
    name="bailing_hybrid",
    architectures=("BailingMoeV3ForCausalLM", "BailingMoeV3VLForConditionalGeneration"),
    model_types=("bailing_hybrid", "bailing_moe_v3_vl"),
    config="engine.models.lingsante.config:load_lingsante_config",
    # no engine class of its own: the description runs on the generic serving object
    engine="engine.methods.serving.serving:Serving",
    package="models/lingsante",
    serve="engine.models.lingsante.describe:serve",
    manifest="engine.models.lingsante.describe:manifest",
    spec=SPEC,
    # LFM2.5's pack reader, expert holder (names.py) and add_rms; Hy4-flash's latent attention and gemv (describe.py)
    uses=("engine/models/lfm2_moe/pack.py", "engine/models/lfm2_moe/load.py", "engine/models/lfm2_moe/kernels.py",
          "engine/models/hy4_flash/kernels.py"),
))
