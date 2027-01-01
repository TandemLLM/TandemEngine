"""The `minicpm_o` family's entry in the model registry (`engine/models/__init__.py` discovers it)."""

from engine.models import Arch, register
from engine.models.adapter import ServeSpec

ARCH = register(Arch(
    name="minicpm_o",
    architectures=("MiniCPMO",),
    model_types=("minicpmo",),
    config="engine.models.minicpm_o.config:load_minicpm_o_config",
    engine="engine.models.minicpm_o.engine:MiniCPMOEngine",
    package="models/minicpm_o",
    serve="engine.models.minicpm_o.serving:serve",
    manifest="engine.models.minicpm_o.serving:manifest",
    rank=6,
    spec=ServeSpec(side_slots=True),
    uses=(
        "engine/models/flashnext/engine.py",
        "engine/models/flashnext/load.py",
        "engine/models/flashnext/ref.py",
        "engine/models/flashnext/vision.py",
        "engine/models/flashnext/config.py",
        "engine/models/flashnext/pack.py",
        "engine/models/flashnext/ple.py",
        "engine/models/flashnext/serving.py",
        "engine/models/flashnext/knobs.py",
    ),
))
