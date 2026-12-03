"""The `minicpm5_moe` family's entry in the model registry (`engine/models/__init__.py` discovers it)."""

from engine.models import Arch, register
from engine.models.minicpm5_moe.config import ARCHITECTURES, FAMILY_TYPES
from engine.models.minicpm5_moe.spec import SERVE_SPEC

ARCH = register(Arch(
    name="minicpm5_moe",
    architectures=ARCHITECTURES,
    model_types=FAMILY_TYPES,
    config="engine.models.minicpm5_moe.config:load_minicpm5_config",
    engine="engine.methods.serving.serving:Serving",
    package="models/minicpm5_moe",
    serve="engine.models.minicpm5_moe.describe:serve",
    manifest="engine.models.minicpm5_moe.describe:manifest",
    spec=SERVE_SPEC,
))
