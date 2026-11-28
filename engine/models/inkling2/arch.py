"""The inkling2 family's entry in the model registry (`engine/models/__init__.py` discovers it)."""

from engine.models import Arch, register
from engine.models.inkling2.spec import SERVE_SPEC

ARCH = register(Arch(
    name="inkling2",
    architectures=("Inkling2LoopForConditionalGeneration", "Inkling2ForConditionalGeneration",
                   "Inkling2LoopForCausalLM", "Inkling2ForCausalLM"),
    model_types=("inkling2_loop", "inkling2", "inkling2_text"),
    config="engine.models.inkling2.config:load_inkling2_config",
    engine="engine.methods.serving.serving:Serving",
    package="models/inkling2",
    serve="engine.models.inkling2.describe:serve",
    manifest="engine.models.inkling2.describe:manifest",
    spec=SERVE_SPEC,
))
