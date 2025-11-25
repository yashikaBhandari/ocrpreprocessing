# services/pipeline/registry.py

from typing import Any, Dict, Callable

from app.services.image_processing.binarization.builder import BinarizationBuilder
from app.services.image_processing.denoising.builder import DenoiseBuilder
from app.services.image_processing.enhancement.builder import EnhancementBuilder
from app.services.image_processing.derasterization.builder import DerasterizerBuilder
from app.services.image_processing.orientation.builder import OrientationBuilder

# AI-Enhanced Modules
from app.services.image_processing.ai_orientation.builder import AIOrientationBuilder
from app.services.image_processing.ai_deblur.builder import AIDeblurBuilder

STEP_BUILDERS: Dict[str, Callable[[dict], Any]] = {
    "binarize": BinarizationBuilder.from_config,
    "denoise": DenoiseBuilder.from_config,
    "enhance": EnhancementBuilder.from_config,
    "derasterize": DerasterizerBuilder.from_config,
    "orientation": OrientationBuilder.from_config,
    # AI-Enhanced Steps
    "ai_orientation": AIOrientationBuilder.from_config,
    "ai_deblur": AIDeblurBuilder.from_config,
}
