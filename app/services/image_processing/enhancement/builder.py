from .base import BaseEnhancer, EnhancementComponent
from .contrast import ContrastEnhancer
from .sharpening import (
    SharpenEnhancer,
    UnsharpMaskSharpening,
    LaplacianSharpening
)


class EnhancementBuilder:
    @staticmethod
    def from_config(config: dict) -> EnhancementComponent:
        enhancer: EnhancementComponent = BaseEnhancer()

        if config.get("apply_contrast", False):
            enhancer = ContrastEnhancer(enhancer)

        if config.get("apply_sharpen", False):
            method = config.get("sharpening_method", "unsharp_mask").lower()

            strategy_map = {
                "unsharp_mask": UnsharpMaskSharpening(),
                "laplacian": LaplacianSharpening()
            }

            strategy = strategy_map.get(method)
            if not strategy:
                raise ValueError(f"Unsupported sharpening method: {method}")

            enhancer = SharpenEnhancer(enhancer, strategy)

        return enhancer
