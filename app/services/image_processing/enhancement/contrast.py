import cv2
import numpy as np
from typing import Dict, Any
from .base import EnhancementComponent


class ContrastEnhancer(EnhancementComponent):
    def __init__(self, component: EnhancementComponent):
        self._component = component

    def apply(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        tile_grid_size = tuple(params.get("tile_grid_size", (8, 8)))
        clip_limit = params.get("clip_limit", 2.0)

        result = self._component.apply(image, params)
        gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY) if len(result.shape) == 3 else result.copy()

        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        enhanced = clahe.apply(gray)
        return enhanced
