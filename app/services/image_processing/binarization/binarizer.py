import numpy as np
from typing import Dict, Any
from .base import BinarizationStrategy

class Binarizer:
    """Applies a binarization strategy to an image."""

    def __init__(self, strategy: BinarizationStrategy):
        self._strategy = strategy

    def apply(self, image: np.ndarray, params: Dict[str, Any] = {}) -> np.ndarray:
        if image is None or not isinstance(image, np.ndarray):
            raise ValueError("Invalid input image.")
        return self._strategy.apply(image, params)
