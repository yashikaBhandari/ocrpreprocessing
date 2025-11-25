import numpy as np
from typing import Dict, Any
from .base import DenoiseStrategy


class Denoiser:
    def __init__(self, strategy: DenoiseStrategy):
        self._strategy = strategy

    def apply(self, image: np.ndarray, params: Dict[str, Any] = {}) -> np.ndarray:
        if image is None or not isinstance(image, np.ndarray):
            raise ValueError("Invalid input image for denoising.")
        return self._strategy.apply(image, params)
