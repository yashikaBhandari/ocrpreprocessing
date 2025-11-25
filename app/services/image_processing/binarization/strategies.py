import cv2
import numpy as np
from typing import Dict, Any
from .base import BinarizationStrategy


class AdaptiveBinarization(BinarizationStrategy):
    def apply(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        block_size = params.get("block_size", 15)
        C = params.get("C", 10)

        if block_size % 2 == 0 or block_size < 3:
            raise ValueError("Block size must be an odd integer >= 3.")

        gray = self._to_grayscale(image)
        return cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            C
        )

    @staticmethod
    def _to_grayscale(image: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image


class OtsuBinarization(BinarizationStrategy):
    def apply(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        gray = self._to_grayscale(image)
        _, binary = cv2.threshold(
            gray, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        return binary

    @staticmethod
    def _to_grayscale(image: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
