import cv2
import numpy as np
from typing import Dict, Any
from abc import ABC, abstractmethod
from .base import EnhancementComponent


class SharpeningStrategy(ABC):
    @abstractmethod
    def sharpen(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        pass


class UnsharpMaskSharpening(SharpeningStrategy):
    def sharpen(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        amount = params.get("amount", 1.5)
        kernel_size = params.get("kernel_size", 5)
        blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
        return cv2.addWeighted(image, 1 + amount, blurred, -amount, 0)


class LaplacianSharpening(SharpeningStrategy):
    def sharpen(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        lap = cv2.Laplacian(image, cv2.CV_64F)
        return cv2.convertScaleAbs(image - 0.7 * lap)


class SharpenEnhancer(EnhancementComponent):
    def __init__(self, component: EnhancementComponent, strategy: SharpeningStrategy):
        self._component = component
        self._strategy = strategy

    def apply(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        result = self._component.apply(image, params)
        return self._strategy.sharpen(result, params)
