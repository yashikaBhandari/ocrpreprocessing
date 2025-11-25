from abc import ABC, abstractmethod
import numpy as np
from typing import Dict, Any


class OrientationComponent(ABC):
    @abstractmethod
    def apply(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        pass


class BaseOrientationProcessor(OrientationComponent):
    def apply(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        return image
