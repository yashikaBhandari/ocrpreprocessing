from abc import ABC, abstractmethod
import numpy as np
from typing import Dict, Any


class EnhancementComponent(ABC):
    @abstractmethod
    def apply(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        pass


class BaseEnhancer(EnhancementComponent):
    def apply(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        return image
