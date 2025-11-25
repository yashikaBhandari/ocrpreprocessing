from abc import ABC, abstractmethod
import numpy as np
from typing import Dict, Any


class DerasterizationComponent(ABC):
    """Interface for derasterization components."""

    @abstractmethod
    def apply(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        pass


class BaseDerasterizer(DerasterizationComponent):
    """Default no-op processor."""

    def apply(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        return image


class DerasterizerDecorator(DerasterizationComponent):
    """Decorator base class."""

    def __init__(self, component: DerasterizationComponent):
        self._component = component

    def apply(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        return self._component.apply(image, params)
