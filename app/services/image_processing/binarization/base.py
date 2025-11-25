from abc import ABC, abstractmethod
import numpy as np
from typing import Dict, Any


class BinarizationStrategy(ABC):
    """Abstract base class for binarization strategies."""

    @abstractmethod
    def apply(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        pass
