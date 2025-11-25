from abc import ABC, abstractmethod
import numpy as np
from typing import Dict, Any


class DenoiseStrategy(ABC):
    """Abstract base class for denoising strategies."""

    @abstractmethod
    def apply(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        pass
