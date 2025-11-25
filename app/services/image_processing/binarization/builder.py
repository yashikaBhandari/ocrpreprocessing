from typing import Dict, Any
from .strategies import AdaptiveBinarization, OtsuBinarization
from .binarizer import Binarizer


class BinarizationBuilder:
    """Factory/Builder for Binarizer objects from config."""

    _strategy_map = {
        "adaptive": AdaptiveBinarization,
        "otsu": OtsuBinarization,
    }

    @staticmethod
    def from_config(config: Dict[str, Any]) -> Binarizer:
        method = config.get("method")
        if not method:
            raise ValueError("Missing 'method' in config.")

        strategy_cls = BinarizationBuilder._strategy_map.get(method.lower())
        if not strategy_cls:
            raise ValueError(f"Unsupported binarization method: {method}")

        strategy = strategy_cls()
        return Binarizer(strategy)
