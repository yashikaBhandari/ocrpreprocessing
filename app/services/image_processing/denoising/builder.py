from typing import Dict, Any
from .strategies import (
    GaussianDenoise,
    MedianDenoise,
    BilateralDenoise,
    NLMeansDenoise,
    AdaptiveDenoise
)
from .denoiser import Denoiser


class DenoiseBuilder:
    """Factory to create Denoiser from config."""

    _strategy_map = {
        "gaussian": GaussianDenoise,
        "median": MedianDenoise,
        "bilateral": BilateralDenoise,
        "nlmeans": NLMeansDenoise,
        "adaptive": AdaptiveDenoise
    }

    @staticmethod
    def from_config(config: Dict[str, Any]) -> Denoiser:
        method = config.get("method")
        if not method:
            raise ValueError("Missing 'method' in config.")

        strategy_cls = DenoiseBuilder._strategy_map.get(method.lower())
        if not strategy_cls:
            raise ValueError(f"Unsupported denoising method: {method}")

        strategy = strategy_cls()
        return Denoiser(strategy)
