from .base import BaseDerasterizer
from .decorators import WatermarkRemover, GridlineRemover, StampRemover


class DerasterizerBuilder:
    @staticmethod
    def from_config(config: dict):
        processor = BaseDerasterizer()

        if config.get("remove_watermark", False):
            processor = WatermarkRemover(processor)

        if config.get("remove_gridlines", False):
            processor = GridlineRemover(processor)

        if config.get("remove_stamps", False):
            processor = StampRemover(processor)

        return processor
