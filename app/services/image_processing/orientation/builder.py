from .base import OrientationComponent, BaseOrientationProcessor
from .processors import OrientationFixer, DeskewProcessor


class OrientationBuilder:
    @staticmethod
    def from_config(config: dict) -> OrientationComponent:
        processor: OrientationComponent = BaseOrientationProcessor()

        if config.get("apply_rotation", True):
            processor = OrientationFixer(processor)

        if config.get("apply_deskew", True):
            processor = DeskewProcessor(processor)

        return processor
