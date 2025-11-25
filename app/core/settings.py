import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    storage: str
    upload_dir: str
    processed_dir: str
    mongo_uri: str
    mongo_db: str
    # Thresholds for intelligent processing (degrees)
    # Minimum angle (degrees) required for text-aware deskew to apply
    deskew_text_threshold: float = 3.0
    # Minimum angle (degrees) required for global deskew to apply
    deskew_global_threshold: float = 5.0
    # Whether to run a quick OCR-based verification before applying deskew
    # If enabled, the pipeline will perform a fast OCR on the original and
    # on the rotated image and only apply rotation when OCR metrics improve
    deskew_verify_improvement: bool = False
    # Minimum improvement in mean confidence (percentage points) to accept deskew
    deskew_min_confidence_gain: float = 2.0
    # Minimum increase in word count to accept deskew
    deskew_min_word_gain: int = 2

    class Config:
        env_file = ".env"

    def ensure_directories(self):
        os.makedirs(self.upload_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)


# Create settings and ensure directories exist
settings = Settings()
settings.ensure_directories()
