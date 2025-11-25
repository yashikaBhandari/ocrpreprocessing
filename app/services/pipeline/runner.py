import cv2
import time
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
from app.services.pipeline.registry import STEP_BUILDERS
from urllib.parse import urljoin
from app.core.settings import settings
import logging

logger = logging.getLogger(__name__)


class DynamicImagePipelineRunner:
    def __init__(self, config: List[Dict[str, Any]], output_dir: Path, base_url: str):
        self.config = config
        self.output_dir = output_dir 
        self.base_url = base_url.rstrip("/")
        self.storage = Path(settings.storage)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run_on_file(self, input_path: Path) -> Dict[str, Any]:
        image = cv2.imread(str(input_path))
        if image is None:
            raise ValueError(f"Failed to load image: {input_path}")

        current_image = image
        original_image = image.copy()
        steps_result = []
        success_count = 0
        start_time = time.time()

        for i, step_config in enumerate(self.config):
            step_name = step_config.get("step")
            params = step_config.get("params", {})
            step_start = time.time()

            try:
                builder_fn = STEP_BUILDERS.get(step_name)
                if not builder_fn:
                    raise ValueError(f"Unsupported step: {step_name}")

                processor = builder_fn(params)
                current_image = processor.apply(current_image, params)

                step_filename = f"{i+1:02d}_{step_name}.png"
                output_path = self.output_dir / step_filename
                cv2.imwrite(str(output_path), current_image)
                
                relative_path = output_path.relative_to(self.storage)
            
                steps_result.append({
                    "step": step_name,
                    "status": "success",
                    "duration_ms": int((time.time() - step_start) * 1000),
                    "result_url": urljoin(self.base_url + "/", f"files/{relative_path}"),
                    "param_count": len(params),
                    "meta": {}
                })
                success_count += 1

            except Exception as e:
                steps_result.append({
                    "step": step_name,
                    "status": "failed",
                    "duration_ms": int((time.time() - step_start) * 1000),
                    "result_url": None,
                    "param_count": len(params),
                    "meta": {"error": str(e)}
                })

        # Save final output as "processed.png"
        final_image_path = self.output_dir / "processed.png"
        cv2.imwrite(str(final_image_path), current_image)
        total_duration = int((time.time() - start_time) * 1000)

        return {
            "original_file_url": urljoin(self.base_url + "/", f"files/{input_path.relative_to(self.storage)}"),
            "steps": steps_result,
            "final_result": {
                "result_url": urljoin(self.base_url + "/", f"files/{self.output_dir.relative_to(self.storage)}/processed.png"),
                "duration_ms": total_duration
            },
            "summary": {
                "total_steps": len(self.config),
                "successful_steps": success_count,
                "processing_time": total_duration
            }
        }