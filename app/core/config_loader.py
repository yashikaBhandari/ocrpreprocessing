import json
from pathlib import Path
from typing import Optional, List, Dict

DEFAULT_PIPELINE_PATH = Path("app/core/sample_pipeline.json")

def load_pipeline_config(json_path: Optional[str] = None) -> List[Dict]:
    path = Path(json_path) if json_path else DEFAULT_PIPELINE_PATH

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {json_path}")
    with open(path, "r") as f:
        return json.load(f)
