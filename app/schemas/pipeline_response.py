from pydantic import BaseModel
from typing import List, Dict


class PipelineRunResponse(BaseModel):
    pipeline_id: str
    results: List[Dict[str, str]]
    status: str
    metrics: Dict[str, int]
    duration_ms: int
