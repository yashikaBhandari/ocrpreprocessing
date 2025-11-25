from beanie import Document
from datetime import datetime
from typing import List, Optional, Dict, Any, Union
from pydantic import BaseModel, Field
from app.models.common import PyObjectId
from bson import ObjectId


class PageStepResult(BaseModel):
    step: str
    status: str
    duration_ms: int
    result_url: str
    param_count: int
    meta: Optional[Dict[str, Any]] = None


class PipelineDocument(Document):
    id: PyObjectId = Field(default_factory=PyObjectId, alias="_id")
    file_id: PyObjectId
    created_at: datetime = Field(default_factory=datetime.utcnow)
    status: str = "queued"
    results: Optional[Dict[int, Any]] = None 
    metrics: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, Any]] = None

    class Settings:
        name = "pipelines"

    model_config = {
        "arbitrary_types_allowed": True,
        "populate_by_name": True,
        "from_attributes": True,
        "json_encoders": {
            ObjectId: str
        }
    }
