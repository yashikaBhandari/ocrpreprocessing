# schemas/file_meta.py
from pydantic import BaseModel
from datetime import datetime
from typing import Optional
from app.models.common import PyObjectId # Import PyObjectId

class FileMeta(BaseModel):
    id: PyObjectId  # Change type to PyObjectId
    filename: str
    content_type: Optional[str]
    size: Optional[int]
    uploaded_at: datetime
    updated_at: Optional[datetime]
    download_path: str

    model_config = {
        "from_attributes": True,
        "arbitrary_types_allowed": True # Add this to allow PyObjectId
    }