from beanie import Document
from datetime import datetime
from typing import Optional
from pydantic import Field
from app.models.common import PyObjectId
from bson import ObjectId

class File(Document):
    id: PyObjectId = Field(default_factory=PyObjectId, alias="_id")
    filename: str
    filepath: str
    content_type: Optional[str]
    size: Optional[int]
    uploaded_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: Optional[datetime] = None
    download_path: Optional[str] = None

    class Settings:
        name = "files"

    model_config = {
        "arbitrary_types_allowed": True,
        "populate_by_name": True,
        "from_attributes": True,
        "json_encoders": {ObjectId: str}
    }
