from fastapi import APIRouter, UploadFile, File, HTTPException, Request
import logging

from app.schemas.file import FileMeta
from app.models.common import PyObjectId
from app.services.files.file_service import FileService
from app.utils.security import sanitize_filename

router = APIRouter(prefix="/v1/files", tags=["Files"])
logger = logging.getLogger(__name__)


@router.post("/upload", response_model=FileMeta)
async def upload_file(request: Request, file: UploadFile = File(...)):
    try:
        filename = sanitize_filename(file.filename)
        file_doc = await FileService.save_file(request, file, filename)
        return file_doc
    except Exception as e:
        logger.exception("File upload failed")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/", response_model=list[FileMeta])
async def list_files():
    return await FileService.list_files()


@router.get("/{file_id}", response_model=FileMeta)
async def get_file_metadata(file_id: PyObjectId):
    return await FileService.get_metadata(file_id)


@router.get("/{file_id}/download")
async def download_file(file_id: PyObjectId):
    return await FileService.download_file(file_id)


@router.put("/{file_id}", response_model=FileMeta)
async def update_file(request: Request, file_id: PyObjectId, file: UploadFile = File(...)):
    return await FileService.update_file(request, file_id, file)


@router.delete("/{file_id}")
async def delete_file(file_id: PyObjectId):
    return await FileService.delete_file(file_id)


