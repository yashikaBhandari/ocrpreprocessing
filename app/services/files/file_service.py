import aiofiles
import uuid
import mimetypes

from pathlib import Path
from fastapi import UploadFile, HTTPException, Request
from fastapi.responses import FileResponse

from app.core.settings import settings
from app.models.file import File as FileDocument
from app.schemas.file import FileMeta
from app.models.common import PyObjectId


class FileService:

    @staticmethod
    async def save_file(request: Request, file: UploadFile, original_filename: str) -> FileMeta:
        upload_dir = Path(settings.upload_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)

        # Extract file extension
        ext = Path(original_filename).suffix or mimetypes.guess_extension(file.content_type) or ""
        unique_filename = f"{uuid.uuid4().hex}{ext}"
        file_path = upload_dir / unique_filename

        async with aiofiles.open(file_path, "wb") as buffer:
            content = await file.read()
            await buffer.write(content)

        # Create document with original filename for user-friendliness
        file_doc = FileDocument(
            filename=original_filename,
            filepath=str(file_path),
            content_type=file.content_type,
            size=file_path.stat().st_size,
        )

        await file_doc.create()

        # Generate proper download path using the file's DB ID
        file_doc.download_path = str(request.url_for("download_file", file_id=str(file_doc.id)))
        await file_doc.save()

        return file_doc
    
    
    @staticmethod
    async def list_files() -> list[FileMeta]:
        files = await FileDocument.find_all().to_list()
        return [FileMeta.model_validate(f) for f in files]

    @staticmethod
    async def download_file(file_id: PyObjectId) -> FileResponse:
        file_doc = await FileDocument.get(file_id)
        if not file_doc:
            raise HTTPException(status_code=404, detail="File not found in database")

        file_path = Path(file_doc.filepath)
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="File not found on disk")

        return FileResponse(path=file_path, filename=file_doc.filename, media_type=file_doc.content_type)

    @staticmethod
    async def update_file(request: Request, file_id: PyObjectId, file: UploadFile) -> FileMeta:
        file_doc = await FileDocument.get(file_id)
        if not file_doc:
            raise HTTPException(status_code=404, detail="File not found")

        path = Path(file_doc.filepath)
        async with aiofiles.open(path, "wb") as buffer:
            content = await file.read()
            await buffer.write(content)

        file_doc.content_type = file.content_type
        file_doc.size = path.stat().st_size
        file_doc.updated_at = file_doc.updated_at or file_doc.uploaded_at

        await file_doc.save()
        return file_doc

    @staticmethod
    async def delete_file(file_id: PyObjectId) -> dict:
        file_doc = await FileDocument.get(file_id)
        if not file_doc:
            raise HTTPException(status_code=404, detail="File not found")

        path = Path(file_doc.filepath)
        if path.exists():
            path.unlink()

        await file_doc.delete()
        return {"message": f"🗑️ File '{file_doc.filename}' deleted."}

    @staticmethod
    async def get_metadata(file_id: PyObjectId) -> FileMeta:
        file_doc = await FileDocument.get(file_id)
        if not file_doc:
            raise HTTPException(status_code=404, detail="File not found")
        return file_doc
