from datetime import datetime
from typing import Any, Dict, List
from fastapi import Request, HTTPException
from pathlib import Path as FilePath
from app.models.file import File as FileDocument
from app.models.common import PyObjectId
from app.core.settings import settings
from app.services.pipeline.runner import DynamicImagePipelineRunner
from app.services.format_converters.pdf_converter import pdf_to_images
from app.models.pipeline import PipelineDocument, PageStepResult

import mimetypes


class PipelineService:
    @staticmethod
    async def run_step_pipeline(
        file_id: PyObjectId,
        config: List[Dict[str, Any]],
        request: Request
    ) -> Dict[str, Any]:
        file_doc = await FileDocument.get(file_id)
        if not file_doc:
            raise HTTPException(status_code=404, detail="File not found")

        file_path = FilePath(file_doc.filepath)
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="File missing on disk")

        output_dir = FilePath(settings.processed_dir) / str(file_id)
        output_dir.mkdir(parents=True, exist_ok=True)

        is_pdf = file_doc.filename.lower().endswith(".pdf") or mimetypes.guess_type(file_path)[0] == "application/pdf"

        image_paths: List[FilePath]
        if is_pdf:
            image_paths = pdf_to_images(
                pdf_path=file_path,
                image_format="png",
                output_root_dir=output_dir,
                dpi=300
            )
            if not image_paths:
                raise HTTPException(status_code=500, detail="PDF conversion failed or returned no pages.")
        else:
            image_paths = [file_path]

        all_pages = {}
        total_duration = 0
        base_url = str(request.base_url)

        for idx, img_path in enumerate(image_paths):
            page_output_dir = output_dir / f"page_{idx + 1}"
            page_output_dir.mkdir(parents=True, exist_ok=True)

            runner = DynamicImagePipelineRunner(config, page_output_dir, base_url=base_url)
            result = runner.run_on_file(img_path)

            total_duration += result["final_result"]["duration_ms"]
            all_pages[idx + 1] = result
            
        pipeline_doc = PipelineDocument(
        file_id=file_doc.id,
        created_at=datetime.utcnow(),
        status="completed",
        results=all_pages,
        metrics={
            "total_duration": total_duration,
            "steps_per_page": len(config),
            "total_steps": len(image_paths) * len(config),
            "pages_processed": len(image_paths),
            "errors": 0,
            "success": len(image_paths)
        },
        metadata={"client_ip": request.client.host if request.client else None}
        )

        inserted_doc = await pipeline_doc.insert()
        
        return {
            "pipeline_id": str(inserted_doc.id),
            "status": "success"
        }

    @staticmethod
    async def get_pipelines_by_file_id(file_id: PyObjectId) -> List[Dict]:
        pipelines = await PipelineDocument.find(PipelineDocument.file_id == file_id).sort("-created_at").to_list()

        if not pipelines:
            raise HTTPException(status_code=404, detail=f"No pipelines found for file_id: {file_id}")

        # Return summary per pipeline
        return [
            {
                "pipeline_id": str(pipeline.id),
                "created_at": pipeline.created_at,
                "steps": len(pipeline.results),
                "status": pipeline.status,
            }
            for pipeline in pipelines
        ]
        
    @staticmethod
    async def get_pipeline_by_id(pipeline_id: PyObjectId) -> Dict:
        pipeline = await PipelineDocument.get(pipeline_id)
        if not pipeline:
            raise HTTPException(status_code=404, detail="Pipeline not found")

        pipeline_dict = pipeline.dict(by_alias=True)
    
        # Ensure ObjectId fields are converted to strings
        pipeline_dict["file_id"] = str(pipeline_dict["file_id"])
        pipeline_dict["_id"] = str(pipeline_dict["_id"])  # just in case

        return pipeline_dict

    @staticmethod
    def get_default_config() -> List[Dict]:
        return [
            {
                "step": "derasterize",
                "params": {
                    "remove_watermark": "true",
                    "remove_gridlines": "true",
                    "remove_stamps": "true"
                }
            },
            {
                "step": "orientation",
                "params": {
                    "max_skew": 90.0
                }
            },
            {
                "step": "denoise",
                "params": {
                    "method": "bilateral",
                    "kernel_size": 3
                }
            },
            {
                "step": "enhance",
                "params": {
                    "sharpen": "true",
                    "contrast": "true",
                    "sharpening_method": "unsharp_mask",
                    "amount": 2.0,
                    "clip_limit": 3.0,
                    "tile_grid_size": [8, 8]
                }
            },
            {
                "step": "binarize",
                "params": {
                    "method": "adaptive",
                    "block_size": 21,
                    "C": 10
                }
            }
        ]
