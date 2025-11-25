"""
Intelligent Preprocessing Service
Connects the intelligent pipeline to the FastAPI backend
"""

from datetime import datetime
from typing import Any, Dict
from fastapi import Request, HTTPException
from pathlib import Path as FilePath
import cv2
import logging

from app.models.file import File as FileDocument
from app.models.pipeline import PipelineDocument
from app.models.common import PyObjectId
from app.core.settings import settings
from app.services.intelligent_pipeline import IntelligentPipeline
from app.services.format_converters.pdf_converter import pdf_to_images
import mimetypes

logger = logging.getLogger(__name__)


class IntelligentPreprocessingService:
    """Service for intelligent preprocessing with auto-detection"""
    
    @staticmethod
    async def run_intelligent_pipeline(
        file_id: PyObjectId,
        request: Request
    ) -> Dict[str, Any]:
        """
        Run intelligent preprocessing pipeline on file
        
        Args:
            file_id: ID of uploaded file
            request: FastAPI request for base URL
            
        Returns:
            Dictionary with pipeline_id and status
        """
        # Get file document
        file_doc = await FileDocument.get(file_id)
        if not file_doc:
            raise HTTPException(status_code=404, detail="File not found")
        
        file_path = FilePath(file_doc.filepath)
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="File missing on disk")
        
        # Setup output directory
        output_dir = FilePath(settings.processed_dir) / str(file_id)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Check if PDF
        is_pdf = file_doc.filename.lower().endswith(".pdf") or \
                 mimetypes.guess_type(file_path)[0] == "application/pdf"
        
        # Convert PDF to images if needed
        image_paths = []
        if is_pdf:
            image_paths = pdf_to_images(
                pdf_path=file_path,
                image_format="png",
                output_root_dir=output_dir,
                dpi=400  # Increased from 300 for better OCR accuracy
            )
            if not image_paths:
                raise HTTPException(
                    status_code=500,
                    detail="PDF conversion failed or returned no pages"
                )
        else:
            image_paths = [file_path]
        
        # Initialize intelligent pipeline
        pipeline = IntelligentPipeline()
        
        # Process each page
        all_pages = {}
        total_duration = 0
        base_url = str(request.base_url) if request else "http://localhost:8000"
        
        for idx, img_path in enumerate(image_paths):
            page_num = idx + 1
            logger.info(f"Processing page {page_num}/{len(image_paths)}...")
            
            # Read image
            image = cv2.imread(str(img_path))
            if image is None:
                logger.error(f"Failed to read image: {img_path}")
                continue
            
            # Run intelligent pipeline
            start_time = datetime.utcnow()
            processed_image, report = pipeline.process(image)
            end_time = datetime.utcnow()
            
            duration_ms = (end_time - start_time).total_seconds() * 1000
            total_duration += duration_ms
            
            # Save processed image
            page_output_dir = output_dir / f"page_{page_num}"
            page_output_dir.mkdir(parents=True, exist_ok=True)
            
            output_filename = f"processed_page_{page_num}.png"
            output_path = page_output_dir / output_filename
            # Use PNG compression level 1 (fast, minimal compression) to preserve quality
            cv2.imwrite(str(output_path), processed_image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            
            # Build result URL
            relative_path = output_path.relative_to(settings.storage)
            result_url = f"{base_url}files/{relative_path}"
            
            # Build page result
            all_pages[page_num] = {
                "page_number": page_num,
                "input_image": str(img_path.name),
                "output_image": result_url,
                "processing_time_ms": duration_ms,
                "report": report,
                "stages_applied": report['total_applied'],
                "decisions": report['decisions'],
                "processing_log": report['processing_log']
            }
            
            logger.info(f"Page {page_num} completed: {report['total_applied']} stages applied")
        
        # Create pipeline document
        pipeline_doc = PipelineDocument(
            file_id=file_doc.id,
            created_at=datetime.utcnow(),
            status="completed",
            results=all_pages,
            metrics={
                "total_duration": total_duration,
                "pages_processed": len(image_paths),
                "avg_stages_per_page": sum(
                    page_data['stages_applied'] 
                    for page_data in all_pages.values()
                ) / len(all_pages) if all_pages else 0,
                "pipeline_type": "intelligent_auto_detect",
                "errors": 0,
                "success": len(image_paths)
            },
            metadata={
                "client_ip": request.client.host if request and request.client else None,
                "pipeline_version": "intelligent_v1",
                "features": [
                    "auto_threshold_detection",
                    "connected_stages",
                    "text_aware_deskew",
                    "adaptive_enhancement",
                    "intelligent_decision_making"
                ]
            }
        )
        
        # Save to database
        inserted_doc = await pipeline_doc.insert()
        
        logger.info(f"Pipeline completed: {total_duration:.1f}ms for {len(image_paths)} pages")
        
        return {
            "pipeline_id": str(inserted_doc.id),
            "status": "success",
            "pages_processed": len(image_paths),
            "total_duration_ms": total_duration,
            "message": "Intelligent preprocessing completed successfully"
        }
