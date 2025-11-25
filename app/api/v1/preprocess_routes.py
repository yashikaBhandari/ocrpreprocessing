from fastapi import APIRouter, HTTPException, Path, Request, Body
from typing import List, Dict, Any
from app.models.pipeline import PipelineDocument
from app.models.common import PyObjectId
from app.services.pipeline.service import PipelineService
from app.services.intelligent_preprocessing_service import IntelligentPreprocessingService

router = APIRouter(prefix="/v1/preprocess", tags=["Document Processing"])

@router.get("/llm", summary="Get default pipeline configuration")
async def get_default_pipeline_config() -> List[Dict]:
    return PipelineService.get_default_config()


@router.post("/{file_id}", summary="Run dynamic image pipeline")
async def process_document(
    file_id: PyObjectId = Path(..., description="ID of the uploaded file"),
    config: List[Dict[str, Any]] = Body(..., description="Pipeline step configuration list"),
    request: Request = None
):
    """
    Accepts a dynamic JSON config and processes the document through the pipeline.
    Returns list of output file paths.
    """
    return await PipelineService.run_step_pipeline(file_id, config, request)


@router.get("/pipelines/{file_id}", response_model=List[Dict])
async def get_pipelines_by_file_id(
    file_id: PyObjectId = Path(..., description="ID of the associated file")
):
    return await PipelineService.get_pipelines_by_file_id(file_id)


@router.get("/pipeline/{pipeline_id}", summary="Get full pipeline by ID")
async def get_pipeline_by_id(
    pipeline_id: PyObjectId = Path(..., description="ID of the pipeline")
):
    return await PipelineService.get_pipeline_by_id(pipeline_id)


@router.post("/intelligent/{file_id}", summary="Run intelligent connected pipeline with auto-detection")
async def process_document_intelligent(
    file_id: PyObjectId = Path(..., description="ID of the uploaded file"),
    request: Request = None
):
    """
    Intelligent preprocessing pipeline with:
    - Connected stages (output → input)
    - Auto-threshold detection
    - Smart decision making (only applies when needed)
    - Text-aware deskew
    - Adaptive enhancement
    
    Returns detailed report with decisions and reasoning.
    """
    return await IntelligentPreprocessingService.run_intelligent_pipeline(file_id, request)