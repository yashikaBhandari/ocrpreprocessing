from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from app.api.v1.preprocess_routes import router as preprocess_router
from app.api.v1.file_routes import router as file_router

from app.core.settings import settings

from app.core.database import init_mongo

app = FastAPI(
    title="Image Preprocessing API",
    description="Upload an image and run it through a configurable processing pipeline.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

@app.on_event("startup")
async def startup_event():
    await init_mongo()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-disposition"], 
)

app.include_router(preprocess_router)
app.include_router(file_router)

# Serve static files (processed images)
app.mount("/files", StaticFiles(directory=Path(settings.storage)), name="files")

# Serve web application
app.mount("/", StaticFiles(directory="webapp", html=True), name="webapp")