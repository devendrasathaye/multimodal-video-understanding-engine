"""FastAPI application factory and health endpoint."""

from uuid import uuid4

import structlog
from fastapi import FastAPI, Request, Response
from pydantic import BaseModel

from video_ai import __version__
from video_ai.api.routes.videos import router as videos_router
from video_ai.api.ui import router as ui_router
from video_ai.config import Settings, get_settings
from video_ai.indexing.embedders import CLIPEmbedder
from video_ai.indexing.pipeline import IndexingPipeline
from video_ai.ingestion.manifest import ManifestStore
from video_ai.ingestion.service import IngestionService
from video_ai.logging import configure_logging, get_logger
from video_ai.pipeline import ExtractionRunner
from video_ai.reasoning.qa import GroundedQAService

logger = get_logger(__name__)


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: str
    version: str
    environment: str


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    resolved_settings = settings or get_settings()
    configure_logging(
        log_level=resolved_settings.log_level,
        log_json=resolved_settings.log_json,
    )

    application = FastAPI(
        title=resolved_settings.app_name,
        version=__version__,
    )
    manifest_store = ManifestStore(resolved_settings.data_dir)
    vision_embedder = (
        CLIPEmbedder(model_name=resolved_settings.vision_embedding_model)
        if resolved_settings.enable_visual_indexing
        else None
    )
    indexing_pipeline = IndexingPipeline(
        resolved_settings,
        vision_embedder=vision_embedder,
    )
    extraction_runner = ExtractionRunner(
        resolved_settings,
        manifest_store=manifest_store,
        indexing_pipeline=indexing_pipeline,
    )
    qa_service = GroundedQAService(
        resolved_settings,
        indexing_pipeline=indexing_pipeline,
    )

    application.state.settings = resolved_settings
    application.state.manifest_store = manifest_store
    application.state.ingestion_service = IngestionService(
        resolved_settings,
        manifest_store=manifest_store,
    )
    application.state.indexing_pipeline = indexing_pipeline
    application.state.extraction_runner = extraction_runner
    application.state.qa_service = qa_service

    @application.middleware("http")
    async def request_context_middleware(request: Request, call_next) -> Response:
        request_id = request.headers.get("X-Request-ID") or str(uuid4())
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        try:
            response = await call_next(request)
        finally:
            structlog.contextvars.clear_contextvars()
        response.headers["X-Request-ID"] = request_id
        return response

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        """Return service health and runtime metadata."""
        logger.debug("health_check")
        return HealthResponse(
            status="ok",
            version=__version__,
            environment=resolved_settings.environment,
        )

    application.include_router(ui_router)
    application.include_router(videos_router)

    return application


app = create_app()
