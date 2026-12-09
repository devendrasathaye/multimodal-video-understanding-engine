"""Video ingestion and job endpoints."""

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status
from pydantic import BaseModel

from video_ai.ingestion.models import (
    AuthorizationMetadata,
    MediaMetadata,
    PipelineStage,
    StageRecord,
)
from video_ai.ingestion.service import IngestionError, IngestionService

router = APIRouter(prefix="/videos", tags=["videos"])


class VideoIngestResponse(BaseModel):
    """Response returned after registering and preprocessing a video."""

    media_job_id: str
    source_filename: str
    sha256: str
    media_metadata: MediaMetadata
    stages: dict[PipelineStage, StageRecord]


def _get_ingestion_service(request: Request) -> IngestionService:
    return request.app.state.ingestion_service


@router.post(
    "",
    response_model=VideoIngestResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_video(
    request: Request,
    file: UploadFile = File(...),  # noqa: B008
    authorized: bool = Form(...),
    rights_holder: str | None = Form(default=None),
    license_type: str = Form(default="user_owned"),
    consent_note: str | None = Form(default=None),
    preprocess: bool = Form(default=True),
) -> VideoIngestResponse:
    """Upload an authorized video file, create a job manifest, and extract raw streams."""
    service = _get_ingestion_service(request)
    content = await file.read()
    auth = AuthorizationMetadata(
        authorized=authorized,
        rights_holder=rights_holder,
        license_type=license_type,
        consent_note=consent_note,
    )

    try:
        manifest = service.ingest_bytes(
            filename=file.filename or "upload.mp4",
            content=content,
            authorization=auth,
            preprocess=preprocess,
        )
    except IngestionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    assert manifest.media_metadata is not None
    return VideoIngestResponse(
        media_job_id=manifest.media_job_id,
        source_filename=manifest.source_filename,
        sha256=manifest.sha256,
        media_metadata=manifest.media_metadata,
        stages=manifest.stages,
    )
