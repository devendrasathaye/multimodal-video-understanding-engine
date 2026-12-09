"""Video ingestion, processing, status, deletion, timeline, media preview, and QA endpoints."""

from datetime import datetime
from pathlib import Path
from uuid import UUID

from fastapi import (
    APIRouter,
    BackgroundTasks,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
from pydantic import BaseModel

from video_ai.alignment.builder import AlignmentPipeline
from video_ai.alignment.models import AlignedSegment, UnifiedTimeline
from video_ai.audio.pipeline import AudioExtractionError
from video_ai.indexing.embedders import IndexingError
from video_ai.indexing.models import RetrievalHit
from video_ai.indexing.pipeline import IndexingPipeline
from video_ai.ingestion.manifest import (
    InvalidJobIdError,
    ManifestNotFoundError,
    ManifestStore,
    compute_overall_status,
)
from video_ai.ingestion.models import (
    AuthorizationMetadata,
    MediaMetadata,
    PipelineStage,
    StageRecord,
    StageStatus,
)
from video_ai.ingestion.service import IngestionError, IngestionService
from video_ai.pipeline import ExtractionRunner
from video_ai.reasoning.models import GroundedAnswerResponse, QuestionRequest
from video_ai.reasoning.qa import GroundedQAService, ReasoningError
from video_ai.vision.pipeline import VisionExtractionError
from video_ai.vision.vlm import VLMError

router = APIRouter(prefix="/videos", tags=["videos"])


class VideoIngestResponse(BaseModel):
    """Response returned after registering and preprocessing a video."""

    media_job_id: str
    source_filename: str
    sha256: str
    media_metadata: MediaMetadata
    stages: dict[PipelineStage, StageRecord]


class VideoSummaryItem(BaseModel):
    """Summary metadata for a stored video job."""

    media_job_id: str
    source_filename: str
    overall_status: str
    duration_seconds: float | None = None
    created_at: datetime
    updated_at: datetime


class VideoListResponse(BaseModel):
    """List of stored video jobs."""

    total: int
    jobs: list[VideoSummaryItem]


class VideoProcessResponse(BaseModel):
    """Response returned after running or queuing extraction, alignment, and indexing."""

    media_job_id: str
    queued: bool = False
    segment_count: int = 0
    chunk_count: int = 0
    stages: dict[PipelineStage, StageRecord]


class VideoStatusResponse(BaseModel):
    """Stage-by-stage progress and processing errors for a video job."""

    media_job_id: str
    overall_status: str
    source_filename: str
    created_at: datetime
    updated_at: datetime
    stages: dict[PipelineStage, StageRecord]
    errors: dict[PipelineStage, str]


class VideoDeleteResponse(BaseModel):
    """Confirmation returned after deleting a video and its derived artefacts."""

    media_job_id: str
    deleted: bool


class SegmentSearchResponse(BaseModel):
    """Response returned when querying or filtering segments on a video timeline."""

    media_job_id: str
    query: str | None = None
    total: int
    hits: list[RetrievalHit] = []
    segments: list[AlignedSegment] = []


def _get_ingestion_service(request: Request) -> IngestionService:
    return request.app.state.ingestion_service


def _get_manifest_store(request: Request) -> ManifestStore:
    return request.app.state.manifest_store


def _get_indexing_pipeline(request: Request) -> IndexingPipeline:
    return request.app.state.indexing_pipeline


def _get_extraction_runner(request: Request) -> ExtractionRunner:
    return request.app.state.extraction_runner


def _get_qa_service(request: Request) -> GroundedQAService:
    return request.app.state.qa_service


def _resolve_job_file_or_404(job_dir: Path, target: Path, label: str) -> Path:
    resolved_root = job_dir.resolve()
    resolved_target = target.resolve()
    if not resolved_target.is_relative_to(resolved_root) or not resolved_target.is_file():
        raise HTTPException(status_code=404, detail=f"{label} file not found.")
    return resolved_target


def _load_timeline_or_404(store: ManifestStore, job_id: str) -> UnifiedTimeline:
    try:
        store.load(job_id)
    except InvalidJobIdError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ManifestNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Video job '{job_id}' not found.") from exc

    timeline_path = AlignmentPipeline.artefact_path(store.job_dir(job_id))
    if not timeline_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Timeline has not been generated for video job '{job_id}'.",
        )
    return UnifiedTimeline.model_validate_json(timeline_path.read_text(encoding="utf-8"))


@router.get("", response_model=VideoListResponse)
async def list_videos(request: Request) -> VideoListResponse:
    """List registered video jobs ordered newest first."""
    store = _get_manifest_store(request)
    items: list[VideoSummaryItem] = []
    for job_id in store.list_jobs():
        try:
            manifest = store.load(job_id)
        except ManifestNotFoundError:
            continue
        items.append(
            VideoSummaryItem(
                media_job_id=manifest.media_job_id,
                source_filename=manifest.source_filename,
                overall_status=compute_overall_status(manifest.stages),
                duration_seconds=(
                    manifest.media_metadata.duration_seconds if manifest.media_metadata else None
                ),
                created_at=manifest.created_at,
                updated_at=manifest.updated_at,
            )
        )
    items.sort(key=lambda item: item.created_at, reverse=True)
    return VideoListResponse(total=len(items), jobs=items)


@router.post(
    "",
    response_model=VideoIngestResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_video(
    request: Request,
    file: UploadFile = File(...),  # noqa: B008
    authorized: bool = Form(default=False),
    rights_holder: str | None = Form(default=None),
    license_type: str = Form(default="user_owned"),
    consent_note: str | None = Form(default=None),
    preprocess: bool = Form(default=True),
) -> VideoIngestResponse:
    """Upload an explicitly authorized video file, streaming bounded chunks to disk."""
    service = _get_ingestion_service(request)
    auth = AuthorizationMetadata(
        authorized=authorized,
        rights_holder=rights_holder,
        license_type=license_type,
        consent_note=consent_note,
    )

    try:
        manifest = await service.ingest_upload_file(
            filename=file.filename or "upload.mp4",
            upload_file=file,
            authorization=auth,
            preprocess=preprocess,
        )
    except IngestionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    finally:
        await file.close()

    assert manifest.media_metadata is not None
    return VideoIngestResponse(
        media_job_id=manifest.media_job_id,
        source_filename=manifest.source_filename,
        sha256=manifest.sha256,
        media_metadata=manifest.media_metadata,
        stages=manifest.stages,
    )


@router.get("/{media_job_id}/status", response_model=VideoStatusResponse)
async def get_video_status(request: Request, media_job_id: UUID) -> VideoStatusResponse:
    """Return stage-by-stage progress and processing errors for a video job."""
    job_id = str(media_job_id)
    store = _get_manifest_store(request)
    try:
        manifest = store.load(job_id)
    except ManifestNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Video job '{job_id}' not found.") from exc

    errors = {stage: rec.error for stage, rec in manifest.stages.items() if rec.error is not None}
    return VideoStatusResponse(
        media_job_id=manifest.media_job_id,
        overall_status=compute_overall_status(manifest.stages),
        source_filename=manifest.source_filename,
        created_at=manifest.created_at,
        updated_at=manifest.updated_at,
        stages=manifest.stages,
        errors=errors,
    )


@router.delete("/{media_job_id}", response_model=VideoDeleteResponse)
async def delete_video(request: Request, media_job_id: UUID) -> VideoDeleteResponse:
    """Delete raw media and all derived artefacts according to retention policy."""
    job_id = str(media_job_id)
    store = _get_manifest_store(request)
    try:
        store.delete(job_id)
    except ManifestNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Video job '{job_id}' not found.") from exc
    return VideoDeleteResponse(media_job_id=job_id, deleted=True)


@router.post("/{media_job_id}/process", response_model=VideoProcessResponse)
async def process_video(
    request: Request,
    response: Response,
    background_tasks: BackgroundTasks,
    media_job_id: UUID,
    force: bool = Query(default=False),
    async_mode: bool = Query(default=False),
) -> VideoProcessResponse:
    """Run (or asynchronously queue) extraction, alignment, and indexing for an ingested video."""
    job_id = str(media_job_id)
    store = _get_manifest_store(request)
    try:
        manifest = store.load(job_id)
    except ManifestNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Video job '{job_id}' not found.") from exc

    runner = _get_extraction_runner(request)
    if async_mode:
        if force:
            for stage in (
                PipelineStage.AUDIO_EXTRACTION,
                PipelineStage.VISUAL_EXTRACTION,
                PipelineStage.ALIGNMENT,
                PipelineStage.INDEXING,
            ):
                manifest = store.update_stage(job_id, stage, StageStatus.PENDING)

        settings = request.app.state.settings
        dispatched_celery = False
        if settings.celery_enabled:
            from workers.tasks import process_video_task

            if process_video_task is not None:
                process_video_task.delay(job_id, force=force)
                dispatched_celery = True

        if not dispatched_celery:
            background_tasks.add_task(runner.run_all, job_id, force=force)

        response.status_code = status.HTTP_202_ACCEPTED
        return VideoProcessResponse(
            media_job_id=job_id,
            queued=True,
            stages=manifest.stages,
        )

    try:
        outputs = runner.run_all(job_id, force=force)
    except (AudioExtractionError, VisionExtractionError, IndexingError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return VideoProcessResponse(
        media_job_id=job_id,
        queued=False,
        segment_count=len(outputs.timeline.segments),
        chunk_count=outputs.index.chunk_count,
        stages=outputs.manifest.stages,
    )


@router.get("/{media_job_id}/timeline", response_model=UnifiedTimeline)
async def get_video_timeline(request: Request, media_job_id: UUID) -> UnifiedTimeline:
    """Return timestamped scenes, transcript segments, keyframes, and aligned segments."""
    store = _get_manifest_store(request)
    return _load_timeline_or_404(store, str(media_job_id))


@router.get("/{media_job_id}/media/video")
async def get_video_media(request: Request, media_job_id: UUID) -> FileResponse:
    """Serve the registered source video file for preview playback in the timeline UI."""
    job_id = str(media_job_id)
    store = _get_manifest_store(request)
    try:
        manifest = store.load(job_id)
    except ManifestNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Video job '{job_id}' not found.") from exc

    safe_path = _resolve_job_file_or_404(
        store.job_dir(job_id),
        Path(manifest.source_path),
        "Source video",
    )
    return FileResponse(path=safe_path, filename=manifest.source_filename)


@router.get("/{media_job_id}/frames/{frame_id}")
async def get_keyframe_image(
    request: Request,
    media_job_id: UUID,
    frame_id: str,
) -> FileResponse:
    """Serve an extracted keyframe image belonging to a job."""
    job_id = str(media_job_id)
    store = _get_manifest_store(request)
    timeline = _load_timeline_or_404(store, job_id)
    frame = next((kf for kf in timeline.keyframes if kf.frame_id == frame_id), None)
    if frame is None:
        raise HTTPException(
            status_code=404,
            detail=f"Keyframe '{frame_id}' not found in video '{job_id}'.",
        )
    safe_path = _resolve_job_file_or_404(
        store.job_dir(job_id),
        Path(frame.image_path),
        "Keyframe image",
    )
    return FileResponse(path=safe_path, media_type="image/jpeg")


@router.get("/{media_job_id}/segments", response_model=SegmentSearchResponse)
async def list_or_search_segments(
    request: Request,
    media_job_id: UUID,
    q: str | None = Query(default=None, description="Optional semantic search query"),
    start_ts: float | None = Query(default=None, ge=0.0, description="Filter window start (s)"),
    end_ts: float | None = Query(default=None, ge=0.0, description="Filter window end (s)"),
    top_k: int = Query(default=5, ge=1, le=50),
) -> SegmentSearchResponse:
    """Search segments semantically or filter timeline segments by time window."""
    job_id = str(media_job_id)
    store = _get_manifest_store(request)
    timeline = _load_timeline_or_404(store, job_id)
    job_dir = store.job_dir(job_id)

    if q is not None and q.strip():
        indexing = _get_indexing_pipeline(request)
        hits = indexing.search(
            timeline,
            job_dir,
            q,
            top_k=top_k,
            start_seconds=start_ts,
            end_seconds=end_ts,
        )
        return SegmentSearchResponse(
            media_job_id=job_id,
            query=q,
            total=len(hits),
            hits=hits,
        )

    filtered = [
        seg
        for seg in timeline.segments
        if (start_ts is None or seg.end_seconds >= start_ts)
        and (end_ts is None or seg.start_seconds <= end_ts)
    ]
    return SegmentSearchResponse(
        media_job_id=job_id,
        total=len(filtered),
        segments=filtered,
    )


@router.get("/{media_job_id}/segments/{segment_id}", response_model=AlignedSegment)
async def get_video_segment(
    request: Request,
    media_job_id: UUID,
    segment_id: str,
) -> AlignedSegment:
    """Retrieve metadata, timestamps, transcript, and preview frame reference for a segment."""
    job_id = str(media_job_id)
    store = _get_manifest_store(request)
    timeline = _load_timeline_or_404(store, job_id)
    for seg in timeline.segments:
        if seg.segment_id == segment_id:
            return seg
    raise HTTPException(
        status_code=404,
        detail=f"Segment '{segment_id}' not found in video '{job_id}'.",
    )


@router.post("/{media_job_id}/ask", response_model=GroundedAnswerResponse)
async def ask_video(
    request: Request,
    media_job_id: UUID,
    payload: QuestionRequest,
) -> GroundedAnswerResponse:
    """Answer a natural-language question using retrieved multimodal evidence and timestamps."""
    job_id = str(media_job_id)
    store = _get_manifest_store(request)
    timeline = _load_timeline_or_404(store, job_id)
    job_dir = store.job_dir(job_id)
    if not IndexingPipeline.artefact_path(job_dir).is_file():
        raise HTTPException(
            status_code=409,
            detail=f"Video job '{job_id}' has not been indexed yet.",
        )

    qa_service = _get_qa_service(request)
    try:
        return qa_service.answer(job_id, timeline, job_dir, payload)
    except ReasoningError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except VLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
