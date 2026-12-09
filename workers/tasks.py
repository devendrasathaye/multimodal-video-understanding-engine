"""Resumable worker tasks with stage-by-stage execution and retry handling."""

from pathlib import Path

from video_ai.config import Settings, get_settings
from video_ai.indexing.embedders import CLIPEmbedder
from video_ai.indexing.pipeline import IndexingPipeline
from video_ai.ingestion.manifest import ManifestNotFoundError, ManifestStore
from video_ai.ingestion.models import PipelineStage, StageStatus
from video_ai.logging import get_logger
from video_ai.media.processor import MediaPreprocessor
from video_ai.pipeline import ExtractionRunner

logger = get_logger(__name__)

_RUNNER_CACHE: dict[tuple[object, ...], ExtractionRunner] = {}


def _get_warm_runner(settings: Settings, store: ManifestStore) -> ExtractionRunner:
    """Reuse loaded ASR/embedding models across worker tasks in the same process."""
    key = (
        str(settings.data_dir),
        settings.asr_model_size,
        settings.asr_device,
        settings.asr_compute_type,
        settings.text_embedding_model,
        settings.enable_visual_indexing,
        settings.vision_embedding_model,
        settings.vector_backend,
    )
    runner = _RUNNER_CACHE.get(key)
    if runner is None:
        vision_embedder = (
            CLIPEmbedder(model_name=settings.vision_embedding_model)
            if settings.enable_visual_indexing
            else None
        )
        indexing = IndexingPipeline(settings, vision_embedder=vision_embedder)
        runner = ExtractionRunner(settings, manifest_store=store, indexing_pipeline=indexing)
        _RUNNER_CACHE[key] = runner
    return runner


def execute_job_pipeline(
    media_job_id: str,
    settings: Settings | None = None,
    *,
    runner: ExtractionRunner | None = None,
    preprocessor: MediaPreprocessor | None = None,
    force: bool = False,
) -> dict[str, object]:
    """Execute any incomplete pipeline stages idempotently for a video job."""
    resolved = settings or get_settings()
    store = runner.manifest_store if runner else ManifestStore(resolved.data_dir)
    manifest = store.load(media_job_id)

    prep_stage = manifest.stages.get(PipelineStage.MEDIA_PREPROCESSING)
    if force or prep_stage is None or prep_stage.status != StageStatus.COMPLETED:
        store.update_stage(
            media_job_id,
            PipelineStage.MEDIA_PREPROCESSING,
            StageStatus.RUNNING,
        )
        proc = preprocessor or MediaPreprocessor(
            ffmpeg_bin=resolved.ffmpeg_bin,
            ffprobe_bin=resolved.ffprobe_bin,
            ffprobe_timeout_seconds=resolved.ffprobe_timeout_seconds,
            ffmpeg_timeout_seconds=resolved.ffmpeg_timeout_seconds,
        )
        assert manifest.media_metadata is not None
        try:
            extraction = proc.process(
                Path(manifest.source_path),
                store.job_dir(media_job_id),
                manifest.media_metadata,
                resolved,
            )
        except Exception as exc:
            store.update_stage(
                media_job_id,
                PipelineStage.MEDIA_PREPROCESSING,
                StageStatus.FAILED,
                error=str(exc),
            )
            raise
        artefacts: dict[str, str] = {
            "frames_dir": extraction.frames_dir,
            "frame_count": str(len(extraction.frame_paths)),
        }
        if extraction.audio_path:
            artefacts["audio"] = extraction.audio_path
        if extraction.thumbnail_path:
            artefacts["thumbnail"] = extraction.thumbnail_path
        store.update_stage(
            media_job_id,
            PipelineStage.MEDIA_PREPROCESSING,
            StageStatus.COMPLETED,
            artefacts=artefacts,
        )

    active_runner = runner or _get_warm_runner(resolved, store)
    outputs = active_runner.run_all(media_job_id, force=force)
    logger.info(
        "worker_pipeline_completed",
        job_id=media_job_id,
        segment_count=len(outputs.timeline.segments),
        chunk_count=outputs.index.chunk_count,
    )
    return {
        "media_job_id": media_job_id,
        "segment_count": len(outputs.timeline.segments),
        "chunk_count": outputs.index.chunk_count,
    }


def _register_celery_tasks():
    try:
        from workers.celery_app import create_celery_app

        app = create_celery_app()
    except RuntimeError:
        return None, None

    @app.task(
        name="video_ai.process_video",
        bind=True,
        autoretry_for=(RuntimeError, OSError),
        dont_autoretry_for=(ManifestNotFoundError,),
        retry_backoff=True,
        retry_backoff_max=60,
        retry_jitter=True,
        max_retries=3,
    )
    def process_video_task(self, media_job_id: str, force: bool = False) -> dict[str, object]:
        logger.info(
            "celery_task_started",
            job_id=media_job_id,
            retries=self.request.retries,
        )
        return execute_job_pipeline(media_job_id, force=force)

    return app, process_video_task


celery_app, process_video_task = _register_celery_tasks()
