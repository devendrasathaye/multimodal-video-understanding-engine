"""Resumable stage orchestration for M2 extraction and M3 alignment/indexing."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import structlog
from pydantic import BaseModel

from video_ai.alignment.builder import AlignmentPipeline
from video_ai.alignment.models import UnifiedTimeline
from video_ai.audio.models import TranscriptArtefact
from video_ai.audio.pipeline import AudioPipeline
from video_ai.config import Settings
from video_ai.indexing.models import IndexArtefact
from video_ai.indexing.pipeline import IndexingPipeline
from video_ai.ingestion.manifest import ManifestStore
from video_ai.ingestion.models import JobManifest, PipelineStage, StageStatus
from video_ai.logging import get_logger
from video_ai.vision.models import VisionArtefact
from video_ai.vision.pipeline import VisionPipeline

logger = get_logger(__name__)


class ExtractionOutputs(BaseModel):
    """Combined M2 extraction outputs and updated manifest."""

    manifest: JobManifest
    transcript: TranscriptArtefact
    vision: VisionArtefact


class PipelineOutputs(BaseModel):
    """Combined M2-M3 pipeline outputs and updated manifest."""

    manifest: JobManifest
    transcript: TranscriptArtefact
    vision: VisionArtefact
    timeline: UnifiedTimeline
    index: IndexArtefact


class ExtractionRunner:
    """Runs M2-M3 pipeline stages with deterministic manifest and artefact caching."""

    def __init__(
        self,
        settings: Settings,
        manifest_store: ManifestStore | None = None,
        audio_pipeline: AudioPipeline | None = None,
        vision_pipeline: VisionPipeline | None = None,
        alignment_pipeline: AlignmentPipeline | None = None,
        indexing_pipeline: IndexingPipeline | None = None,
    ) -> None:
        self.settings = settings
        self.manifest_store = manifest_store or ManifestStore(settings.data_dir)
        self.audio_pipeline = audio_pipeline or AudioPipeline(settings)
        self.vision_pipeline = vision_pipeline or VisionPipeline(settings)
        self.alignment_pipeline = alignment_pipeline or AlignmentPipeline(settings)
        self.indexing_pipeline = indexing_pipeline or IndexingPipeline(settings)

    def run_audio(self, media_job_id: str, *, force: bool = False) -> TranscriptArtefact:
        """Execute or resume the audio extraction stage for a job."""
        structlog.contextvars.bind_contextvars(job_id=media_job_id)
        manifest = self.manifest_store.load(media_job_id)
        job_dir = self.manifest_store.job_dir(media_job_id)
        stage_rec = manifest.stages.get(PipelineStage.AUDIO_EXTRACTION)
        transcript_path = self.audio_pipeline.artefact_path(job_dir)

        if (
            not force
            and stage_rec is not None
            and stage_rec.status == StageStatus.COMPLETED
            and transcript_path.is_file()
        ):
            logger.info("stage_cache_hit", stage=PipelineStage.AUDIO_EXTRACTION)
            return TranscriptArtefact.model_validate_json(
                transcript_path.read_text(encoding="utf-8")
            )

        self.manifest_store.update_stage(
            media_job_id,
            PipelineStage.AUDIO_EXTRACTION,
            StageStatus.RUNNING,
        )

        prep_artefacts = manifest.stages[PipelineStage.MEDIA_PREPROCESSING].artefacts
        raw_audio = prep_artefacts.get("audio")
        audio_path = Path(raw_audio) if raw_audio else None

        try:
            transcript = self.audio_pipeline.run(
                media_job_id,
                audio_path,
                job_dir,
                force=force,
            )
        except Exception as exc:
            self.manifest_store.update_stage(
                media_job_id,
                PipelineStage.AUDIO_EXTRACTION,
                StageStatus.FAILED,
                error=str(exc),
            )
            raise

        self.manifest_store.update_stage(
            media_job_id,
            PipelineStage.AUDIO_EXTRACTION,
            StageStatus.COMPLETED,
            artefacts={
                "transcript": str(transcript_path),
                "segment_count": str(len(transcript.segments)),
                "diarization_enabled": str(transcript.diarization_enabled).lower(),
            },
        )
        return transcript

    def run_vision(self, media_job_id: str, *, force: bool = False) -> VisionArtefact:
        """Execute or resume the visual scene/keyframe extraction stage for a job."""
        structlog.contextvars.bind_contextvars(job_id=media_job_id)
        manifest = self.manifest_store.load(media_job_id)
        job_dir = self.manifest_store.job_dir(media_job_id)
        stage_rec = manifest.stages.get(PipelineStage.VISUAL_EXTRACTION)
        scenes_path = self.vision_pipeline.artefact_path(job_dir)

        if (
            not force
            and stage_rec is not None
            and stage_rec.status == StageStatus.COMPLETED
            and scenes_path.is_file()
        ):
            cached = VisionArtefact.model_validate_json(scenes_path.read_text(encoding="utf-8"))
            if all(Path(kf.image_path).is_file() for kf in cached.keyframes):
                logger.info("stage_cache_hit", stage=PipelineStage.VISUAL_EXTRACTION)
                return cached

        self.manifest_store.update_stage(
            media_job_id,
            PipelineStage.VISUAL_EXTRACTION,
            StageStatus.RUNNING,
        )

        duration = manifest.media_metadata.duration_seconds if manifest.media_metadata else None
        fps = manifest.media_metadata.fps if manifest.media_metadata else None

        try:
            vision = self.vision_pipeline.run(
                media_job_id,
                Path(manifest.source_path),
                job_dir,
                duration_seconds=duration,
                fps=fps,
                force=force,
            )
        except Exception as exc:
            self.manifest_store.update_stage(
                media_job_id,
                PipelineStage.VISUAL_EXTRACTION,
                StageStatus.FAILED,
                error=str(exc),
            )
            raise

        self.manifest_store.update_stage(
            media_job_id,
            PipelineStage.VISUAL_EXTRACTION,
            StageStatus.COMPLETED,
            artefacts={
                "scenes": str(scenes_path),
                "keyframes_dir": str(job_dir / "vision" / "keyframes"),
                "scene_count": str(len(vision.scenes)),
                "keyframe_count": str(len(vision.keyframes)),
            },
        )
        return vision

    def run_alignment(
        self,
        media_job_id: str,
        *,
        transcript: TranscriptArtefact | None = None,
        vision: VisionArtefact | None = None,
        force: bool = False,
    ) -> UnifiedTimeline:
        """Execute or resume canonical temporal alignment for a job."""
        structlog.contextvars.bind_contextvars(job_id=media_job_id)
        manifest = self.manifest_store.load(media_job_id)
        job_dir = self.manifest_store.job_dir(media_job_id)
        stage_rec = manifest.stages.get(PipelineStage.ALIGNMENT)
        timeline_path = self.alignment_pipeline.artefact_path(job_dir)

        if (
            not force
            and stage_rec is not None
            and stage_rec.status == StageStatus.COMPLETED
            and timeline_path.is_file()
        ):
            logger.info("stage_cache_hit", stage=PipelineStage.ALIGNMENT)
            return UnifiedTimeline.model_validate_json(timeline_path.read_text(encoding="utf-8"))

        self.manifest_store.update_stage(
            media_job_id,
            PipelineStage.ALIGNMENT,
            StageStatus.RUNNING,
        )

        try:
            resolved_transcript = transcript or TranscriptArtefact.model_validate_json(
                self.audio_pipeline.artefact_path(job_dir).read_text(encoding="utf-8")
            )
            resolved_vision = vision or VisionArtefact.model_validate_json(
                self.vision_pipeline.artefact_path(job_dir).read_text(encoding="utf-8")
            )
            timeline = self.alignment_pipeline.run(
                media_job_id,
                manifest,
                resolved_transcript,
                resolved_vision,
                job_dir,
                force=force,
            )
        except Exception as exc:
            self.manifest_store.update_stage(
                media_job_id,
                PipelineStage.ALIGNMENT,
                StageStatus.FAILED,
                error=str(exc),
            )
            raise

        self.manifest_store.update_stage(
            media_job_id,
            PipelineStage.ALIGNMENT,
            StageStatus.COMPLETED,
            artefacts={
                "timeline": str(timeline_path),
                "segment_count": str(len(timeline.segments)),
                "duration_seconds": str(timeline.duration_seconds),
            },
        )
        return timeline

    def run_indexing(
        self,
        media_job_id: str,
        *,
        timeline: UnifiedTimeline | None = None,
        force: bool = False,
    ) -> IndexArtefact:
        """Execute or resume multimodal indexing for a job."""
        structlog.contextvars.bind_contextvars(job_id=media_job_id)
        manifest = self.manifest_store.load(media_job_id)
        job_dir = self.manifest_store.job_dir(media_job_id)
        stage_rec = manifest.stages.get(PipelineStage.INDEXING)
        index_path = self.indexing_pipeline.artefact_path(job_dir)

        if (
            not force
            and stage_rec is not None
            and stage_rec.status == StageStatus.COMPLETED
            and index_path.is_file()
        ):
            logger.info("stage_cache_hit", stage=PipelineStage.INDEXING)
            return IndexArtefact.model_validate_json(index_path.read_text(encoding="utf-8"))

        self.manifest_store.update_stage(
            media_job_id,
            PipelineStage.INDEXING,
            StageStatus.RUNNING,
        )

        try:
            resolved_timeline = timeline or UnifiedTimeline.model_validate_json(
                self.alignment_pipeline.artefact_path(job_dir).read_text(encoding="utf-8")
            )
            index_artefact = self.indexing_pipeline.index_timeline(
                resolved_timeline,
                job_dir,
                force=force,
            )
        except Exception as exc:
            self.manifest_store.update_stage(
                media_job_id,
                PipelineStage.INDEXING,
                StageStatus.FAILED,
                error=str(exc),
            )
            raise

        self.manifest_store.update_stage(
            media_job_id,
            PipelineStage.INDEXING,
            StageStatus.COMPLETED,
            artefacts={
                "index": str(index_path),
                "backend": index_artefact.backend,
                "chunk_count": str(index_artefact.chunk_count),
            },
        )
        return index_artefact

    def _run_audio_and_vision_parallel(
        self,
        media_job_id: str,
        *,
        force: bool = False,
    ) -> tuple[TranscriptArtefact, VisionArtefact]:
        """Run independent audio and visual extraction stages concurrently."""
        with ThreadPoolExecutor(max_workers=2) as pool:
            audio_future = pool.submit(self.run_audio, media_job_id, force=force)
            vision_future = pool.submit(self.run_vision, media_job_id, force=force)
            transcript = audio_future.result()
            vision = vision_future.result()
        return transcript, vision

    def run_extraction(self, media_job_id: str, *, force: bool = False) -> ExtractionOutputs:
        """Run M2 audio and visual extraction stages concurrently for an ingested job."""
        transcript, vision = self._run_audio_and_vision_parallel(media_job_id, force=force)
        manifest = self.manifest_store.load(media_job_id)
        return ExtractionOutputs(
            manifest=manifest,
            transcript=transcript,
            vision=vision,
        )

    def run_all(self, media_job_id: str, *, force: bool = False) -> PipelineOutputs:
        """Run M2 concurrent extraction + M3 temporal alignment and indexing for an ingested job."""
        transcript, vision = self._run_audio_and_vision_parallel(media_job_id, force=force)
        timeline = self.run_alignment(
            media_job_id,
            transcript=transcript,
            vision=vision,
            force=force,
        )
        index = self.run_indexing(media_job_id, timeline=timeline, force=force)
        manifest = self.manifest_store.load(media_job_id)
        return PipelineOutputs(
            manifest=manifest,
            transcript=transcript,
            vision=vision,
            timeline=timeline,
            index=index,
        )
