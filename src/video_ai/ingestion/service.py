"""Video ingestion validation, manifest creation, and preprocessing orchestration."""

import hashlib
import re
from pathlib import Path
from uuid import uuid4

import structlog

from video_ai.config import Settings
from video_ai.ingestion.manifest import ManifestStore
from video_ai.ingestion.models import (
    AuthorizationMetadata,
    JobManifest,
    MediaMetadata,
    PipelineStage,
    StageStatus,
)
from video_ai.logging import get_logger
from video_ai.media.processor import MediaPreprocessor, MediaProcessingError

logger = get_logger(__name__)

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class IngestionError(Exception):
    """Domain error raised when an uploaded video fails validation or processing."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def _sanitize_filename(filename: str) -> str:
    base = Path(filename).name.strip() or "upload.mp4"
    sanitized = _SAFE_FILENAME_RE.sub("_", base)
    return sanitized.lstrip(".") or "upload.mp4"


class IngestionService:
    """Validates authorized uploads, persists job manifests, and triggers preprocessing."""

    def __init__(
        self,
        settings: Settings,
        manifest_store: ManifestStore | None = None,
        preprocessor: MediaPreprocessor | None = None,
    ) -> None:
        self.settings = settings
        self.manifest_store = manifest_store or ManifestStore(settings.data_dir)
        self.preprocessor = preprocessor or MediaPreprocessor(
            ffmpeg_bin=settings.ffmpeg_bin,
            ffprobe_bin=settings.ffprobe_bin,
        )

    def validate_authorization(self, auth: AuthorizationMetadata) -> None:
        """Ensure the caller explicitly confirmed rights/authorization for the media."""
        if not auth.authorized:
            raise IngestionError(
                403,
                "Media processing requires explicit user authorization (authorized=true).",
            )

    def validate_upload(self, filename: str, size_bytes: int) -> str:
        """Validate file extension and size constraints, returning sanitized filename."""
        safe_name = _sanitize_filename(filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in self.settings.allowed_extensions:
            allowed = ", ".join(self.settings.allowed_extensions)
            raise IngestionError(415, f"Unsupported media extension '{ext}'. Allowed: {allowed}")

        if size_bytes <= 0:
            raise IngestionError(400, "Uploaded video file is empty.")

        max_bytes = self.settings.max_upload_mb * 1024 * 1024
        if size_bytes > max_bytes:
            raise IngestionError(
                413,
                f"File size ({size_bytes} bytes) exceeds limit of {self.settings.max_upload_mb} MB.",
            )
        return safe_name

    def validate_metadata(self, metadata: MediaMetadata) -> None:
        """Validate probed stream codec and duration limits."""
        if metadata.duration_seconds <= 0:
            raise IngestionError(422, "Video duration must be greater than zero.")
        if metadata.duration_seconds > self.settings.max_duration_seconds:
            raise IngestionError(
                422,
                f"Video duration ({metadata.duration_seconds:.1f}s) exceeds limit "
                f"of {self.settings.max_duration_seconds}s.",
            )
        codec = metadata.video_codec.lower()
        if codec not in self.settings.allowed_video_codecs:
            allowed = ", ".join(self.settings.allowed_video_codecs)
            raise IngestionError(415, f"Unsupported video codec '{codec}'. Allowed: {allowed}")

    def ingest_bytes(
        self,
        *,
        filename: str,
        content: bytes,
        authorization: AuthorizationMetadata,
        preprocess: bool = True,
    ) -> JobManifest:
        """Validate, persist, probe, and optionally preprocess an uploaded video."""
        self.validate_authorization(authorization)
        safe_name = self.validate_upload(filename, len(content))

        media_job_id = str(uuid4())
        structlog.contextvars.bind_contextvars(job_id=media_job_id)

        job_dir = self.manifest_store.job_dir(media_job_id)
        raw_dir = job_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        raw_path = raw_dir / safe_name
        raw_path.write_bytes(content)

        sha256 = hashlib.sha256(content).hexdigest()

        try:
            metadata = self.preprocessor.probe(raw_path)
        except MediaProcessingError as exc:
            raw_path.unlink(missing_ok=True)
            raise IngestionError(422, f"Failed to inspect media streams: {exc}") from exc

        try:
            self.validate_metadata(metadata)
        except IngestionError:
            raw_path.unlink(missing_ok=True)
            raise

        manifest = JobManifest(
            media_job_id=media_job_id,
            source_filename=safe_name,
            source_path=str(raw_path),
            sha256=sha256,
            authorization=authorization,
            media_metadata=metadata,
        )
        self.manifest_store.save(manifest)
        manifest = self.manifest_store.update_stage(
            media_job_id,
            PipelineStage.INGESTION,
            StageStatus.COMPLETED,
            artefacts={"raw_video": str(raw_path)},
        )

        logger.info(
            "video_ingested",
            filename=safe_name,
            duration_seconds=metadata.duration_seconds,
            video_codec=metadata.video_codec,
        )

        if preprocess:
            self.manifest_store.update_stage(
                media_job_id,
                PipelineStage.MEDIA_PREPROCESSING,
                StageStatus.RUNNING,
            )
            try:
                extraction = self.preprocessor.process(raw_path, job_dir, metadata, self.settings)
            except MediaProcessingError as exc:
                self.manifest_store.update_stage(
                    media_job_id,
                    PipelineStage.MEDIA_PREPROCESSING,
                    StageStatus.FAILED,
                    error=str(exc),
                )
                raise IngestionError(500, f"Media preprocessing failed: {exc}") from exc

            artefacts: dict[str, str] = {
                "frames_dir": extraction.frames_dir,
                "frame_count": str(len(extraction.frame_paths)),
            }
            if extraction.audio_path:
                artefacts["audio"] = extraction.audio_path
            if extraction.thumbnail_path:
                artefacts["thumbnail"] = extraction.thumbnail_path

            manifest = self.manifest_store.update_stage(
                media_job_id,
                PipelineStage.MEDIA_PREPROCESSING,
                StageStatus.COMPLETED,
                artefacts=artefacts,
            )

        return manifest
