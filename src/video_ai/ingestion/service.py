"""Video ingestion validation, chunked streaming, manifest creation, and preprocessing."""

import hashlib
import os
import re
import shutil
from pathlib import Path
from typing import Protocol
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
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB


class AsyncChunkReader(Protocol):
    """Minimal async upload reader protocol (compatible with FastAPI UploadFile)."""

    async def read(self, size: int = -1) -> bytes: ...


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
    """Validates authorized uploads, streams bytes safely, and persists job manifests."""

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
            ffprobe_timeout_seconds=settings.ffprobe_timeout_seconds,
            ffmpeg_timeout_seconds=settings.ffmpeg_timeout_seconds,
        )

    def validate_authorization(self, auth: AuthorizationMetadata) -> None:
        """Ensure the caller explicitly confirmed rights/authorization for the media."""
        if not auth.authorized:
            raise IngestionError(
                403,
                "Media processing requires explicit user authorization (authorized=true).",
            )

    def validate_extension(self, filename: str) -> str:
        """Validate file extension against allowed extensions and return sanitized filename."""
        safe_name = _sanitize_filename(filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in self.settings.allowed_extensions:
            allowed = ", ".join(self.settings.allowed_extensions)
            raise IngestionError(415, f"Unsupported media extension '{ext}'. Allowed: {allowed}")
        return safe_name

    def validate_size(self, size_bytes: int) -> None:
        """Validate non-empty upload within configured max_upload_mb."""
        if size_bytes <= 0:
            raise IngestionError(400, "Uploaded video file is empty.")
        max_bytes = self.settings.max_upload_mb * 1024 * 1024
        if size_bytes > max_bytes:
            raise IngestionError(
                413,
                f"File size ({size_bytes} bytes) exceeds limit of {self.settings.max_upload_mb} MB.",
            )

    def validate_upload(self, filename: str, size_bytes: int) -> str:
        """Validate file extension and size constraints, returning sanitized filename."""
        safe_name = self.validate_extension(filename)
        self.validate_size(size_bytes)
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

    def _finalize_ingested_file(
        self,
        *,
        media_job_id: str,
        job_dir: Path,
        raw_path: Path,
        safe_name: str,
        sha256: str,
        authorization: AuthorizationMetadata,
        preprocess: bool,
    ) -> JobManifest:
        try:
            metadata = self.preprocessor.probe(raw_path)
            self.validate_metadata(metadata)
        except MediaProcessingError as exc:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise IngestionError(422, f"Failed to inspect media streams: {exc}") from exc
        except IngestionError:
            shutil.rmtree(job_dir, ignore_errors=True)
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

    async def ingest_upload_file(
        self,
        *,
        filename: str,
        upload_file: AsyncChunkReader,
        authorization: AuthorizationMetadata,
        preprocess: bool = True,
        chunk_bytes: int = UPLOAD_CHUNK_BYTES,
    ) -> JobManifest:
        """Stream an uploaded file to disk in bounded chunks, enforcing size during write."""
        self.validate_authorization(authorization)
        safe_name = self.validate_extension(filename)

        media_job_id = str(uuid4())
        structlog.contextvars.bind_contextvars(job_id=media_job_id)

        job_dir = self.manifest_store.job_dir(media_job_id)
        raw_dir = job_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        raw_path = raw_dir / safe_name
        tmp_path = raw_dir / f"{safe_name}.uploading"

        max_bytes = self.settings.max_upload_mb * 1024 * 1024
        hasher = hashlib.sha256()
        total_bytes = 0

        try:
            with tmp_path.open("wb") as handle:
                while True:
                    chunk = await upload_file.read(chunk_bytes)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise IngestionError(
                            413,
                            f"File size exceeds limit of {self.settings.max_upload_mb} MB.",
                        )
                    hasher.update(chunk)
                    handle.write(chunk)

            if total_bytes <= 0:
                raise IngestionError(400, "Uploaded video file is empty.")

            os.replace(tmp_path, raw_path)
        except Exception:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise

        return self._finalize_ingested_file(
            media_job_id=media_job_id,
            job_dir=job_dir,
            raw_path=raw_path,
            safe_name=safe_name,
            sha256=hasher.hexdigest(),
            authorization=authorization,
            preprocess=preprocess,
        )

    def ingest_bytes(
        self,
        *,
        filename: str,
        content: bytes,
        authorization: AuthorizationMetadata,
        preprocess: bool = True,
    ) -> JobManifest:
        """Validate, persist, probe, and optionally preprocess an in-memory video buffer."""
        self.validate_authorization(authorization)
        safe_name = self.validate_upload(filename, len(content))

        media_job_id = str(uuid4())
        structlog.contextvars.bind_contextvars(job_id=media_job_id)

        job_dir = self.manifest_store.job_dir(media_job_id)
        raw_dir = job_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        raw_path = raw_dir / safe_name
        raw_path.write_bytes(content)

        return self._finalize_ingested_file(
            media_job_id=media_job_id,
            job_dir=job_dir,
            raw_path=raw_path,
            safe_name=safe_name,
            sha256=hashlib.sha256(content).hexdigest(),
            authorization=authorization,
            preprocess=preprocess,
        )
