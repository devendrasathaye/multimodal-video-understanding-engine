"""Domain models and manifest schemas for video ingestion and processing."""

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class StageStatus(StrEnum):
    """Execution status of a pipeline stage."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class PipelineStage(StrEnum):
    """Ordered stages of the video understanding pipeline."""

    INGESTION = "ingestion"
    MEDIA_PREPROCESSING = "media_preprocessing"
    AUDIO_EXTRACTION = "audio_extraction"
    VISUAL_EXTRACTION = "visual_extraction"
    ALIGNMENT = "alignment"
    INDEXING = "indexing"


class StageRecord(BaseModel):
    """Per-stage execution state and persisted artefact paths."""

    status: StageStatus = StageStatus.PENDING
    started_at: datetime | None = None
    completed_at: datetime | None = None
    error: str | None = None
    artefacts: dict[str, str] = Field(default_factory=dict)


class AuthorizationMetadata(BaseModel):
    """Explicit user authorization and rights metadata for uploaded media."""

    authorized: bool
    rights_holder: str | None = None
    license_type: str = "user_owned"
    consent_note: str | None = None


class MediaMetadata(BaseModel):
    """Canonical stream metadata extracted from the source video."""

    duration_seconds: float
    fps: float
    width: int
    height: int
    video_codec: str
    audio_codec: str | None = None
    audio_sample_rate: int | None = None
    has_audio: bool = False
    file_size_bytes: int


def default_stages() -> dict[PipelineStage, StageRecord]:
    """Return initial pending stage records for a new job manifest."""
    return {stage: StageRecord() for stage in PipelineStage}


class JobManifest(BaseModel):
    """Persistent job manifest tracking source media, metadata, and stage artefacts."""

    media_job_id: str
    source_filename: str
    source_path: str
    sha256: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    authorization: AuthorizationMetadata
    media_metadata: MediaMetadata | None = None
    stages: dict[PipelineStage, StageRecord] = Field(default_factory=default_stages)
