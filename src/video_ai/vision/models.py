"""Domain schemas for visual scene boundaries and representative keyframes."""

from datetime import UTC, datetime

from pydantic import BaseModel, Field


class KeyframeRecord(BaseModel):
    """Representative keyframe extracted for a visual scene."""

    frame_id: str
    scene_id: str
    timestamp_seconds: float
    frame_index: int
    image_path: str
    sharpness_score: float | None = None
    caption: str | None = None


class SceneBoundary(BaseModel):
    """Detected visual scene interval with associated keyframes."""

    scene_id: str
    start_seconds: float
    end_seconds: float
    duration_seconds: float
    start_frame: int
    end_frame: int
    keyframes: list[KeyframeRecord] = Field(default_factory=list)


class VisionArtefact(BaseModel):
    """Persisted visual extraction artefact for a video job."""

    media_job_id: str
    detector: str
    scene_threshold: float
    scenes: list[SceneBoundary] = Field(default_factory=list)
    keyframes: list[KeyframeRecord] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
