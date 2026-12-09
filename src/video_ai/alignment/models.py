"""Unified multimodal timeline schemas normalized onto a canonical media clock."""

from datetime import UTC, datetime

from pydantic import BaseModel, Field

from video_ai.vision.models import SceneBoundary


class TimelineKeyframe(BaseModel):
    """A keyframe anchored to the canonical media clock."""

    frame_id: str
    scene_id: str
    timestamp_seconds: float
    timestamp_ms: int
    frame_index: int
    image_path: str
    caption: str | None = None


class TimelineTranscriptSegment(BaseModel):
    """A speech transcript segment anchored to the canonical media clock."""

    segment_id: str
    start_seconds: float
    end_seconds: float
    start_ms: int
    end_ms: int
    text: str
    speaker: str | None = None


class AlignedSegment(BaseModel):
    """An event candidate linking overlapping visual scenes, keyframes, and speech."""

    segment_id: str
    media_job_id: str
    scene_id: str | None = None
    start_seconds: float
    end_seconds: float
    start_ms: int
    end_ms: int
    duration_seconds: float
    transcript_segment_ids: list[str] = Field(default_factory=list)
    transcript_text: str = ""
    speakers: list[str] = Field(default_factory=list)
    keyframes: list[TimelineKeyframe] = Field(default_factory=list)
    preview_frame_path: str | None = None


class UnifiedTimeline(BaseModel):
    """Canonical synchronized timeline of visual and audio events for a video."""

    media_job_id: str
    duration_seconds: float
    duration_ms: int
    fps: float
    scenes: list[SceneBoundary] = Field(default_factory=list)
    transcript_segments: list[TimelineTranscriptSegment] = Field(default_factory=list)
    keyframes: list[TimelineKeyframe] = Field(default_factory=list)
    segments: list[AlignedSegment] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
