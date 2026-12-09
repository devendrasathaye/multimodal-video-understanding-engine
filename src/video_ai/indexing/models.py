"""Schemas for multimodal index metadata and timestamp-aware retrieval hits."""

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field


class IndexedChunkRecord(BaseModel):
    """Metadata record linking an indexed embedding vector back to a video segment."""

    chunk_id: str
    media_job_id: str
    segment_id: str
    modality: Literal["text", "visual"]
    start_seconds: float
    end_seconds: float
    text: str | None = None
    frame_path: str | None = None
    scene_id: str | None = None


class RetrievalHit(BaseModel):
    """Ranked multimodal segment retrieval result with exact timestamp grounding."""

    segment_id: str
    media_job_id: str
    score: float
    matched_modalities: list[str] = Field(default_factory=list)
    start_seconds: float
    end_seconds: float
    text: str = ""
    preview_frame_path: str | None = None
    scene_id: str | None = None
    speakers: list[str] = Field(default_factory=list)


class IndexArtefact(BaseModel):
    """Persisted multimodal index manifest for a video job."""

    media_job_id: str
    backend: str
    text_model: str
    vision_model: str | None = None
    text_dimension: int = 0
    vision_dimension: int = 0
    chunk_count: int = 0
    chunks: list[IndexedChunkRecord] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
