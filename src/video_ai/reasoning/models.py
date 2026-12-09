"""Pydantic schemas for evidence-grounded video question answering."""

from pydantic import BaseModel, Field


class TimestampCitation(BaseModel):
    """Exact segment timestamp citation supporting an answer."""

    segment_id: str
    start_seconds: float
    end_seconds: float
    start_ms: int
    end_ms: int
    score: float


class FrameReference(BaseModel):
    """Keyframe image reference inspected or cited as visual evidence."""

    frame_id: str
    scene_id: str | None = None
    timestamp_seconds: float
    image_path: str
    caption: str | None = None


class TranscriptSnippet(BaseModel):
    """Transcript excerpt supporting an answer."""

    segment_id: str
    start_seconds: float
    end_seconds: float
    speaker: str | None = None
    text: str


class QuestionRequest(BaseModel):
    """Natural-language question request over an indexed video."""

    question: str = Field(min_length=1, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    start_ts: float | None = Field(default=None, ge=0.0)
    end_ts: float | None = Field(default=None, ge=0.0)


class GroundedAnswerResponse(BaseModel):
    """Structured QA response with explicit timestamp, frame, and transcript evidence."""

    media_job_id: str
    question: str
    answer: str
    insufficient_evidence: bool
    confidence_note: str | None = None
    citations: list[TimestampCitation] = Field(default_factory=list)
    frame_references: list[FrameReference] = Field(default_factory=list)
    transcript_snippets: list[TranscriptSnippet] = Field(default_factory=list)
    model_name: str
