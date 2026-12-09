"""Domain schemas for timestamped ASR transcripts and anonymous speaker turns."""

from datetime import UTC, datetime

from pydantic import BaseModel, Field


class WordTimestamp(BaseModel):
    """Word-level timing emitted by ASR."""

    word: str
    start: float
    end: float
    probability: float | None = None


class SpeakerTurn(BaseModel):
    """Anonymous speaker activity interval (never real-world identity)."""

    speaker: str
    start: float
    end: float


class TranscriptSegment(BaseModel):
    """A timestamped speech segment with optional anonymous speaker and word timings."""

    segment_id: str
    start: float
    end: float
    text: str
    speaker: str | None = None
    words: list[WordTimestamp] = Field(default_factory=list)
    avg_logprob: float | None = None


class TranscriptArtefact(BaseModel):
    """Persisted audio extraction artefact for a video job."""

    media_job_id: str
    model_name: str
    language: str | None = None
    language_probability: float | None = None
    vad_enabled: bool = True
    diarization_enabled: bool = False
    segments: list[TranscriptSegment] = Field(default_factory=list)
    speaker_turns: list[SpeakerTurn] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
