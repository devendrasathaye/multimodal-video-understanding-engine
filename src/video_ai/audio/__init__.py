"""Voice activity detection, ASR transcription, and optional diarization."""

from video_ai.audio.models import (
    SpeakerTurn,
    TranscriptArtefact,
    TranscriptSegment,
    WordTimestamp,
)
from video_ai.audio.pipeline import (
    ASRBackend,
    AudioExtractionError,
    AudioPipeline,
    DiarizationBackend,
    FasterWhisperBackend,
    PyannoteDiarizationBackend,
    assign_speakers,
    regroup_segments_by_sentence,
)

__all__ = [
    "ASRBackend",
    "AudioExtractionError",
    "AudioPipeline",
    "DiarizationBackend",
    "FasterWhisperBackend",
    "PyannoteDiarizationBackend",
    "SpeakerTurn",
    "TranscriptArtefact",
    "TranscriptSegment",
    "WordTimestamp",
    "assign_speakers",
    "regroup_segments_by_sentence",
]
