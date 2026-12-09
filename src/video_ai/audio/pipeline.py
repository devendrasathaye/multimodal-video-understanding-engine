"""ASR transcription, optional anonymous diarization, and artefact caching."""

import os
import re
from pathlib import Path
from typing import Protocol

from video_ai.audio.models import (
    SpeakerTurn,
    TranscriptArtefact,
    TranscriptSegment,
    WordTimestamp,
)
from video_ai.config import Settings
from video_ai.logging import get_logger

logger = get_logger(__name__)

_ANON_SPEAKER_RE = re.compile(r"^SPEAKER_\d+$")
_SENTENCE_END_RE = re.compile(r'[.!?]["\')\]]*$')


class AudioExtractionError(RuntimeError):
    """Raised when ASR or diarization fails."""


class ASRBackend(Protocol):
    """Pluggable ASR backend returning language metadata and timestamped segments."""

    model_name: str

    def transcribe(
        self,
        audio_path: Path,
        *,
        vad_filter: bool = True,
    ) -> tuple[str | None, float | None, list[TranscriptSegment]]: ...


class DiarizationBackend(Protocol):
    """Pluggable anonymous speaker diarization backend."""

    def diarize(self, audio_path: Path) -> list[SpeakerTurn]: ...


def _normalize_speaker_label(raw_label: str, mapping: dict[str, str]) -> str:
    """Ensure speaker labels remain strictly anonymous (SPEAKER_00, SPEAKER_01, ...)."""
    if _ANON_SPEAKER_RE.match(raw_label):
        return raw_label
    if raw_label not in mapping:
        mapping[raw_label] = f"SPEAKER_{len(mapping):02d}"
    return mapping[raw_label]


def assign_speakers(
    segments: list[TranscriptSegment],
    turns: list[SpeakerTurn],
) -> list[TranscriptSegment]:
    """Attach the best-overlapping anonymous speaker turn to each transcript segment."""
    if not turns:
        return segments

    assigned: list[TranscriptSegment] = []
    for seg in segments:
        best_speaker: str | None = None
        best_overlap = 0.0
        for turn in turns:
            overlap = min(seg.end, turn.end) - max(seg.start, turn.start)
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = turn.speaker
        assigned.append(seg.model_copy(update={"speaker": best_speaker}))
    return assigned


def regroup_segments_by_sentence(
    segments: list[TranscriptSegment],
    *,
    max_pause_seconds: float = 1.5,
    max_segment_seconds: float = 18.0,
) -> list[TranscriptSegment]:
    """Regroup word-timestamped segments into complete sentences across short pauses."""
    if not segments or not any(seg.words for seg in segments):
        return segments

    regrouped: list[TranscriptSegment] = []
    buf_words: list[WordTimestamp] = []
    buf_speaker: str | None = None
    buf_logprobs: list[float] = []

    def _flush() -> None:
        if not buf_words:
            return
        text = " ".join(w.word.strip() for w in buf_words if w.word.strip()).strip()
        if not text:
            buf_words.clear()
            buf_logprobs.clear()
            return
        avg_lp = round(sum(buf_logprobs) / len(buf_logprobs), 4) if buf_logprobs else None
        regrouped.append(
            TranscriptSegment(
                segment_id=f"asr_{len(regrouped):04d}",
                start=buf_words[0].start,
                end=buf_words[-1].end,
                text=text,
                speaker=buf_speaker,
                words=list(buf_words),
                avg_logprob=avg_lp,
            )
        )
        buf_words.clear()
        buf_logprobs.clear()

    for seg in segments:
        if not seg.words:
            _flush()
            regrouped.append(seg.model_copy(update={"segment_id": f"asr_{len(regrouped):04d}"}))
            continue

        for word in seg.words:
            if not word.word.strip():
                continue
            if buf_words:
                pause = word.start - buf_words[-1].end
                span = word.end - buf_words[0].start
                speaker_changed = seg.speaker != buf_speaker
                prev_ended_sentence = bool(_SENTENCE_END_RE.search(buf_words[-1].word.strip()))
                if (
                    prev_ended_sentence
                    or speaker_changed
                    or pause > max_pause_seconds
                    or span > max_segment_seconds
                ):
                    _flush()

            if not buf_words:
                buf_speaker = seg.speaker
                if seg.avg_logprob is not None:
                    buf_logprobs.append(seg.avg_logprob)
            elif seg.avg_logprob is not None and seg.avg_logprob not in buf_logprobs:
                buf_logprobs.append(seg.avg_logprob)
            buf_words.append(word)

    _flush()
    return regrouped


class FasterWhisperBackend:
    """Lazy-loaded faster-whisper ASR backend with segment/word timestamps and VAD."""

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.model_name = f"faster-whisper:{model_size}"
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise AudioExtractionError(
                    "faster-whisper is not installed. Install with: pip install -e '.[audio]'"
                ) from exc
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
        return self._model

    def transcribe(
        self,
        audio_path: Path,
        *,
        vad_filter: bool = True,
    ) -> tuple[str | None, float | None, list[TranscriptSegment]]:
        """Transcribe WAV audio into timestamped segments and word timings."""
        model = self._get_model()
        raw_segments, info = model.transcribe(
            str(audio_path),
            word_timestamps=True,
            vad_filter=vad_filter,
        )

        segments: list[TranscriptSegment] = []
        for idx, seg in enumerate(raw_segments):
            words = [
                WordTimestamp(
                    word=w.word.strip(),
                    start=round(float(w.start), 3),
                    end=round(float(w.end), 3),
                    probability=round(float(w.probability), 4)
                    if w.probability is not None
                    else None,
                )
                for w in (seg.words or [])
            ]
            segments.append(
                TranscriptSegment(
                    segment_id=f"asr_{idx:04d}",
                    start=round(float(seg.start), 3),
                    end=round(float(seg.end), 3),
                    text=seg.text.strip(),
                    words=words,
                    avg_logprob=round(float(seg.avg_logprob), 4)
                    if seg.avg_logprob is not None
                    else None,
                )
            )

        language = getattr(info, "language", None)
        lang_prob = getattr(info, "language_probability", None)
        return (
            language,
            round(float(lang_prob), 4) if lang_prob is not None else None,
            segments,
        )


class PyannoteDiarizationBackend:
    """Optional pyannote.audio diarization backend emitting anonymous speaker labels."""

    def __init__(self, model_name: str, auth_token: str | None) -> None:
        self.model_name = model_name
        self.auth_token = auth_token
        self._pipeline = None

    def _get_pipeline(self):
        if not self.auth_token:
            raise AudioExtractionError(
                "Diarization requires VIDEO_AI_DIARIZATION_AUTH_TOKEN and model licence acceptance."
            )
        if self._pipeline is None:
            try:
                from pyannote.audio import Pipeline
            except ImportError as exc:
                raise AudioExtractionError(
                    "pyannote.audio is not installed. Install optional diarization dependencies."
                ) from exc
            self._pipeline = Pipeline.from_pretrained(
                self.model_name,
                use_auth_token=self.auth_token,
            )
        return self._pipeline

    def diarize(self, audio_path: Path) -> list[SpeakerTurn]:
        """Run speaker diarization and return anonymous SPEAKER_XX turns."""
        pipeline = self._get_pipeline()
        diarization = pipeline(str(audio_path))
        mapping: dict[str, str] = {}
        turns: list[SpeakerTurn] = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            anon_label = _normalize_speaker_label(str(speaker), mapping)
            turns.append(
                SpeakerTurn(
                    speaker=anon_label,
                    start=round(float(turn.start), 3),
                    end=round(float(turn.end), 3),
                )
            )
        return turns


class AudioPipeline:
    """Coordinates ASR, optional diarization, and cached transcript JSON persistence."""

    def __init__(
        self,
        settings: Settings,
        asr_backend: ASRBackend | None = None,
        diarization_backend: DiarizationBackend | None = None,
    ) -> None:
        self.settings = settings
        self.asr_backend: ASRBackend = asr_backend or FasterWhisperBackend(
            model_size=settings.asr_model_size,
            device=settings.asr_device,
            compute_type=settings.asr_compute_type,
        )
        self.diarization_backend: DiarizationBackend | None = diarization_backend
        if self.diarization_backend is None and settings.enable_diarization:
            self.diarization_backend = PyannoteDiarizationBackend(
                model_name=settings.diarization_model,
                auth_token=settings.diarization_auth_token,
            )

    @staticmethod
    def artefact_path(job_dir: Path) -> Path:
        """Return the canonical transcript artefact path for a job."""
        return job_dir / "audio" / "transcript.json"

    def run(
        self,
        media_job_id: str,
        audio_path: Path | None,
        job_dir: Path,
        *,
        force: bool = False,
    ) -> TranscriptArtefact:
        """Extract timestamped transcript (or load cached artefact if available)."""
        out_path = self.artefact_path(job_dir)
        if out_path.is_file() and not force:
            logger.info("audio_artefact_cache_hit", path=str(out_path))
            return TranscriptArtefact.model_validate_json(out_path.read_text(encoding="utf-8"))

        if audio_path is None:
            artefact = TranscriptArtefact(
                media_job_id=media_job_id,
                model_name=self.asr_backend.model_name,
                vad_enabled=self.settings.asr_vad_filter,
                diarization_enabled=False,
                segments=[],
            )
            self._write_artefact(out_path, artefact)
            return artefact

        if not audio_path.is_file():
            raise AudioExtractionError(f"Audio file not found: {audio_path}")

        language, lang_prob, segments = self.asr_backend.transcribe(
            audio_path,
            vad_filter=self.settings.asr_vad_filter,
        )

        turns: list[SpeakerTurn] = []
        diarization_used = False
        if self.settings.enable_diarization and self.diarization_backend is not None:
            turns = self.diarization_backend.diarize(audio_path)
            segments = assign_speakers(segments, turns)
            diarization_used = True

        segments = regroup_segments_by_sentence(segments)

        artefact = TranscriptArtefact(
            media_job_id=media_job_id,
            model_name=self.asr_backend.model_name,
            language=language,
            language_probability=lang_prob,
            vad_enabled=self.settings.asr_vad_filter,
            diarization_enabled=diarization_used,
            segments=segments,
            speaker_turns=turns,
        )
        self._write_artefact(out_path, artefact)
        logger.info(
            "audio_extraction_completed",
            segment_count=len(segments),
            diarization_enabled=diarization_used,
        )
        return artefact

    @staticmethod
    def _write_artefact(path: Path, artefact: TranscriptArtefact) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(artefact.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp_path, path)
