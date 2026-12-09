"""Unit and orchestration tests for M2 audio ASR, diarization, vision, and stage caching."""

import threading
from pathlib import Path

import pytest

from video_ai.audio.models import SpeakerTurn, TranscriptSegment, WordTimestamp
from video_ai.audio.pipeline import (
    AudioPipeline,
    _normalize_speaker_label,
    assign_speakers,
    regroup_segments_by_sentence,
)
from video_ai.config import Settings
from video_ai.ingestion.manifest import ManifestStore
from video_ai.ingestion.models import (
    AuthorizationMetadata,
    JobManifest,
    MediaMetadata,
    PipelineStage,
    StageStatus,
)
from video_ai.pipeline import ExtractionRunner
from video_ai.vision.models import KeyframeRecord
from video_ai.vision.pipeline import (
    DetectedScene,
    VisionExtractionError,
    VisionPipeline,
    _plan_keyframe_targets,
    select_keyframe_timestamps,
)


class _FakeASRBackend:
    model_name = "fake-whisper:tiny"

    def __init__(self, segments: list[TranscriptSegment]) -> None:
        self.segments = segments
        self.calls = 0

    def transcribe(
        self,
        audio_path: Path,
        *,
        vad_filter: bool = True,
    ) -> tuple[str | None, float | None, list[TranscriptSegment]]:
        self.calls += 1
        return "en", 0.99, self.segments


class _FakeDiarizationBackend:
    def __init__(self, turns: list[SpeakerTurn]) -> None:
        self.turns = turns
        self.calls = 0

    def diarize(self, audio_path: Path) -> list[SpeakerTurn]:
        self.calls += 1
        return self.turns


class _FakeSceneDetector:
    detector_name = "fake-scenedetect"

    def __init__(self, scenes: list[DetectedScene], *, fail: bool = False) -> None:
        self.scenes = scenes
        self.fail = fail
        self.calls = 0

    def detect_scenes(
        self,
        video_path: Path,
        *,
        threshold: float,
        min_scene_len_seconds: float,
        duration_seconds: float | None = None,
        fps: float | None = None,
    ) -> list[DetectedScene]:
        self.calls += 1
        if self.fail:
            raise VisionExtractionError("simulated scene detection failure")
        return self.scenes


class _FakeKeyframeExtractor:
    def __init__(self) -> None:
        self.calls = 0

    def extract_keyframes(
        self,
        video_path: Path,
        scenes: list[DetectedScene],
        keyframes_dir: Path,
        *,
        max_keyframes_per_scene: int,
    ) -> dict[int, list[KeyframeRecord]]:
        self.calls += 1
        keyframes_dir.mkdir(parents=True, exist_ok=True)
        out: dict[int, list[KeyframeRecord]] = {}
        for idx, scene in enumerate(scenes):
            scene_id = f"scene_{idx:04d}"
            timestamps = select_keyframe_timestamps(
                scene.start_seconds,
                scene.end_seconds,
                max_keyframes_per_scene,
            )
            records: list[KeyframeRecord] = []
            for kf_idx, ts in enumerate(timestamps):
                img = keyframes_dir / f"{scene_id}_kf_{kf_idx:02d}.jpg"
                img.write_bytes(b"fake-jpg")
                records.append(
                    KeyframeRecord(
                        frame_id=f"{scene_id}_kf_{kf_idx:02d}",
                        scene_id=scene_id,
                        timestamp_seconds=ts,
                        frame_index=int(ts * 24),
                        image_path=str(img),
                        sharpness_score=100.0,
                    )
                )
            out[idx] = records
        return out


def test_assign_speakers_and_anonymous_normalization() -> None:
    """Speaker assignment matches max overlap and normalizes labels anonymously."""
    mapping: dict[str, str] = {}
    assert _normalize_speaker_label("SPEAKER_02", mapping) == "SPEAKER_02"
    assert _normalize_speaker_label("Alice", mapping) == "SPEAKER_00"
    assert _normalize_speaker_label("Bob", mapping) == "SPEAKER_01"
    assert _normalize_speaker_label("Alice", mapping) == "SPEAKER_00"

    segments = [
        TranscriptSegment(segment_id="asr_0000", start=0.0, end=2.0, text="Hello there"),
        TranscriptSegment(segment_id="asr_0001", start=2.5, end=5.0, text="Welcome back"),
    ]
    turns = [
        SpeakerTurn(speaker="SPEAKER_00", start=0.0, end=2.2),
        SpeakerTurn(speaker="SPEAKER_01", start=2.3, end=5.5),
    ]
    assigned = assign_speakers(segments, turns)
    assert assigned[0].speaker == "SPEAKER_00"
    assert assigned[1].speaker == "SPEAKER_01"


def test_audio_pipeline_transcribe_diarize_and_cache(tmp_path: Path) -> None:
    """AudioPipeline persists transcript.json and reuses cache unless forced."""
    job_dir = tmp_path / "jobs/job-audio"
    audio_path = job_dir / "media/audio.wav"
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    audio_path.write_bytes(b"wav")

    asr = _FakeASRBackend(
        segments=[
            TranscriptSegment(
                segment_id="asr_0000",
                start=0.2,
                end=1.8,
                text="Testing multimodal engine.",
                words=[WordTimestamp(word="Testing", start=0.2, end=0.7, probability=0.95)],
            )
        ]
    )
    diarizer = _FakeDiarizationBackend(
        turns=[SpeakerTurn(speaker="SPEAKER_00", start=0.0, end=2.0)]
    )
    settings = Settings(data_dir=tmp_path, enable_diarization=True)
    pipeline = AudioPipeline(settings, asr_backend=asr, diarization_backend=diarizer)

    first = pipeline.run("job-audio", audio_path, job_dir)
    assert first.language == "en"
    assert first.diarization_enabled is True
    assert first.segments[0].speaker == "SPEAKER_00"
    assert (job_dir / "audio/transcript.json").is_file()
    assert asr.calls == 1
    assert diarizer.calls == 1

    # Second run reuses cached transcript.json
    second = pipeline.run("job-audio", audio_path, job_dir)
    assert second.segments == first.segments
    assert asr.calls == 1
    assert diarizer.calls == 1

    # Forced run recomputes
    pipeline.run("job-audio", audio_path, job_dir, force=True)
    assert asr.calls == 2
    assert diarizer.calls == 2


def test_audio_pipeline_handles_silent_video(tmp_path: Path) -> None:
    """AudioPipeline writes an empty transcript artefact when a video has no audio."""
    job_dir = tmp_path / "jobs/job-silent"
    asr = _FakeASRBackend(segments=[])
    pipeline = AudioPipeline(Settings(data_dir=tmp_path), asr_backend=asr)

    artefact = pipeline.run("job-silent", None, job_dir)
    assert artefact.segments == []
    assert (job_dir / "audio/transcript.json").is_file()
    assert asr.calls == 0


def test_select_keyframe_timestamps_deterministic() -> None:
    """select_keyframe_timestamps picks evenly spaced interior timestamps."""
    assert select_keyframe_timestamps(0.0, 4.0, 1) == [2.0]
    assert select_keyframe_timestamps(0.0, 4.0, 3) == [1.0, 2.0, 3.0]
    assert select_keyframe_timestamps(2.0, 2.0, 3) == []


def test_vision_pipeline_detect_extract_and_cache(tmp_path: Path) -> None:
    """VisionPipeline persists scenes/keyframes and invalidates cache if files disappear."""
    job_dir = tmp_path / "jobs/job-vision"
    video_path = job_dir / "raw/clip.mp4"
    video_path.parent.mkdir(parents=True, exist_ok=True)
    video_path.write_bytes(b"mp4")

    detector = _FakeSceneDetector(
        scenes=[
            DetectedScene(start_seconds=0.0, end_seconds=2.0, start_frame=0, end_frame=48),
            DetectedScene(start_seconds=2.0, end_seconds=4.0, start_frame=48, end_frame=96),
        ]
    )
    extractor = _FakeKeyframeExtractor()
    settings = Settings(data_dir=tmp_path, max_keyframes_per_scene=2)
    pipeline = VisionPipeline(settings, scene_detector=detector, keyframe_extractor=extractor)

    first = pipeline.run("job-vision", video_path, job_dir)
    assert len(first.scenes) == 2
    assert len(first.keyframes) == 4
    assert (job_dir / "vision/scenes.json").is_file()
    assert detector.calls == 1
    assert extractor.calls == 1

    # Cache hit
    second = pipeline.run("job-vision", video_path, job_dir)
    assert len(second.keyframes) == 4
    assert detector.calls == 1

    # Delete one keyframe file -> cache is incomplete -> rebuilds
    Path(first.keyframes[0].image_path).unlink()
    pipeline.run("job-vision", video_path, job_dir)
    assert detector.calls == 2
    assert extractor.calls == 2


def test_extraction_runner_resumability_and_failure_recovery(tmp_path: Path) -> None:
    """Failed vision stage leaves completed audio cached so resume skips ASR."""
    settings = Settings(data_dir=tmp_path, max_keyframes_per_scene=1)
    store = ManifestStore(tmp_path)
    job_id = "job-resume"
    job_dir = store.job_dir(job_id)

    raw_video = job_dir / "raw/demo.mp4"
    audio_wav = job_dir / "media/audio.wav"
    raw_video.parent.mkdir(parents=True, exist_ok=True)
    audio_wav.parent.mkdir(parents=True, exist_ok=True)
    raw_video.write_bytes(b"mp4")
    audio_wav.write_bytes(b"wav")

    manifest = JobManifest(
        media_job_id=job_id,
        source_filename="demo.mp4",
        source_path=str(raw_video),
        sha256="deadbeef",
        authorization=AuthorizationMetadata(authorized=True),
        media_metadata=MediaMetadata(
            duration_seconds=4.0,
            fps=24.0,
            width=320,
            height=240,
            video_codec="h264",
            audio_codec="aac",
            audio_sample_rate=16000,
            has_audio=True,
            file_size_bytes=3,
        ),
    )
    store.save(manifest)
    store.update_stage(job_id, PipelineStage.INGESTION, StageStatus.COMPLETED)
    store.update_stage(
        job_id,
        PipelineStage.MEDIA_PREPROCESSING,
        StageStatus.COMPLETED,
        artefacts={"audio": str(audio_wav)},
    )

    asr = _FakeASRBackend(
        segments=[TranscriptSegment(segment_id="asr_0000", start=0.0, end=2.0, text="Hello world")]
    )
    failing_detector = _FakeSceneDetector(scenes=[], fail=True)
    extractor = _FakeKeyframeExtractor()

    runner = ExtractionRunner(
        settings,
        manifest_store=store,
        audio_pipeline=AudioPipeline(settings, asr_backend=asr),
        vision_pipeline=VisionPipeline(
            settings,
            scene_detector=failing_detector,
            keyframe_extractor=extractor,
        ),
    )

    with pytest.raises(VisionExtractionError):
        runner.run_extraction(job_id)

    after_fail = store.load(job_id)
    assert after_fail.stages[PipelineStage.AUDIO_EXTRACTION].status == StageStatus.COMPLETED
    assert after_fail.stages[PipelineStage.VISUAL_EXTRACTION].status == StageStatus.FAILED
    assert "simulated scene detection failure" in (
        after_fail.stages[PipelineStage.VISUAL_EXTRACTION].error or ""
    )

    # Fix detector and resume: audio must NOT re-run
    working_detector = _FakeSceneDetector(
        scenes=[DetectedScene(start_seconds=0.0, end_seconds=4.0, start_frame=0, end_frame=96)]
    )
    resumed_runner = ExtractionRunner(
        settings,
        manifest_store=store,
        audio_pipeline=AudioPipeline(settings, asr_backend=asr),
        vision_pipeline=VisionPipeline(
            settings,
            scene_detector=working_detector,
            keyframe_extractor=extractor,
        ),
    )

    outputs = resumed_runner.run_extraction(job_id)
    assert asr.calls == 1
    assert working_detector.calls == 1
    assert outputs.manifest.stages[PipelineStage.AUDIO_EXTRACTION].status == StageStatus.COMPLETED
    assert outputs.manifest.stages[PipelineStage.VISUAL_EXTRACTION].status == StageStatus.COMPLETED
    assert outputs.transcript.segments[0].text == "Hello world"
    assert len(outputs.vision.keyframes) == 1


def test_plan_keyframe_targets_single_pass_clamping() -> None:
    """_plan_keyframe_targets computes bounded sequential windows without exceeding total frames."""
    scenes = [
        DetectedScene(start_seconds=0.0, end_seconds=2.0, start_frame=0, end_frame=48),
        DetectedScene(start_seconds=2.0, end_seconds=4.0, start_frame=48, end_frame=96),
    ]
    targets = _plan_keyframe_targets(scenes, fps=24.0, total_frames=96, max_keyframes_per_scene=1)
    assert len(targets) == 2
    assert targets[0].window_start == 23
    assert targets[0].window_end == 25
    assert targets[1].window_start == 71
    assert targets[1].window_end == 73


def test_extraction_runner_parallel_audio_and_vision(tmp_path: Path) -> None:
    """ExtractionRunner runs audio and visual extraction concurrently and safely updates manifest."""
    settings = Settings(data_dir=tmp_path, max_keyframes_per_scene=1)
    store = ManifestStore(tmp_path)
    job_id = "job-parallel"
    job_dir = store.job_dir(job_id)

    raw_video = job_dir / "raw/demo.mp4"
    audio_wav = job_dir / "media/audio.wav"
    raw_video.parent.mkdir(parents=True, exist_ok=True)
    audio_wav.parent.mkdir(parents=True, exist_ok=True)
    raw_video.write_bytes(b"mp4")
    audio_wav.write_bytes(b"wav")

    store.save(
        JobManifest(
            media_job_id=job_id,
            source_filename="demo.mp4",
            source_path=str(raw_video),
            sha256="deadbeef",
            authorization=AuthorizationMetadata(authorized=True),
            media_metadata=MediaMetadata(
                duration_seconds=4.0,
                fps=24.0,
                width=320,
                height=240,
                video_codec="h264",
                has_audio=True,
                file_size_bytes=3,
            ),
        )
    )
    store.update_stage(job_id, PipelineStage.INGESTION, StageStatus.COMPLETED)
    store.update_stage(
        job_id,
        PipelineStage.MEDIA_PREPROCESSING,
        StageStatus.COMPLETED,
        artefacts={"audio": str(audio_wav)},
    )

    barrier = threading.Barrier(2, timeout=3.0)

    class _BarrierASR:
        model_name = "barrier-asr"

        def transcribe(self, audio_path: Path, *, vad_filter: bool = True):
            barrier.wait()
            return (
                "en",
                0.99,
                [TranscriptSegment(segment_id="asr_0", start=0.0, end=2.0, text="hi")],
            )

    class _BarrierScenes:
        detector_name = "barrier-scenes"

        def detect_scenes(self, video_path: Path, **kwargs):
            barrier.wait()
            return [DetectedScene(0.0, 4.0, 0, 96)]

    runner = ExtractionRunner(
        settings,
        manifest_store=store,
        audio_pipeline=AudioPipeline(settings, asr_backend=_BarrierASR()),
        vision_pipeline=VisionPipeline(
            settings,
            scene_detector=_BarrierScenes(),
            keyframe_extractor=_FakeKeyframeExtractor(),
        ),
    )

    outputs = runner.run_extraction(job_id)
    assert outputs.manifest.stages[PipelineStage.AUDIO_EXTRACTION].status == StageStatus.COMPLETED
    assert outputs.manifest.stages[PipelineStage.VISUAL_EXTRACTION].status == StageStatus.COMPLETED


def test_regroup_segments_by_sentence_merges_clauses_and_splits_boundaries() -> None:
    """regroup_segments_by_sentence joins split clauses and splits on punctuation/speaker/pause."""
    segments = [
        TranscriptSegment(
            segment_id="asr_0000",
            start=0.0,
            end=1.5,
            text="We are the United States",
            speaker="SPEAKER_00",
            words=[
                WordTimestamp(word="We", start=0.0, end=0.3),
                WordTimestamp(word="are", start=0.3, end=0.6),
                WordTimestamp(word="the", start=0.6, end=0.9),
                WordTimestamp(word="United", start=0.9, end=1.2),
                WordTimestamp(word="States.", start=1.2, end=1.5),
            ],
        ),
        TranscriptSegment(
            segment_id="asr_0001",
            start=1.8,
            end=2.5,
            text="Next sentence starts",
            speaker="SPEAKER_00",
            words=[
                WordTimestamp(word="Next", start=1.8, end=2.1),
                WordTimestamp(word="sentence", start=2.1, end=2.3),
                WordTimestamp(word="starts", start=2.3, end=2.5),
            ],
        ),
        TranscriptSegment(
            segment_id="asr_0002",
            start=2.7,
            end=3.4,
            text="and finishes here.",
            speaker="SPEAKER_00",
            words=[
                WordTimestamp(word="and", start=2.7, end=2.9),
                WordTimestamp(word="finishes", start=2.9, end=3.1),
                WordTimestamp(word="here.", start=3.1, end=3.4),
            ],
        ),
        TranscriptSegment(
            segment_id="asr_0003",
            start=3.6,
            end=4.2,
            text="Different speaker.",
            speaker="SPEAKER_01",
            words=[
                WordTimestamp(word="Different", start=3.6, end=3.9),
                WordTimestamp(word="speaker.", start=3.9, end=4.2),
            ],
        ),
    ]

    regrouped = regroup_segments_by_sentence(segments)
    assert len(regrouped) == 3
    assert regrouped[0].text == "We are the United States."
    assert regrouped[1].text == "Next sentence starts and finishes here."
    assert regrouped[1].start == 1.8
    assert regrouped[1].end == 3.4
    assert regrouped[2].text == "Different speaker."
    assert regrouped[2].speaker == "SPEAKER_01"
