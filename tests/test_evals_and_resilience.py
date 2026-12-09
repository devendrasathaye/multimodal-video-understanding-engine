"""Unit, resilience, retention, and evaluation tests for M5."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import httpx
import pytest
from workers.tasks import execute_job_pipeline

from video_ai.api.app import create_app
from video_ai.audio.models import TranscriptSegment
from video_ai.audio.pipeline import AudioPipeline
from video_ai.config import Settings
from video_ai.evals.harness import run_evaluation_suite
from video_ai.evals.metrics import (
    GroundingCase,
    GroundingPrediction,
    TimeInterval,
    compute_cer,
    compute_wer,
    evaluate_grounding,
    evaluate_retrieval,
    evaluate_scenes,
)
from video_ai.indexing.embedders import HashingTextEmbedder
from video_ai.indexing.pipeline import IndexingPipeline
from video_ai.indexing.store import LocalVectorStore
from video_ai.ingestion.manifest import ManifestStore
from video_ai.ingestion.models import (
    AuthorizationMetadata,
    JobManifest,
    MediaMetadata,
    PipelineStage,
    StageStatus,
)
from video_ai.media.processor import MediaExtractionResult, MediaPreprocessor
from video_ai.pipeline import ExtractionRunner
from video_ai.vision.models import KeyframeRecord
from video_ai.vision.pipeline import DetectedScene, VisionPipeline


def test_asr_wer_and_cer() -> None:
    """WER and CER match standard Levenshtein edit rates."""
    assert compute_wer("Hello world!", "hello world") == 0.0
    assert compute_cer("abc", "abc") == 0.0
    assert compute_wer("one two three four", "one two five four") == 0.25
    assert compute_cer("hello", "hallo") == 0.2


def test_scene_detection_precision_recall_f1() -> None:
    """Scene evaluation computes 1-to-1 IoU precision, recall, and F1."""
    gt = [
        TimeInterval(start=0.0, end=4.0),
        TimeInterval(start=4.0, end=8.0),
    ]
    pred = [
        TimeInterval(start=0.0, end=3.9),
        TimeInterval(start=10.0, end=12.0),
    ]
    metrics = evaluate_scenes(pred, gt, iou_threshold=0.5)
    assert metrics.true_positives == 1
    assert metrics.precision == 0.5
    assert metrics.recall == 0.5
    assert metrics.f1 == 0.5


def test_retrieval_metrics_recall_mrr_ndcg() -> None:
    """Retrieval evaluation computes Recall@K, MRR, and nDCG@5 accurately."""
    queries = [
        (
            [TimeInterval(start=0.0, end=4.0), TimeInterval(start=4.0, end=8.0)],
            [TimeInterval(start=0.0, end=4.0)],
        ),
        (
            [TimeInterval(start=0.0, end=4.0), TimeInterval(start=4.0, end=8.0)],
            [TimeInterval(start=4.0, end=8.0)],
        ),
    ]
    metrics = evaluate_retrieval(queries, iou_threshold=0.5)
    assert metrics.query_count == 2
    assert metrics.recall_at_1 == 0.5
    assert metrics.recall_at_3 == 1.0
    assert metrics.mrr == 0.75
    assert 0.8 <= metrics.ndcg_at_5 <= 1.0


def test_grounding_metrics_claim_support_timestamps_and_order() -> None:
    """Grounding evaluation checks claim support, insufficient accuracy, timestamps, and order."""
    cases = [
        (
            GroundingCase(
                question_id="q1",
                expected_insufficient=False,
                expected_keywords=["faiss", "latency"],
                expected_interval=TimeInterval(start=5.0, end=10.0),
                ordered_expected_intervals=[
                    TimeInterval(start=0.0, end=4.0),
                    TimeInterval(start=5.0, end=10.0),
                ],
            ),
            GroundingPrediction(
                insufficient_evidence=False,
                answer="FAISS benchmarks latency.",
                evidence_texts=["Next we benchmark retrieval latency using FAISS."],
                cited_intervals=[
                    TimeInterval(start=0.0, end=4.0),
                    TimeInterval(start=5.0, end=10.0),
                ],
            ),
        ),
        (
            GroundingCase(question_id="q2", expected_insufficient=True),
            GroundingPrediction(insufficient_evidence=True, answer="Insufficient evidence."),
        ),
    ]
    metrics = evaluate_grounding(cases, timestamp_tolerance_seconds=1.0)
    assert metrics.claim_support_rate == 1.0
    assert metrics.insufficient_evidence_accuracy == 1.0
    assert metrics.timestamp_tolerance_accuracy == 1.0
    assert metrics.event_order_accuracy == 1.0


def test_eval_harness_runs_on_sample_dataset() -> None:
    """run_evaluation_suite produces reproducible non-empty metrics on sample_01."""
    report = run_evaluation_suite(
        Path("evals/annotations/sample_01.json"),
        Path("evals/questions/sample_01.json"),
    )
    assert report.dataset_id == "sample_01"
    assert report.asr_wer == 0.0
    assert report.scene_metrics.f1 == 1.0
    assert report.retrieval_metrics.query_count == 4
    assert report.retrieval_metrics.recall_at_1 >= 0.75
    assert report.retrieval_metrics.recall_at_5 >= 0.75
    assert 0.0 <= report.retrieval_metrics.ndcg_at_5 <= 1.0
    assert report.grounding_metrics.case_count == 5
    assert report.grounding_metrics.insufficient_evidence_accuracy == 1.0
    assert report.system_metrics.failure_rate == 0.0
    assert report.system_metrics.storage_bytes > 0


def test_worker_execute_job_pipeline_resumes_idempotently(tmp_path: Path) -> None:
    """execute_job_pipeline runs preprocessing if pending and completes M2-M3 stages."""
    settings = Settings(data_dir=tmp_path, vector_backend="local", max_keyframes_per_scene=1)
    store = ManifestStore(tmp_path)
    job_id = "job-worker"
    job_dir = store.job_dir(job_id)
    raw_video = job_dir / "raw/clip.mp4"
    raw_video.parent.mkdir(parents=True, exist_ok=True)
    raw_video.write_bytes(b"mp4")

    store.save(
        JobManifest(
            media_job_id=job_id,
            source_filename="clip.mp4",
            source_path=str(raw_video),
            sha256="abc",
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

    mock_proc = MagicMock(spec=MediaPreprocessor)

    def fake_process(video_path: Path, j_dir: Path, meta: MediaMetadata, cfg: Settings):
        audio = j_dir / "media/audio.wav"
        frames_dir = j_dir / "media/frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        audio.write_bytes(b"wav")
        frame = frames_dir / "frame_000001.jpg"
        frame.write_bytes(b"jpg")
        return MediaExtractionResult(
            audio_path=str(audio),
            frames_dir=str(frames_dir),
            frame_paths=[str(frame)],
            thumbnail_path=None,
        )

    mock_proc.process.side_effect = fake_process

    class _StubASR:
        model_name = "stub-asr"

        def transcribe(self, audio_path: Path, *, vad_filter: bool = True):
            return (
                "en",
                0.99,
                [TranscriptSegment(segment_id="asr_0", start=0.0, end=4.0, text="hi")],
            )

    class _StubScenes:
        detector_name = "stub-scene"

        def detect_scenes(self, video_path: Path, **kwargs):
            return [DetectedScene(0.0, 4.0, 0, 96)]

    class _StubKFs:
        def extract_keyframes(self, video_path: Path, scenes, keyframes_dir: Path, **kwargs):
            keyframes_dir.mkdir(parents=True, exist_ok=True)
            img = keyframes_dir / "scene_0000_kf_00.jpg"
            img.write_bytes(b"jpg")
            return {
                0: [
                    KeyframeRecord(
                        frame_id="scene_0000_kf_00",
                        scene_id="scene_0000",
                        timestamp_seconds=2.0,
                        frame_index=48,
                        image_path=str(img),
                    )
                ]
            }

    runner = ExtractionRunner(
        settings,
        manifest_store=store,
        audio_pipeline=AudioPipeline(settings, asr_backend=_StubASR()),
        vision_pipeline=VisionPipeline(
            settings,
            scene_detector=_StubScenes(),
            keyframe_extractor=_StubKFs(),
        ),
        indexing_pipeline=IndexingPipeline(
            settings,
            text_embedder=HashingTextEmbedder(),
            vector_store=LocalVectorStore(),
        ),
    )

    result = execute_job_pipeline(job_id, settings, runner=runner, preprocessor=mock_proc)
    assert result["segment_count"] == 1
    assert result["chunk_count"] == 1
    assert mock_proc.process.call_count == 1

    # Re-running does not invoke preprocessing again
    execute_job_pipeline(job_id, settings, runner=runner, preprocessor=mock_proc)
    assert mock_proc.process.call_count == 1


@pytest.mark.asyncio
async def test_status_delete_and_retention_cleanup(tmp_path: Path) -> None:
    """GET /status reports errors/progress, DELETE removes artefacts, cleanup expires old jobs."""
    settings = Settings(environment="test", log_level="WARNING", data_dir=tmp_path)
    app = create_app(settings)
    store = ManifestStore(tmp_path)
    app.state.manifest_store = store

    job_id = str(uuid4())
    job_dir = store.job_dir(job_id)
    (job_dir / "raw").mkdir(parents=True, exist_ok=True)
    (job_dir / "raw/clip.mp4").write_bytes(b"mp4")

    store.save(
        JobManifest(
            media_job_id=job_id,
            source_filename="clip.mp4",
            source_path=str(job_dir / "raw/clip.mp4"),
            sha256="123",
            authorization=AuthorizationMetadata(authorized=True),
        )
    )
    store.update_stage(job_id, PipelineStage.INGESTION, StageStatus.COMPLETED)
    store.update_stage(
        job_id,
        PipelineStage.AUDIO_EXTRACTION,
        StageStatus.FAILED,
        error="ASR timeout",
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        status_resp = await client.get(f"/videos/{job_id}/status")
        assert status_resp.status_code == 200
        body = status_resp.json()
        assert body["overall_status"] == "failed"
        assert body["errors"]["audio_extraction"] == "ASR timeout"

        del_resp = await client.delete(f"/videos/{job_id}")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True
        assert not job_dir.exists()

        missing_resp = await client.get(f"/videos/{job_id}/status")
        assert missing_resp.status_code == 404

    # Retention cleanup removes expired jobs and preserves fresh ones
    old_job = JobManifest(
        media_job_id="old-job",
        source_filename="old.mp4",
        source_path="old.mp4",
        sha256="000",
        authorization=AuthorizationMetadata(authorized=True),
    )
    store.save(old_job)
    # Manually backdate updated_at in persisted file
    old_loaded = store.load("old-job")
    old_loaded.updated_at = datetime.now(UTC) - timedelta(hours=200)
    store.manifest_path("old-job").write_text(old_loaded.model_dump_json(), encoding="utf-8")

    fresh_job = JobManifest(
        media_job_id="fresh-job",
        source_filename="fresh.mp4",
        source_path="fresh.mp4",
        sha256="111",
        authorization=AuthorizationMetadata(authorized=True),
    )
    store.save(fresh_job)

    removed = store.cleanup_expired(max_age_hours=168.0)
    assert removed == ["old-job"]
    assert not store.exists("old-job")
    assert store.exists("fresh-job")
