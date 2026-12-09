"""End-to-end reproducible evaluation runner over labelled annotation/QA suites."""

import json
import platform
import tempfile
import time
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from video_ai.alignment.builder import AlignmentPipeline
from video_ai.audio.models import TranscriptArtefact, TranscriptSegment
from video_ai.config import Settings
from video_ai.evals.metrics import (
    GroundingCase,
    GroundingEvalMetrics,
    GroundingPrediction,
    RetrievalEvalMetrics,
    SceneEvalMetrics,
    SystemEvalMetrics,
    TimeInterval,
    compute_cer,
    compute_directory_bytes,
    compute_wer,
    evaluate_grounding,
    evaluate_retrieval,
    evaluate_scenes,
)
from video_ai.indexing.embedders import HashingTextEmbedder, TextEmbedder
from video_ai.indexing.pipeline import IndexingPipeline
from video_ai.indexing.store import LocalVectorStore
from video_ai.ingestion.models import AuthorizationMetadata, JobManifest, MediaMetadata
from video_ai.reasoning.models import QuestionRequest
from video_ai.reasoning.qa import GroundedQAService
from video_ai.vision.models import KeyframeRecord, SceneBoundary, VisionArtefact


class EvalReport(BaseModel):
    """Structured evaluation report with environment and measured per-modality metrics."""

    dataset_id: str
    generated_at: datetime
    python_version: str
    platform: str
    text_model: str
    vlm_model: str
    asr_wer: float
    asr_cer: float
    scene_metrics: SceneEvalMetrics
    retrieval_metrics: RetrievalEvalMetrics
    grounding_metrics: GroundingEvalMetrics
    system_metrics: SystemEvalMetrics


def run_evaluation_suite(
    annotation_path: Path,
    questions_path: Path,
    *,
    text_embedder: TextEmbedder | None = None,
    predicted_transcript: TranscriptArtefact | None = None,
    predicted_vision: VisionArtefact | None = None,
) -> EvalReport:
    """Execute per-modality and end-to-end evaluation against labelled files."""
    ann = json.loads(annotation_path.read_text(encoding="utf-8"))
    qa_data = json.loads(questions_path.read_text(encoding="utf-8"))
    dataset_id = str(ann["dataset_id"])
    duration = float(ann["duration_seconds"])
    fps = float(ann["fps"])

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        job_dir = tmp_dir / "jobs" / dataset_id
        job_dir.mkdir(parents=True, exist_ok=True)
        settings = Settings(data_dir=tmp_dir, vector_backend="local")

        transcript = predicted_transcript or TranscriptArtefact(
            media_job_id=dataset_id,
            model_name="reference:annotated",
            segments=[
                TranscriptSegment(
                    segment_id=seg["segment_id"],
                    start=seg["start"],
                    end=seg["end"],
                    text=seg["text"],
                    speaker=seg.get("speaker"),
                )
                for seg in ann["ground_truth_segments"]
            ],
        )

        vision = predicted_vision or VisionArtefact(
            media_job_id=dataset_id,
            detector="reference:annotated",
            scene_threshold=settings.scene_threshold,
            scenes=[
                SceneBoundary(
                    scene_id=sc["scene_id"],
                    start_seconds=sc["start"],
                    end_seconds=sc["end"],
                    duration_seconds=round(sc["end"] - sc["start"], 3),
                    start_frame=int(sc["start"] * fps),
                    end_frame=int(sc["end"] * fps),
                    keyframes=[
                        KeyframeRecord(
                            frame_id=f"{sc['scene_id']}_kf_00",
                            scene_id=sc["scene_id"],
                            timestamp_seconds=round((sc["start"] + sc["end"]) / 2.0, 3),
                            frame_index=int(((sc["start"] + sc["end"]) / 2.0) * fps),
                            image_path=str(job_dir / "vision" / f"{sc['scene_id']}_kf_00.jpg"),
                        )
                    ],
                )
                for sc in ann["ground_truth_scenes"]
            ],
            keyframes=[],
        )
        if not vision.keyframes:
            vision.keyframes = [kf for sc in vision.scenes for kf in sc.keyframes]

        manifest = JobManifest(
            media_job_id=dataset_id,
            source_filename=f"{dataset_id}.mp4",
            source_path=str(job_dir / "raw" / f"{dataset_id}.mp4"),
            sha256="eval",
            authorization=AuthorizationMetadata(authorized=True),
            media_metadata=MediaMetadata(
                duration_seconds=duration,
                fps=fps,
                width=640,
                height=360,
                video_codec="h264",
                file_size_bytes=1,
            ),
        )

        tracemalloc.start()
        t_start = time.perf_counter()

        timeline = AlignmentPipeline(settings).run(
            dataset_id,
            manifest,
            transcript,
            vision,
            job_dir,
        )
        embedder = text_embedder or HashingTextEmbedder(dimension=256)
        indexing = IndexingPipeline(
            settings,
            text_embedder=embedder,
            vector_store=LocalVectorStore(),
        )
        indexing.index_timeline(timeline, job_dir)
        qa_service = GroundedQAService(settings, indexing_pipeline=indexing)

        retrieval_pairs: list[tuple[list[TimeInterval], list[TimeInterval]]] = []
        grounding_pairs: list[tuple[GroundingCase, GroundingPrediction]] = []
        failures = 0

        for q_item in qa_data["questions"]:
            case = GroundingCase.model_validate(q_item)
            try:
                hits = indexing.search(timeline, job_dir, q_item["question"], top_k=5)
                if not case.expected_insufficient and case.expected_interval is not None:
                    retrieval_pairs.append(
                        (
                            [TimeInterval(start=h.start_seconds, end=h.end_seconds) for h in hits],
                            [case.expected_interval],
                        )
                    )

                resp = qa_service.answer(
                    dataset_id,
                    timeline,
                    job_dir,
                    QuestionRequest(question=q_item["question"]),
                )
                cited = [
                    TimeInterval(start=c.start_seconds, end=c.end_seconds) for c in resp.citations
                ]
                # Order citations chronologically when checking multi-event temporal ordering
                if case.ordered_expected_intervals:
                    cited_for_eval = sorted(cited, key=lambda c: c.start)
                else:
                    cited_for_eval = cited

                grounding_pairs.append(
                    (
                        case,
                        GroundingPrediction(
                            insufficient_evidence=resp.insufficient_evidence,
                            answer=resp.answer,
                            evidence_texts=[s.text for s in resp.transcript_snippets],
                            cited_intervals=cited_for_eval,
                        ),
                    )
                )
            except Exception:
                failures += 1

        elapsed = max(1e-6, time.perf_counter() - t_start)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        storage_bytes = compute_directory_bytes(job_dir)

    hyp_text = " ".join(s.text for s in transcript.segments).strip()
    ref_text = str(ann["ground_truth_transcript"])
    pred_scenes = [TimeInterval(start=s.start_seconds, end=s.end_seconds) for s in vision.scenes]
    gt_scenes = [TimeInterval(start=s["start"], end=s["end"]) for s in ann["ground_truth_scenes"]]

    total_queries = len(qa_data["questions"])
    sec_per_min = round((elapsed / duration) * 60.0, 4) if duration > 0 else 0.0
    storage_mb_per_hr = (
        round((storage_bytes / (1024 * 1024)) * (3600.0 / duration), 4) if duration > 0 else 0.0
    )

    return EvalReport(
        dataset_id=dataset_id,
        generated_at=datetime.now(UTC),
        python_version=platform.python_version(),
        platform=platform.platform(),
        text_model=embedder.model_name,
        vlm_model=qa_service.vlm_backend.model_name,
        asr_wer=compute_wer(ref_text, hyp_text),
        asr_cer=compute_cer(ref_text, hyp_text),
        scene_metrics=evaluate_scenes(pred_scenes, gt_scenes),
        retrieval_metrics=evaluate_retrieval(retrieval_pairs),
        grounding_metrics=evaluate_grounding(grounding_pairs),
        system_metrics=SystemEvalMetrics(
            processing_seconds=round(elapsed, 4),
            video_duration_seconds=duration,
            seconds_per_video_minute=sec_per_min,
            peak_traced_memory_mb=round(peak_bytes / (1024 * 1024), 4),
            storage_bytes=storage_bytes,
            storage_mb_per_media_hour=storage_mb_per_hr,
            failure_rate=round(failures / total_queries, 4) if total_queries else 0.0,
        ),
    )
