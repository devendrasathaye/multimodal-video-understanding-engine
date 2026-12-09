"""Unit, grounding, and end-to-end vertical slice tests for M4 VLM and QA."""

from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

from video_ai.alignment.builder import align_timeline
from video_ai.alignment.models import AlignedSegment, TimelineKeyframe, UnifiedTimeline
from video_ai.api.app import create_app
from video_ai.audio.models import TranscriptArtefact, TranscriptSegment
from video_ai.audio.pipeline import AudioPipeline
from video_ai.config import Settings
from video_ai.indexing.embedders import HashingTextEmbedder
from video_ai.indexing.models import RetrievalHit
from video_ai.indexing.pipeline import IndexingPipeline
from video_ai.indexing.store import LocalVectorStore
from video_ai.ingestion.manifest import ManifestStore
from video_ai.ingestion.models import MediaMetadata
from video_ai.ingestion.service import IngestionService
from video_ai.media.processor import MediaExtractionResult, MediaPreprocessor
from video_ai.pipeline import ExtractionRunner
from video_ai.reasoning.models import QuestionRequest
from video_ai.reasoning.qa import GroundedQAService, build_bounded_context
from video_ai.vision.models import KeyframeRecord, SceneBoundary, VisionArtefact
from video_ai.vision.pipeline import DetectedScene, VisionPipeline
from video_ai.vision.vlm import (
    BLIPCaptionerBackend,
    ExtractiveEvidenceBackend,
    OpenAICompatibleVLMBackend,
    build_caption_backend,
    build_vlm_backend,
)


class _StubVLM:
    model_name = "stub-vlm"

    def __init__(self, reply: str | None = None) -> None:
        self.reply = reply
        self.seen_frames: list[Path] = []
        self.calls = 0

    def caption_frame(self, image_path: Path, *, prompt: str = "") -> str:
        return f"Caption for {image_path.name}"

    def answer_with_evidence(
        self,
        question: str,
        context_text: str,
        frame_paths: list[Path],
    ) -> str:
        self.calls += 1
        self.seen_frames = list(frame_paths)
        if self.reply is not None:
            return self.reply
        return f"Observed in [5.00-10.00]: {context_text.splitlines()[1]}"


class _StubASR:
    model_name = "stub-asr"

    def transcribe(
        self,
        audio_path: Path,
        *,
        vad_filter: bool = True,
    ) -> tuple[str | None, float | None, list[TranscriptSegment]]:
        return (
            "en",
            0.99,
            [
                TranscriptSegment(
                    segment_id="asr_0000",
                    start=0.5,
                    end=4.5,
                    text="First we initialize the Postgres database schema.",
                    speaker="SPEAKER_00",
                ),
                TranscriptSegment(
                    segment_id="asr_0001",
                    start=5.5,
                    end=9.5,
                    text="Next we benchmark retrieval latency using FAISS.",
                    speaker="SPEAKER_01",
                ),
            ],
        )


class _StubSceneDetector:
    detector_name = "stub-scene"

    def detect_scenes(
        self,
        video_path: Path,
        *,
        threshold: float,
        min_scene_len_seconds: float,
        duration_seconds: float | None = None,
        fps: float | None = None,
    ) -> list[DetectedScene]:
        return [
            DetectedScene(0.0, 5.0, 0, 120),
            DetectedScene(5.0, 10.0, 120, 240),
        ]


class _StubKeyframeExtractor:
    def extract_keyframes(
        self,
        video_path: Path,
        scenes: list[DetectedScene],
        keyframes_dir: Path,
        *,
        max_keyframes_per_scene: int,
    ) -> dict[int, list[KeyframeRecord]]:
        keyframes_dir.mkdir(parents=True, exist_ok=True)
        out: dict[int, list[KeyframeRecord]] = {}
        for idx, scene in enumerate(scenes):
            scene_id = f"scene_{idx:04d}"
            img = keyframes_dir / f"{scene_id}_kf_00.jpg"
            img.write_bytes(b"fake-jpeg")
            ts = round((scene.start_seconds + scene.end_seconds) / 2.0, 3)
            out[idx] = [
                KeyframeRecord(
                    frame_id=f"{scene_id}_kf_00",
                    scene_id=scene_id,
                    timestamp_seconds=ts,
                    frame_index=int(ts * 24),
                    image_path=str(img),
                    sharpness_score=80.0,
                )
            ]
        return out


def test_build_bounded_context_respects_limits(tmp_path: Path) -> None:
    """build_bounded_context caps context characters and number of inspected frames."""
    kf0 = tmp_path / "f0.jpg"
    kf1 = tmp_path / "f1.jpg"
    kf0.write_bytes(b"0")
    kf1.write_bytes(b"1")

    timeline = UnifiedTimeline(
        media_job_id="job-ctx",
        duration_seconds=10.0,
        duration_ms=10000,
        fps=24.0,
        segments=[
            AlignedSegment(
                segment_id="seg_0000",
                media_job_id="job-ctx",
                scene_id="scene_0000",
                start_seconds=0.0,
                end_seconds=5.0,
                start_ms=0,
                end_ms=5000,
                duration_seconds=5.0,
                transcript_text="First short segment.",
                speakers=["SPEAKER_00"],
                keyframes=[
                    TimelineKeyframe(
                        frame_id="kf_00",
                        scene_id="scene_0000",
                        timestamp_seconds=2.5,
                        timestamp_ms=2500,
                        frame_index=60,
                        image_path=str(kf0),
                        caption="A terminal window.",
                    )
                ],
                preview_frame_path=str(kf0),
            ),
            AlignedSegment(
                segment_id="seg_0001",
                media_job_id="job-ctx",
                scene_id="scene_0001",
                start_seconds=5.0,
                end_seconds=10.0,
                start_ms=5000,
                end_ms=10000,
                duration_seconds=5.0,
                transcript_text="Second segment " + ("extra " * 40),
                keyframes=[
                    TimelineKeyframe(
                        frame_id="kf_01",
                        scene_id="scene_0001",
                        timestamp_seconds=7.5,
                        timestamp_ms=7500,
                        frame_index=180,
                        image_path=str(kf1),
                    )
                ],
                preview_frame_path=str(kf1),
            ),
        ],
    )
    hits = [
        RetrievalHit(
            segment_id="seg_0000",
            media_job_id="job-ctx",
            score=0.9,
            start_seconds=0.0,
            end_seconds=5.0,
        ),
        RetrievalHit(
            segment_id="seg_0001",
            media_job_id="job-ctx",
            score=0.8,
            start_seconds=5.0,
            end_seconds=10.0,
        ),
    ]

    context, citations, frame_refs, snippets, frame_paths = build_bounded_context(
        hits,
        timeline,
        max_chars=150,
        max_frames=1,
    )
    assert len(context) <= 150
    assert len(citations) == 1
    assert citations[0].segment_id == "seg_0000"
    assert len(frame_refs) == 1
    assert len(snippets) == 1
    assert frame_paths == [kf0]


def test_qa_insufficient_evidence_and_vlm_grounding(tmp_path: Path) -> None:
    """QA returns insufficient_evidence=True when retrieval or VLM lacks support."""
    settings = Settings(data_dir=tmp_path, vector_backend="local", qa_min_retrieval_score=0.1)
    job_dir = tmp_path / "jobs/job-qa"
    kf_dir = job_dir / "vision/keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    img0 = kf_dir / "scene_0000_kf_00.jpg"
    img0.write_bytes(b"jpg")

    transcript = TranscriptArtefact(
        media_job_id="job-qa",
        model_name="stub",
        segments=[
            TranscriptSegment(
                segment_id="asr_0000",
                start=0.5,
                end=4.5,
                text="Training a speech recognition model on audio.",
                speaker="SPEAKER_00",
            )
        ],
    )
    vision = VisionArtefact(
        media_job_id="job-qa",
        detector="stub",
        scene_threshold=27.0,
        scenes=[
            SceneBoundary(
                scene_id="scene_0000",
                start_seconds=0.0,
                end_seconds=5.0,
                duration_seconds=5.0,
                start_frame=0,
                end_frame=120,
            )
        ],
        keyframes=[
            KeyframeRecord(
                frame_id="scene_0000_kf_00",
                scene_id="scene_0000",
                timestamp_seconds=2.5,
                frame_index=60,
                image_path=str(img0),
            )
        ],
    )
    timeline = align_timeline(
        media_job_id="job-qa",
        duration_seconds=5.0,
        fps=24.0,
        transcript=transcript,
        vision=vision,
    )

    indexing = IndexingPipeline(
        settings,
        text_embedder=HashingTextEmbedder(dimension=256),
        vector_store=LocalVectorStore(),
    )
    indexing.index_timeline(timeline, job_dir)

    vlm = _StubVLM()
    qa = GroundedQAService(settings, indexing_pipeline=indexing, vlm_backend=vlm)

    # Unrelated question -> 0 score -> insufficient evidence without invoking VLM
    missing = qa.answer(
        "job-qa",
        timeline,
        job_dir,
        QuestionRequest(question="What recipe is used for chocolate cake?"),
    )
    assert missing.insufficient_evidence is True
    assert missing.citations == []
    assert vlm.calls == 0

    # Supported question -> invokes VLM with keyframe and returns timestamp citations
    grounded = qa.answer(
        "job-qa",
        timeline,
        job_dir,
        QuestionRequest(question="What model is being trained on audio?"),
    )
    assert grounded.insufficient_evidence is False
    assert vlm.calls == 1
    assert vlm.seen_frames == [img0]
    assert grounded.citations[0].start_seconds == 0.0
    assert grounded.citations[0].end_seconds == 5.0
    assert grounded.transcript_snippets[0].speaker == "SPEAKER_00"

    # VLM explicitly states insufficient evidence -> flag propagated
    vlm_uncertain = _StubVLM(reply="Insufficient evidence in the frame to determine the brand.")
    qa_uncertain = GroundedQAService(
        settings, indexing_pipeline=indexing, vlm_backend=vlm_uncertain
    )
    uncertain_resp = qa_uncertain.answer(
        "job-qa",
        timeline,
        job_dir,
        QuestionRequest(question="What brand is the microphone?"),
    )
    assert uncertain_resp.insufficient_evidence is True


def test_openai_compatible_vlm_backend_sends_multimodal_payload(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """OpenAICompatibleVLMBackend posts base64 image URLs and bearer auth."""
    img = tmp_path / "frame.jpg"
    img.write_bytes(b"jpeg-bytes")

    captured: dict = {}

    def fake_post(url: str, json: dict, headers: dict, timeout: float):
        captured["url"] = url
        captured["json"] = json
        captured["headers"] = headers
        return httpx.Response(
            status_code=200,
            json={"choices": [{"message": {"content": "A person speaking [0.0-5.0]."}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", fake_post)

    client = OpenAICompatibleVLMBackend(
        api_base="https://vlm.example.com/v1",
        model_name="test-vlm",
        api_key="secret-key",
    )
    answer = client.answer_with_evidence("Who is speaking?", "[seg_0000] hello", [img])
    assert "0.0-5.0" in answer
    assert captured["url"] == "https://vlm.example.com/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer secret-key"
    user_content = captured["json"]["messages"][1]["content"]
    assert user_content[1]["type"] == "image_url"
    assert user_content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_extractive_backend_ranks_question_relevant_snippet() -> None:
    """ExtractiveEvidenceBackend prioritizes snippets matching question keywords."""
    backend = ExtractiveEvidenceBackend()
    context = (
        "[seg_0000 | 0.00s-3.00s]\nTranscript: Welcome to the opening title card.\n\n"
        "[seg_0001 | 5.00s-9.00s]\nTranscript: Next we benchmark retrieval latency using FAISS."
    )
    answer = backend.answer_with_evidence("How is latency benchmarked with FAISS?", context, [])
    assert answer.startswith("[5.00s-9.00s] Next we benchmark retrieval latency using FAISS.")


def test_build_bounded_context_expands_neighbor_segments() -> None:
    """build_bounded_context appends adjacent context blocks without inflating citations."""
    timeline = UnifiedTimeline(
        media_job_id="job-nb",
        duration_seconds=10.0,
        duration_ms=10000,
        fps=24.0,
        segments=[
            AlignedSegment(
                segment_id="seg_0000",
                media_job_id="job-nb",
                start_seconds=0.0,
                end_seconds=5.0,
                start_ms=0,
                end_ms=5000,
                duration_seconds=5.0,
                transcript_text="Primary matched sentence.",
            ),
            AlignedSegment(
                segment_id="seg_0001",
                media_job_id="job-nb",
                start_seconds=5.0,
                end_seconds=10.0,
                start_ms=5000,
                end_ms=10000,
                duration_seconds=5.0,
                transcript_text="Follow-up continuation in next scene.",
            ),
        ],
    )
    hits = [
        RetrievalHit(
            segment_id="seg_0000",
            media_job_id="job-nb",
            score=0.85,
            start_seconds=0.0,
            end_seconds=5.0,
        )
    ]

    context, citations, _, _, _ = build_bounded_context(
        hits,
        timeline,
        max_chars=2000,
        max_frames=2,
        neighbor_window=1,
    )
    assert len(citations) == 1
    assert citations[0].segment_id == "seg_0000"
    assert "Primary matched sentence." in context
    assert "Follow-up continuation in next scene." in context


def test_build_vlm_and_caption_backends_for_ollama_and_blip() -> None:
    """Factory builders instantiate free local Ollama and BLIP backends cleanly."""
    vlm = build_vlm_backend(
        Settings(
            vlm_backend="ollama",
            vlm_model_name="qwen2.5vl:3b",
            ollama_base_url="http://localhost:11434/v1",
        )
    )
    assert isinstance(vlm, OpenAICompatibleVLMBackend)
    assert vlm.api_base == "http://localhost:11434/v1"
    assert vlm.model_name == "qwen2.5vl:3b"

    assert build_caption_backend(Settings(enable_keyframe_captioning=False)) is None
    cap = build_caption_backend(
        Settings(
            enable_keyframe_captioning=True,
            caption_backend="blip",
            caption_model_name="Salesforce/blip-image-captioning-base",
        )
    )
    assert isinstance(cap, BLIPCaptionerBackend)


@pytest.mark.asyncio
async def test_end_to_end_vertical_slice_api(tmp_path: Path) -> None:
    """Full thin vertical slice: POST /videos -> /process -> /timeline -> /ask."""
    settings = Settings(
        environment="test",
        log_level="WARNING",
        data_dir=tmp_path,
        vector_backend="local",
        max_keyframes_per_scene=1,
    )
    app = create_app(settings)
    store = ManifestStore(tmp_path)

    mock_preprocessor = MagicMock(spec=MediaPreprocessor)
    mock_preprocessor.probe.return_value = MediaMetadata(
        duration_seconds=10.0,
        fps=24.0,
        width=640,
        height=360,
        video_codec="h264",
        audio_codec="aac",
        audio_sample_rate=16000,
        has_audio=True,
        file_size_bytes=100,
    )

    def fake_process(video_path: Path, job_dir: Path, metadata: MediaMetadata, cfg: Settings):
        media_dir = job_dir / "media"
        frames_dir = media_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        audio = media_dir / "audio.wav"
        frame = frames_dir / "frame_000001.jpg"
        thumb = media_dir / "thumbnail.jpg"
        audio.write_bytes(b"wav")
        frame.write_bytes(b"jpg")
        thumb.write_bytes(b"thumb")
        return MediaExtractionResult(
            audio_path=str(audio),
            frames_dir=str(frames_dir),
            frame_paths=[str(frame)],
            thumbnail_path=str(thumb),
        )

    mock_preprocessor.process.side_effect = fake_process

    indexing = IndexingPipeline(
        settings,
        text_embedder=HashingTextEmbedder(dimension=256),
        vector_store=LocalVectorStore(),
    )
    runner = ExtractionRunner(
        settings,
        manifest_store=store,
        audio_pipeline=AudioPipeline(settings, asr_backend=_StubASR()),
        vision_pipeline=VisionPipeline(
            settings,
            scene_detector=_StubSceneDetector(),
            keyframe_extractor=_StubKeyframeExtractor(),
        ),
        indexing_pipeline=indexing,
    )
    qa_service = GroundedQAService(settings, indexing_pipeline=indexing)

    app.state.manifest_store = store
    app.state.ingestion_service = IngestionService(
        settings,
        manifest_store=store,
        preprocessor=mock_preprocessor,
    )
    app.state.indexing_pipeline = indexing
    app.state.extraction_runner = runner
    app.state.qa_service = qa_service

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        upload_resp = await client.post(
            "/videos",
            files={"file": ("demo.mp4", b"fake-mp4-bytes", "video/mp4")},
            data={"authorized": "true"},
        )
        assert upload_resp.status_code == 201
        job_id = upload_resp.json()["media_job_id"]

        # Asking before processing returns 404 (timeline not generated yet)
        early_ask = await client.post(
            f"/videos/{job_id}/ask",
            json={"question": "How is latency benchmarked?"},
        )
        assert early_ask.status_code == 404

        proc_resp = await client.post(f"/videos/{job_id}/process")
        assert proc_resp.status_code == 200
        assert proc_resp.json()["segment_count"] == 2
        assert proc_resp.json()["chunk_count"] == 2

        tl_resp = await client.get(f"/videos/{job_id}/timeline")
        assert tl_resp.status_code == 200

        ask_resp = await client.post(
            f"/videos/{job_id}/ask",
            json={"question": "How is retrieval latency benchmarked?"},
        )
        assert ask_resp.status_code == 200
        qa_data = ask_resp.json()
        assert qa_data["insufficient_evidence"] is False
        assert qa_data["citations"][0]["segment_id"] == "seg_0001"
        assert qa_data["citations"][0]["start_seconds"] == 5.0
        assert qa_data["citations"][0]["end_seconds"] == 10.0
        assert len(qa_data["frame_references"]) >= 1
        assert "FAISS" in qa_data["transcript_snippets"][0]["text"]

        # Unrelated question -> insufficient evidence
        no_ev_resp = await client.post(
            f"/videos/{job_id}/ask",
            json={"question": "What color is the submarine?"},
        )
        assert no_ev_resp.status_code == 200
        assert no_ev_resp.json()["insufficient_evidence"] is True

        # Invalid time range -> 422
        bad_window = await client.post(
            f"/videos/{job_id}/ask",
            json={"question": "latency", "start_ts": 8.0, "end_ts": 2.0},
        )
        assert bad_window.status_code == 422
