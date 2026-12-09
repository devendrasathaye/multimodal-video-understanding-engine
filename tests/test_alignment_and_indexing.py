"""Unit, orchestration, and API tests for M3 temporal alignment and multimodal indexing."""

from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from video_ai.alignment.builder import AlignmentPipeline, align_timeline, seconds_to_ms
from video_ai.api.app import create_app
from video_ai.audio.models import TranscriptArtefact, TranscriptSegment
from video_ai.audio.pipeline import AudioPipeline
from video_ai.config import Settings
from video_ai.indexing.embedders import HashingTextEmbedder, l2_normalize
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
from video_ai.pipeline import ExtractionRunner
from video_ai.vision.models import KeyframeRecord, SceneBoundary, VisionArtefact
from video_ai.vision.pipeline import DetectedScene, VisionPipeline


class _FakeVisionEmbedder:
    model_name = "fake-clip"

    def embed_images(self, image_paths: list[Path]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for path in image_paths:
            name = path.name.lower()
            if "scene_0000" in name:
                vectors.append(l2_normalize([1.0, 0.0, 0.0]))
            else:
                vectors.append(l2_normalize([0.0, 1.0, 0.0]))
        return vectors

    def embed_text_queries(self, queries: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for q in queries:
            if "red" in q.lower():
                vectors.append(l2_normalize([1.0, 0.0, 0.0]))
            else:
                vectors.append(l2_normalize([0.0, 1.0, 0.0]))
        return vectors


class _CountingTextEmbedder(HashingTextEmbedder):
    def __init__(self) -> None:
        super().__init__(dimension=64)
        self.calls = 0

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return super().embed_texts(texts)


class _StubASR:
    model_name = "stub-asr"

    def __init__(self, segments: list[TranscriptSegment]) -> None:
        self.segments = segments

    def transcribe(
        self,
        audio_path: Path,
        *,
        vad_filter: bool = True,
    ) -> tuple[str | None, float | None, list[TranscriptSegment]]:
        return "en", 0.99, self.segments


class _StubSceneDetector:
    detector_name = "stub-scene"

    def __init__(self, scenes: list[DetectedScene]) -> None:
        self.scenes = scenes

    def detect_scenes(
        self,
        video_path: Path,
        *,
        threshold: float,
        min_scene_len_seconds: float,
        duration_seconds: float | None = None,
        fps: float | None = None,
    ) -> list[DetectedScene]:
        return self.scenes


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
            img.write_bytes(b"jpg")
            ts = round((scene.start_seconds + scene.end_seconds) / 2.0, 3)
            out[idx] = [
                KeyframeRecord(
                    frame_id=f"{scene_id}_kf_00",
                    scene_id=scene_id,
                    timestamp_seconds=ts,
                    frame_index=int(ts * 24),
                    image_path=str(img),
                    sharpness_score=50.0,
                )
            ]
        return out


def _seed_ingested_job(tmp_path: Path, job_id: str = "job-m3") -> tuple[Settings, ManifestStore]:
    settings = Settings(data_dir=tmp_path, vector_backend="local", max_keyframes_per_scene=1)
    store = ManifestStore(tmp_path)
    job_dir = store.job_dir(job_id)

    raw_video = job_dir / "raw/video.mp4"
    audio_wav = job_dir / "media/audio.wav"
    raw_video.parent.mkdir(parents=True, exist_ok=True)
    audio_wav.parent.mkdir(parents=True, exist_ok=True)
    raw_video.write_bytes(b"mp4")
    audio_wav.write_bytes(b"wav")

    manifest = JobManifest(
        media_job_id=job_id,
        source_filename="video.mp4",
        source_path=str(raw_video),
        sha256="abc",
        authorization=AuthorizationMetadata(authorized=True),
        media_metadata=MediaMetadata(
            duration_seconds=10.0,
            fps=24.0,
            width=640,
            height=360,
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
    return settings, store


def test_align_timeline_normalizes_clock_and_links_modalities() -> None:
    """align_timeline converts to ms, clamps bounds, and joins overlapping speech & frames."""
    assert seconds_to_ms(2.3456) == 2346

    transcript = TranscriptArtefact(
        media_job_id="job-1",
        model_name="whisper",
        segments=[
            TranscriptSegment(
                segment_id="asr_0000",
                start=-0.1,
                end=4.2,
                text="Deploying the database migration.",
                speaker="SPEAKER_00",
            ),
            TranscriptSegment(
                segment_id="asr_0001",
                start=5.5,
                end=11.0,
                text="Now reviewing architecture metrics.",
                speaker="SPEAKER_01",
            ),
        ],
    )
    kf0 = KeyframeRecord(
        frame_id="scene_0000_kf_00",
        scene_id="scene_0000",
        timestamp_seconds=2.5,
        frame_index=60,
        image_path="k0.jpg",
    )
    kf1 = KeyframeRecord(
        frame_id="scene_0001_kf_00",
        scene_id="scene_0001",
        timestamp_seconds=7.5,
        frame_index=180,
        image_path="k1.jpg",
    )
    vision = VisionArtefact(
        media_job_id="job-1",
        detector="scenedetect",
        scene_threshold=27.0,
        scenes=[
            SceneBoundary(
                scene_id="scene_0000",
                start_seconds=0.0,
                end_seconds=5.0,
                duration_seconds=5.0,
                start_frame=0,
                end_frame=120,
                keyframes=[kf0],
            ),
            SceneBoundary(
                scene_id="scene_0001",
                start_seconds=5.0,
                end_seconds=10.0,
                duration_seconds=5.0,
                start_frame=120,
                end_frame=240,
                keyframes=[kf1],
            ),
        ],
        keyframes=[kf0, kf1],
    )

    timeline = align_timeline(
        media_job_id="job-1",
        duration_seconds=10.0,
        fps=24.0,
        transcript=transcript,
        vision=vision,
        padding_seconds=0.1,
    )

    assert timeline.duration_ms == 10000
    assert timeline.transcript_segments[0].start_seconds == 0.0
    assert timeline.transcript_segments[1].end_seconds == 10.0
    assert len(timeline.segments) == 2

    seg0, seg1 = timeline.segments
    assert seg0.segment_id == "seg_0000"
    assert seg0.start_ms == 0
    assert seg0.end_ms == 5000
    assert seg0.speakers == ["SPEAKER_00"]
    assert "database migration" in seg0.transcript_text
    assert seg0.preview_frame_path == "k0.jpg"

    assert seg1.segment_id == "seg_0001"
    assert seg1.speakers == ["SPEAKER_01"]
    assert "architecture metrics" in seg1.transcript_text


def test_align_timeline_fallback_without_scenes() -> None:
    """align_timeline creates segments from speech when no visual scenes exist."""
    transcript = TranscriptArtefact(
        media_job_id="job-audio-only",
        model_name="whisper",
        segments=[
            TranscriptSegment(segment_id="asr_0000", start=0.0, end=3.0, text="Audio only clip.")
        ],
    )
    vision = VisionArtefact(
        media_job_id="job-audio-only",
        detector="none",
        scene_threshold=27.0,
        scenes=[],
        keyframes=[],
    )

    timeline = align_timeline(
        media_job_id="job-audio-only",
        duration_seconds=3.0,
        fps=0.0,
        transcript=transcript,
        vision=vision,
    )
    assert len(timeline.segments) == 1
    assert timeline.segments[0].transcript_text == "Audio only clip."


def test_align_timeline_coalesces_short_scenes_and_prevents_duplicates() -> None:
    """Rapid visual cuts coalesce and each transcript segment appears at most once."""
    transcript = TranscriptArtefact(
        media_job_id="job-fast-cuts",
        model_name="whisper",
        segments=[
            TranscriptSegment(
                segment_id="asr_0000",
                start=1.1,
                end=3.9,
                text="One continuous sentence spoken across rapid cuts.",
            )
        ],
    )
    scenes = [
        SceneBoundary(
            scene_id=f"scene_{i:04d}",
            start_seconds=round(i * 0.8, 3),
            end_seconds=round((i + 1) * 0.8, 3),
            duration_seconds=0.8,
            start_frame=i * 20,
            end_frame=(i + 1) * 20,
        )
        for i in range(6)
    ]
    vision = VisionArtefact(
        media_job_id="job-fast-cuts",
        detector="scenedetect",
        scene_threshold=27.0,
        scenes=scenes,
        keyframes=[],
    )

    timeline = align_timeline(
        media_job_id="job-fast-cuts",
        duration_seconds=4.8,
        fps=25.0,
        transcript=transcript,
        vision=vision,
        min_segment_seconds=2.5,
    )
    assert len(timeline.scenes) == 6
    assert len(timeline.segments) < 6
    matching = [
        seg
        for seg in timeline.segments
        if "One continuous sentence spoken across rapid cuts." in seg.transcript_text
    ]
    assert len(matching) == 1


def test_bm25_lexical_retrieval_finds_exact_terms_without_dense_signal(tmp_path: Path) -> None:
    """Hybrid search surfaces exact BM25 lexical matches even when dense vectors return zero."""

    class _ZeroTextEmbedder:
        model_name = "zero-embedder"

        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return [[0.0, 0.0, 0.0, 0.0] for _ in texts]

    settings, store = _seed_ingested_job(tmp_path, "job-bm25")
    job_dir = store.job_dir("job-bm25")

    transcript = TranscriptArtefact(
        media_job_id="job-bm25",
        model_name="stub",
        segments=[
            TranscriptSegment(
                segment_id="asr_0000",
                start=0.0,
                end=4.0,
                text="General introduction about architecture.",
            ),
            TranscriptSegment(
                segment_id="asr_0001",
                start=4.0,
                end=8.0,
                text="Special focus on Vought Rising trailer dialogue.",
            ),
        ],
    )
    vision = VisionArtefact(
        media_job_id="job-bm25",
        detector="stub",
        scene_threshold=27.0,
        scenes=[
            SceneBoundary(
                scene_id="scene_0000",
                start_seconds=0.0,
                end_seconds=4.0,
                duration_seconds=4.0,
                start_frame=0,
                end_frame=96,
            ),
            SceneBoundary(
                scene_id="scene_0001",
                start_seconds=4.0,
                end_seconds=8.0,
                duration_seconds=4.0,
                start_frame=96,
                end_frame=192,
            ),
        ],
        keyframes=[],
    )
    timeline = align_timeline(
        media_job_id="job-bm25",
        duration_seconds=8.0,
        fps=24.0,
        transcript=transcript,
        vision=vision,
    )

    indexing = IndexingPipeline(
        settings,
        text_embedder=_ZeroTextEmbedder(),
        vector_store=LocalVectorStore(),
    )
    indexing.index_timeline(timeline, job_dir)
    hits = indexing.search(timeline, job_dir, "What is Vought Rising?", top_k=2)

    assert len(hits) == 1
    assert hits[0].segment_id == "seg_0001"
    assert "lexical" in hits[0].matched_modalities
    assert hits[0].score > 0.1


def test_alignment_captions_silent_scenes_for_indexing_and_search(tmp_path: Path) -> None:
    """AlignmentPipeline caches keyframe captions so silent visual scenes become searchable."""
    settings, store = _seed_ingested_job(tmp_path, "job-cap")
    job_dir = store.job_dir("job-cap")
    manifest = store.load("job-cap")

    kf_dir = job_dir / "vision/keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    img0 = kf_dir / "scene_0000_kf_00.jpg"
    img0.write_bytes(b"jpg")

    class _StubCaptioner:
        model_name = "stub-blip"

        def __init__(self) -> None:
            self.calls = 0

        def caption_frame(self, image_path: Path, *, prompt: str = "") -> str:
            self.calls += 1
            return "A red sports car driving across a bridge at sunset."

        def answer_with_evidence(self, question: str, context_text: str, frame_paths: list[Path]):
            return ""

    transcript = TranscriptArtefact(media_job_id="job-cap", model_name="stub", segments=[])
    vision = VisionArtefact(
        media_job_id="job-cap",
        detector="stub",
        scene_threshold=27.0,
        scenes=[
            SceneBoundary(
                scene_id="scene_0000",
                start_seconds=0.0,
                end_seconds=4.0,
                duration_seconds=4.0,
                start_frame=0,
                end_frame=96,
                keyframes=[
                    KeyframeRecord(
                        frame_id="scene_0000_kf_00",
                        scene_id="scene_0000",
                        timestamp_seconds=2.0,
                        frame_index=48,
                        image_path=str(img0),
                    )
                ],
            )
        ],
        keyframes=[
            KeyframeRecord(
                frame_id="scene_0000_kf_00",
                scene_id="scene_0000",
                timestamp_seconds=2.0,
                frame_index=48,
                image_path=str(img0),
            )
        ],
    )

    captioner = _StubCaptioner()
    align_pipe = AlignmentPipeline(settings, caption_backend=captioner)
    timeline = align_pipe.run("job-cap", manifest, transcript, vision, job_dir)
    assert captioner.calls == 1
    assert timeline.segments[0].keyframes[0].caption == (
        "A red sports car driving across a bridge at sunset."
    )
    assert (job_dir / "vision/captions.json").is_file()

    indexing = IndexingPipeline(
        settings,
        text_embedder=HashingTextEmbedder(dimension=128),
        vector_store=LocalVectorStore(),
    )
    indexing.index_timeline(timeline, job_dir)
    hits = indexing.search(timeline, job_dir, "red sports car on bridge", top_k=1)
    assert len(hits) == 1
    assert hits[0].segment_id == "seg_0000"


def test_indexing_pipeline_applies_reranker(tmp_path: Path) -> None:
    """Reranker blends cross-encoder scores to promote the best semantic passage."""

    class _StubReranker:
        model_name = "stub-cross-encoder"

        def score_pairs(self, query: str, texts: list[str]) -> list[float]:
            return [0.95 if "precise" in t.lower() else 0.05 for t in texts]

    settings, store = _seed_ingested_job(tmp_path, "job-rerank")
    job_dir = store.job_dir("job-rerank")

    transcript = TranscriptArtefact(
        media_job_id="job-rerank",
        model_name="stub",
        segments=[
            TranscriptSegment(
                segment_id="asr_0000",
                start=0.0,
                end=4.0,
                text="System latency benchmark benchmark benchmark overview.",
            ),
            TranscriptSegment(
                segment_id="asr_0001",
                start=4.0,
                end=8.0,
                text="Precise benchmark measurement of retrieval latency.",
            ),
        ],
    )
    vision = VisionArtefact(
        media_job_id="job-rerank",
        detector="stub",
        scene_threshold=27.0,
        scenes=[
            SceneBoundary(
                scene_id="scene_0000",
                start_seconds=0.0,
                end_seconds=4.0,
                duration_seconds=4.0,
                start_frame=0,
                end_frame=96,
            ),
            SceneBoundary(
                scene_id="scene_0001",
                start_seconds=4.0,
                end_seconds=8.0,
                duration_seconds=4.0,
                start_frame=96,
                end_frame=192,
            ),
        ],
        keyframes=[],
    )
    timeline = align_timeline(
        media_job_id="job-rerank",
        duration_seconds=8.0,
        fps=24.0,
        transcript=transcript,
        vision=vision,
    )

    indexing = IndexingPipeline(
        settings,
        text_embedder=HashingTextEmbedder(dimension=128),
        vector_store=LocalVectorStore(),
        reranker=_StubReranker(),
    )
    indexing.index_timeline(timeline, job_dir)
    hits = indexing.search(timeline, job_dir, "retrieval latency benchmark", top_k=2)
    assert hits[0].segment_id == "seg_0001"
    assert "reranked" in hits[0].matched_modalities


def test_indexing_multimodal_search_and_temporal_filter(tmp_path: Path) -> None:
    """IndexingPipeline supports semantic text+visual search and temporal window filtering."""
    settings, store = _seed_ingested_job(tmp_path, "job-search")
    job_dir = store.job_dir("job-search")

    kf_dir = job_dir / "vision/keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    img0 = kf_dir / "scene_0000_kf_00.jpg"
    img1 = kf_dir / "scene_0001_kf_00.jpg"
    img0.write_bytes(b"red")
    img1.write_bytes(b"blue")

    transcript = TranscriptArtefact(
        media_job_id="job-search",
        model_name="stub",
        segments=[
            TranscriptSegment(
                segment_id="asr_0000",
                start=0.5,
                end=4.5,
                text="Configuring neural network training pipeline.",
                speaker="SPEAKER_00",
            ),
            TranscriptSegment(
                segment_id="asr_0001",
                start=5.5,
                end=9.5,
                text="Evaluating Docker container health checks.",
                speaker="SPEAKER_01",
            ),
        ],
    )
    vision = VisionArtefact(
        media_job_id="job-search",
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
            ),
            SceneBoundary(
                scene_id="scene_0001",
                start_seconds=5.0,
                end_seconds=10.0,
                duration_seconds=5.0,
                start_frame=120,
                end_frame=240,
            ),
        ],
        keyframes=[
            KeyframeRecord(
                frame_id="scene_0000_kf_00",
                scene_id="scene_0000",
                timestamp_seconds=2.5,
                frame_index=60,
                image_path=str(img0),
            ),
            KeyframeRecord(
                frame_id="scene_0001_kf_00",
                scene_id="scene_0001",
                timestamp_seconds=7.5,
                frame_index=180,
                image_path=str(img1),
            ),
        ],
    )
    timeline = align_timeline(
        media_job_id="job-search",
        duration_seconds=10.0,
        fps=24.0,
        transcript=transcript,
        vision=vision,
    )

    indexing = IndexingPipeline(
        settings,
        text_embedder=HashingTextEmbedder(dimension=64),
        vision_embedder=_FakeVisionEmbedder(),
        vector_store=LocalVectorStore(),
    )
    artefact = indexing.index_timeline(timeline, job_dir)
    assert artefact.chunk_count == 4

    # Semantic text query matches segment 1
    hits_docker = indexing.search(timeline, job_dir, "Docker container health", top_k=2)
    assert hits_docker[0].segment_id == "seg_0001"
    assert hits_docker[0].start_seconds == 5.0
    assert hits_docker[0].end_seconds == 10.0

    # Visual query matches segment 0 (red frame)
    hits_red = indexing.search(timeline, job_dir, "red", top_k=2)
    assert hits_red[0].segment_id == "seg_0000"
    assert "visual" in hits_red[0].matched_modalities

    # Temporal filter restricts results to [0.0, 4.9]
    hits_window = indexing.search(
        timeline,
        job_dir,
        "Docker container health",
        top_k=5,
        start_seconds=0.0,
        end_seconds=4.9,
    )
    assert all(h.segment_id == "seg_0000" for h in hits_window)


@pytest.mark.asyncio
async def test_runner_run_all_and_timeline_segment_api(tmp_path: Path) -> None:
    """ExtractionRunner.run_all builds timeline/index and serves M3 API routes."""
    job_id = str(uuid4())
    missing_id = str(uuid4())
    settings, store = _seed_ingested_job(tmp_path, job_id)
    text_embedder = _CountingTextEmbedder()
    indexing = IndexingPipeline(
        settings,
        text_embedder=text_embedder,
        vision_embedder=_FakeVisionEmbedder(),
        vector_store=LocalVectorStore(),
    )
    runner = ExtractionRunner(
        settings,
        manifest_store=store,
        audio_pipeline=AudioPipeline(
            settings,
            asr_backend=_StubASR(
                [
                    TranscriptSegment(
                        segment_id="asr_0000",
                        start=0.5,
                        end=4.5,
                        text="First scene explains ingestion.",
                        speaker="SPEAKER_00",
                    ),
                    TranscriptSegment(
                        segment_id="asr_0001",
                        start=5.5,
                        end=9.5,
                        text="Second scene explains retrieval.",
                        speaker="SPEAKER_01",
                    ),
                ]
            ),
        ),
        vision_pipeline=VisionPipeline(
            settings,
            scene_detector=_StubSceneDetector(
                [
                    DetectedScene(0.0, 5.0, 0, 120),
                    DetectedScene(5.0, 10.0, 120, 240),
                ]
            ),
            keyframe_extractor=_StubKeyframeExtractor(),
        ),
        indexing_pipeline=indexing,
    )

    outputs = runner.run_all(job_id)
    assert outputs.manifest.stages[PipelineStage.ALIGNMENT].status == StageStatus.COMPLETED
    assert outputs.manifest.stages[PipelineStage.INDEXING].status == StageStatus.COMPLETED
    assert text_embedder.calls == 1

    # Re-running uses cached alignment and index artefacts
    runner.run_all(job_id)
    assert text_embedder.calls == 1

    app = create_app(settings)
    app.state.manifest_store = store
    app.state.indexing_pipeline = indexing

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        tl_resp = await client.get(f"/videos/{job_id}/timeline")
        assert tl_resp.status_code == 200
        tl_data = tl_resp.json()
        assert len(tl_data["segments"]) == 2
        assert tl_data["duration_ms"] == 10000

        seg_resp = await client.get(f"/videos/{job_id}/segments/seg_0001")
        assert seg_resp.status_code == 200
        assert "retrieval" in seg_resp.json()["transcript_text"]
        assert seg_resp.json()["speakers"] == ["SPEAKER_01"]

        search_resp = await client.get(
            f"/videos/{job_id}/segments",
            params={"q": "retrieval", "top_k": 2},
        )
        assert search_resp.status_code == 200
        assert search_resp.json()["hits"][0]["segment_id"] == "seg_0001"

        filter_resp = await client.get(
            f"/videos/{job_id}/segments",
            params={"start_ts": 0.0, "end_ts": 4.0},
        )
        assert filter_resp.status_code == 200
        assert filter_resp.json()["total"] == 1
        assert filter_resp.json()["segments"][0]["segment_id"] == "seg_0000"

        missing_seg = await client.get(f"/videos/{job_id}/segments/seg_9999")
        assert missing_seg.status_code == 404

        missing_job = await client.get(f"/videos/{missing_id}/timeline")
        assert missing_job.status_code == 404

        invalid_job = await client.get("/videos/not-a-uuid/timeline")
        assert invalid_job.status_code == 422
