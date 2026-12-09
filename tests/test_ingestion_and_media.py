"""Unit, API, and integration tests for M1 ingestion and FFmpeg preprocessing."""

import json
import shutil
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

from video_ai.api.app import create_app
from video_ai.config import Settings
from video_ai.ingestion.manifest import ManifestNotFoundError, ManifestStore
from video_ai.ingestion.models import (
    AuthorizationMetadata,
    JobManifest,
    MediaMetadata,
    PipelineStage,
    StageStatus,
)
from video_ai.ingestion.service import IngestionService
from video_ai.media.processor import MediaExtractionResult, MediaPreprocessor


def _sample_metadata(**overrides) -> MediaMetadata:
    defaults = {
        "duration_seconds": 10.0,
        "fps": 29.97,
        "width": 1280,
        "height": 720,
        "video_codec": "h264",
        "audio_codec": "aac",
        "audio_sample_rate": 48000,
        "has_audio": True,
        "file_size_bytes": 1024,
    }
    defaults.update(overrides)
    return MediaMetadata(**defaults)


def test_manifest_store_roundtrip_and_stage_updates(tmp_path: Path) -> None:
    """ManifestStore persists manifests atomically and updates stage records."""
    store = ManifestStore(tmp_path)
    assert not store.exists("job-1")
    with pytest.raises(ManifestNotFoundError):
        store.load("job-1")

    manifest = JobManifest(
        media_job_id="job-1",
        source_filename="clip.mp4",
        source_path=str(tmp_path / "jobs/job-1/raw/clip.mp4"),
        sha256="abc123",
        authorization=AuthorizationMetadata(authorized=True, rights_holder="owner"),
        media_metadata=_sample_metadata(),
    )
    store.save(manifest)
    assert store.exists("job-1")

    updated = store.update_stage(
        "job-1",
        PipelineStage.INGESTION,
        StageStatus.COMPLETED,
        artefacts={"raw_video": manifest.source_path},
    )
    assert updated.stages[PipelineStage.INGESTION].status == StageStatus.COMPLETED
    assert updated.stages[PipelineStage.INGESTION].artefacts["raw_video"] == manifest.source_path

    reloaded = store.load("job-1")
    assert reloaded.media_job_id == "job-1"
    assert reloaded.stages[PipelineStage.INGESTION].status == StageStatus.COMPLETED


def test_media_preprocessor_probe_parses_ffprobe_json(tmp_path: Path, monkeypatch) -> None:
    """MediaPreprocessor.probe parses ffprobe JSON streams and rational frame rates."""
    video_file = tmp_path / "sample.mp4"
    video_file.write_bytes(b"fake-video-bytes")

    ffprobe_payload = {
        "format": {"duration": "12.5"},
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": 1920,
                "height": 1080,
                "avg_frame_rate": "30000/1001",
            },
            {
                "codec_type": "audio",
                "codec_name": "aac",
                "sample_rate": "44100",
            },
        ],
    }
    completed = subprocess.CompletedProcess(
        args=["ffprobe"],
        returncode=0,
        stdout=json.dumps(ffprobe_payload),
        stderr="",
    )
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: completed)

    meta = MediaPreprocessor().probe(video_file)
    assert meta.duration_seconds == 12.5
    assert meta.fps == 29.97
    assert meta.width == 1920
    assert meta.height == 1080
    assert meta.video_codec == "h264"
    assert meta.audio_codec == "aac"
    assert meta.audio_sample_rate == 44100
    assert meta.has_audio is True
    assert meta.file_size_bytes == len(b"fake-video-bytes")


def test_media_preprocessor_extract_and_idempotency(tmp_path: Path, monkeypatch) -> None:
    """Extraction skips already-materialized outputs unless overwrite=True."""
    video_file = tmp_path / "sample.mp4"
    video_file.write_bytes(b"video")
    audio_out = tmp_path / "media/audio.wav"
    frames_dir = tmp_path / "media/frames"
    thumb_out = tmp_path / "media/thumbnail.jpg"

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        target = Path(cmd[-1])
        if target.name.endswith(".wav"):
            target.write_bytes(b"wav")
        elif target.name.endswith("thumbnail.tmp.jpg"):
            target.write_bytes(b"jpg")
        else:
            (frames_dir / "frame_000001.jpg").write_bytes(b"frame1")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    preprocessor = MediaPreprocessor()
    settings = Settings(data_dir=tmp_path)
    meta = _sample_metadata()

    first = preprocessor.process(video_file, tmp_path, meta, settings)
    assert len(calls) == 3
    assert first.audio_path == str(audio_out)
    assert len(first.frame_paths) == 1
    assert first.thumbnail_path == str(thumb_out)

    # Re-running without overwrite should reuse cached artefacts without calling ffmpeg
    second = preprocessor.process(video_file, tmp_path, meta, settings)
    assert len(calls) == 3
    assert second == first


@pytest.mark.asyncio
async def test_post_videos_rejects_unauthorized(tmp_path: Path) -> None:
    """POST /videos returns 403 when authorized=false."""
    app = create_app(Settings(environment="test", log_level="WARNING", data_dir=tmp_path))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/videos",
            files={"file": ("clip.mp4", b"dummy", "video/mp4")},
            data={"authorized": "false"},
        )

    assert response.status_code == 403


@pytest.mark.asyncio
async def test_post_videos_rejects_unsupported_extension(tmp_path: Path) -> None:
    """POST /videos returns 415 for non-video extensions."""
    app = create_app(Settings(environment="test", log_level="WARNING", data_dir=tmp_path))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/videos",
            files={"file": ("notes.txt", b"hello", "text/plain")},
            data={"authorized": "true"},
        )

    assert response.status_code == 415


@pytest.mark.asyncio
async def test_post_videos_rejects_empty_file(tmp_path: Path) -> None:
    """POST /videos returns 400 for an empty upload."""
    app = create_app(Settings(environment="test", log_level="WARNING", data_dir=tmp_path))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/videos",
            files={"file": ("clip.mp4", b"", "video/mp4")},
            data={"authorized": "true"},
        )

    assert response.status_code == 400


@pytest.mark.asyncio
async def test_post_videos_rejects_over_duration_and_bad_codec(tmp_path: Path) -> None:
    """POST /videos validates probed duration and codec limits."""
    settings = Settings(
        environment="test",
        log_level="WARNING",
        data_dir=tmp_path,
        max_duration_seconds=30,
    )
    app = create_app(settings)

    mock_preprocessor = MagicMock(spec=MediaPreprocessor)
    mock_preprocessor.probe.return_value = _sample_metadata(duration_seconds=120.0)
    app.state.ingestion_service = IngestionService(settings, preprocessor=mock_preprocessor)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp_duration = await client.post(
            "/videos",
            files={"file": ("clip.mp4", b"video-bytes", "video/mp4")},
            data={"authorized": "true"},
        )
        assert resp_duration.status_code == 422

        mock_preprocessor.probe.return_value = _sample_metadata(
            duration_seconds=10.0,
            video_codec="prores",
        )
        resp_codec = await client.post(
            "/videos",
            files={"file": ("clip.mp4", b"video-bytes", "video/mp4")},
            data={"authorized": "true"},
        )
        assert resp_codec.status_code == 415


@pytest.mark.asyncio
async def test_post_videos_success_creates_manifest_and_artefacts(tmp_path: Path) -> None:
    """POST /videos persists manifest.json and records preprocessing artefacts."""
    settings = Settings(environment="test", log_level="WARNING", data_dir=tmp_path)
    app = create_app(settings)

    mock_preprocessor = MagicMock(spec=MediaPreprocessor)
    mock_preprocessor.probe.return_value = _sample_metadata()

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
    app.state.ingestion_service = IngestionService(settings, preprocessor=mock_preprocessor)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/videos",
            files={"file": ("demo.mp4", b"fake-mp4-data", "video/mp4")},
            data={"authorized": "true"},
        )

    assert response.status_code == 201
    body = response.json()
    job_id = body["media_job_id"]
    assert body["source_filename"] == "demo.mp4"
    assert body["stages"]["ingestion"]["status"] == "completed"
    assert body["stages"]["media_preprocessing"]["status"] == "completed"
    assert body["stages"]["media_preprocessing"]["artefacts"]["frame_count"] == "1"

    manifest_path = tmp_path / "jobs" / job_id / "manifest.json"
    assert manifest_path.is_file()


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed on host",
)
@pytest.mark.asyncio
async def test_ffmpeg_end_to_end_integration(tmp_path: Path) -> None:
    """Real FFmpeg integration test: generate synthetic MP4 and ingest via POST /videos."""
    from scripts.generate_sample_video import generate_sample_video

    sample_video = generate_sample_video(tmp_path / "sample.mp4")
    settings = Settings(environment="test", log_level="WARNING", data_dir=tmp_path / "data")
    app = create_app(settings)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/videos",
            files={"file": ("sample.mp4", sample_video.read_bytes(), "video/mp4")},
            data={"authorized": "true"},
        )

    assert response.status_code == 201
    body = response.json()
    artefacts = body["stages"]["media_preprocessing"]["artefacts"]
    assert Path(artefacts["audio"]).is_file()
    assert Path(artefacts["thumbnail"]).is_file()
    assert int(artefacts["frame_count"]) >= 3


@pytest.mark.asyncio
async def test_post_videos_requires_explicit_opt_in_authorization(tmp_path: Path) -> None:
    """Omitting authorized in POST /videos defaults to false and returns 403."""
    app = create_app(Settings(environment="test", log_level="WARNING", data_dir=tmp_path))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/videos",
            files={"file": ("clip.mp4", b"dummy", "video/mp4")},
        )
    assert response.status_code == 403


@pytest.mark.asyncio
async def test_post_videos_chunked_streaming_enforces_size_and_cleans_up(tmp_path: Path) -> None:
    """Oversized upload aborts during chunked streaming and removes partial job directory."""
    settings = Settings(
        environment="test",
        log_level="WARNING",
        data_dir=tmp_path,
        max_upload_mb=1,
    )
    app = create_app(settings)
    oversized = b"x" * (1024 * 1024 + 512)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/videos",
            files={"file": ("big.mp4", oversized, "video/mp4")},
            data={"authorized": "true"},
        )

    assert response.status_code == 413
    jobs_dir = tmp_path / "jobs"
    assert not jobs_dir.exists() or list(jobs_dir.iterdir()) == []


def test_media_preprocessor_timeout_cleans_up_partial_outputs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Timed-out FFmpeg commands clean up incomplete temp files and raise MediaProcessingError."""
    from video_ai.media.processor import MediaProcessingError

    video_file = tmp_path / "sample.mp4"
    video_file.write_bytes(b"video")
    audio_out = tmp_path / "media/audio.wav"
    tmp_audio = tmp_path / "media/audio.tmp.wav"

    def fake_run(cmd: list[str], **kwargs):
        tmp_audio.parent.mkdir(parents=True, exist_ok=True)
        tmp_audio.write_bytes(b"partial-wav")
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout", 1.0))

    monkeypatch.setattr(subprocess, "run", fake_run)

    preprocessor = MediaPreprocessor(ffmpeg_timeout_seconds=1.5)
    with pytest.raises(MediaProcessingError, match="timed out"):
        preprocessor.extract_audio(video_file, audio_out)

    assert not tmp_audio.exists()
    assert not audio_out.exists()


def test_manifest_store_rejects_traversal_and_supports_cross_process_lock(tmp_path: Path) -> None:
    """ManifestStore blocks path traversal, enforces UUIDs when enabled, and locks across stores."""
    from video_ai.ingestion.manifest import InvalidJobIdError

    store = ManifestStore(tmp_path, require_uuid=True)
    for bad_id in ("../escape", "..", "a/b", "not-a-uuid", ""):
        with pytest.raises(InvalidJobIdError):
            store.job_dir(bad_id)

    valid_id = "12345678-1234-5678-1234-567812345678"
    store_a = ManifestStore(tmp_path, require_uuid=True)
    store_b = ManifestStore(tmp_path, require_uuid=True)

    store_a.save(
        JobManifest(
            media_job_id=valid_id,
            source_filename="clip.mp4",
            source_path=str(store_a.job_dir(valid_id) / "raw/clip.mp4"),
            sha256="abc",
            authorization=AuthorizationMetadata(authorized=True),
        )
    )
    store_b.update_stage(valid_id, PipelineStage.INGESTION, StageStatus.COMPLETED)
    loaded = store_a.load(valid_id)
    assert loaded.stages[PipelineStage.INGESTION].status == StageStatus.COMPLETED
    assert (tmp_path / ".locks" / f"{valid_id}.lock").is_file()
