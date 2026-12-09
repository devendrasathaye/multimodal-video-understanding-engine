"""Tests for M6 timeline/QA demo UI, job listing, and safe media/frame serving."""

from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from video_ai.alignment.models import AlignedSegment, TimelineKeyframe, UnifiedTimeline
from video_ai.api.app import create_app
from video_ai.config import Settings
from video_ai.ingestion.manifest import ManifestStore
from video_ai.ingestion.models import AuthorizationMetadata, JobManifest


@pytest.mark.asyncio
async def test_ui_homepage_renders(tmp_path: Path) -> None:
    """GET / serves the light-theme timeline viewer and grounded QA Studio UI."""
    app = create_app(Settings(environment="test", log_level="WARNING", data_dir=tmp_path))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Video AI Studio" in response.text
    assert "--bg: #f4f7fb" in response.text
    assert "authorizedCheck" in response.text
    assert "if (await checkOnce())" in response.text
    assert "/ask" in response.text


@pytest.mark.asyncio
async def test_list_videos_and_safe_media_frame_serving(tmp_path: Path) -> None:
    """GET /videos lists jobs and /media/video + /frames/{id} enforce job-dir confinement."""
    settings = Settings(environment="test", log_level="WARNING", data_dir=tmp_path)
    app = create_app(settings)
    store = ManifestStore(tmp_path)
    app.state.manifest_store = store

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        empty_resp = await client.get("/videos")
        assert empty_resp.status_code == 200
        assert empty_resp.json()["total"] == 0

    job_id = str(uuid4())
    job_dir = store.job_dir(job_id)
    raw_video = job_dir / "raw/demo.mp4"
    kf_path = job_dir / "vision/keyframes/scene_0000_kf_00.jpg"
    outside_secret = tmp_path / "secret.jpg"
    raw_video.parent.mkdir(parents=True, exist_ok=True)
    kf_path.parent.mkdir(parents=True, exist_ok=True)
    raw_video.write_bytes(b"mp4-stream")
    kf_path.write_bytes(b"jpeg-bytes")
    outside_secret.write_bytes(b"do-not-serve")

    store.save(
        JobManifest(
            media_job_id=job_id,
            source_filename="demo.mp4",
            source_path=str(raw_video),
            sha256="abc",
            authorization=AuthorizationMetadata(authorized=True),
        )
    )
    timeline = UnifiedTimeline(
        media_job_id=job_id,
        duration_seconds=4.0,
        duration_ms=4000,
        fps=24.0,
        keyframes=[
            TimelineKeyframe(
                frame_id="scene_0000_kf_00",
                scene_id="scene_0000",
                timestamp_seconds=2.0,
                timestamp_ms=2000,
                frame_index=48,
                image_path=str(kf_path),
            ),
            TimelineKeyframe(
                frame_id="escaped_kf",
                scene_id="scene_0000",
                timestamp_seconds=3.0,
                timestamp_ms=3000,
                frame_index=72,
                image_path=str(outside_secret),
            ),
        ],
        segments=[
            AlignedSegment(
                segment_id="seg_0000",
                media_job_id=job_id,
                start_seconds=0.0,
                end_seconds=4.0,
                start_ms=0,
                end_ms=4000,
                duration_seconds=4.0,
            )
        ],
    )
    tl_path = job_dir / "alignment/timeline.json"
    tl_path.parent.mkdir(parents=True, exist_ok=True)
    tl_path.write_text(timeline.model_dump_json(), encoding="utf-8")

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        list_resp = await client.get("/videos")
        assert list_resp.status_code == 200
        assert list_resp.json()["total"] == 1
        assert list_resp.json()["jobs"][0]["media_job_id"] == job_id

        video_resp = await client.get(f"/videos/{job_id}/media/video")
        assert video_resp.status_code == 200
        assert video_resp.content == b"mp4-stream"

        kf_resp = await client.get(f"/videos/{job_id}/frames/scene_0000_kf_00")
        assert kf_resp.status_code == 200
        assert kf_resp.content == b"jpeg-bytes"

        # Path outside job directory must never be served
        escaped_resp = await client.get(f"/videos/{job_id}/frames/escaped_kf")
        assert escaped_resp.status_code == 404

        missing_resp = await client.get(f"/videos/{job_id}/frames/unknown")
        assert missing_resp.status_code == 404


@pytest.mark.asyncio
async def test_process_video_async_mode_returns_202(tmp_path: Path) -> None:
    """POST /videos/{id}/process?async_mode=true returns 202 and executes in background."""
    from unittest.mock import MagicMock

    from video_ai.pipeline import ExtractionRunner, PipelineOutputs

    settings = Settings(
        environment="test",
        log_level="WARNING",
        data_dir=tmp_path,
        celery_enabled=False,
    )
    app = create_app(settings)
    store = ManifestStore(tmp_path)
    app.state.manifest_store = store

    job_id = str(uuid4())
    store.save(
        JobManifest(
            media_job_id=job_id,
            source_filename="demo.mp4",
            source_path="demo.mp4",
            sha256="abc",
            authorization=AuthorizationMetadata(authorized=True),
        )
    )

    mock_runner = MagicMock(spec=ExtractionRunner)
    mock_runner.run_all.return_value = MagicMock(spec=PipelineOutputs)
    app.state.extraction_runner = mock_runner

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(f"/videos/{job_id}/process?async_mode=true&force=true")

    assert resp.status_code == 202
    body = resp.json()
    assert body["queued"] is True
    assert body["media_job_id"] == job_id
    mock_runner.run_all.assert_called_once_with(job_id, force=True)
