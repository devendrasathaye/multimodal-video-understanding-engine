"""Bootstrap tests for configuration, logging, and health endpoint."""

import httpx
import pytest

from video_ai import __version__
from video_ai.api.app import create_app
from video_ai.config import Settings


@pytest.mark.asyncio
async def test_health_endpoint() -> None:
    """GET /health returns ok status, version, and request ID header."""
    app = create_app(Settings(environment="test", log_level="WARNING"))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "version": __version__,
        "environment": "test",
    }
    assert "X-Request-ID" in response.headers


@pytest.mark.asyncio
async def test_health_preserves_request_id() -> None:
    """GET /health echoes a caller-supplied X-Request-ID header."""
    app = create_app(Settings(environment="test", log_level="WARNING"))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health", headers={"X-Request-ID": "req-123"})

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "req-123"


def test_settings_env_override(monkeypatch) -> None:
    """Settings respect VIDEO_AI_* environment variables."""
    monkeypatch.setenv("VIDEO_AI_ENVIRONMENT", "production")
    monkeypatch.setenv("VIDEO_AI_MAX_UPLOAD_MB", "250")

    settings = Settings()

    assert settings.environment == "production"
    assert settings.max_upload_mb == 250
