"""Celery application configuration for asynchronous video processing."""

from video_ai.config import Settings, get_settings


def create_celery_app(settings: Settings | None = None):
    """Create and configure a Celery instance backed by Redis."""
    try:
        from celery import Celery
    except ImportError as exc:
        raise RuntimeError(
            "Celery is not installed. Install with: pip install -e '.[worker]'"
        ) from exc

    resolved = settings or get_settings()
    app = Celery(
        "video_ai",
        broker=resolved.redis_url,
        backend=resolved.redis_url,
    )
    app.conf.update(
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        task_acks_late=True,
        worker_prefetch_multiplier=1,
        task_track_started=True,
        broker_connection_retry_on_startup=True,
        timezone="UTC",
        enable_utc=True,
    )
    return app
