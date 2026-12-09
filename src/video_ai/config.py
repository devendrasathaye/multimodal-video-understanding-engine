"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the Multimodal Video Understanding Engine."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="VIDEO_AI_",
        extra="ignore",
    )

    app_name: str = "Multimodal Video Understanding Engine"
    environment: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    log_json: bool = False

    data_dir: Path = Path("data")
    database_url: str = "postgresql+psycopg://video_ai:video_ai@localhost:5432/video_ai"
    redis_url: str = "redis://localhost:6379/0"

    max_upload_mb: int = 500
    max_duration_seconds: int = 3600
    allowed_extensions: tuple[str, ...] = (".mp4", ".mov", ".mkv", ".webm")
    allowed_video_codecs: tuple[str, ...] = ("h264", "hevc", "vp8", "vp9", "av1")

    audio_sample_rate: int = 16000
    audio_channels: int = 1
    frame_sample_fps: float = 1.0
    enable_diarization: bool = False

    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
