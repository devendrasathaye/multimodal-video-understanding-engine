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
    extract_sampled_frames: bool = True

    # M2 Audio & ASR settings
    asr_model_size: str = "base"
    asr_device: str = "cpu"
    asr_compute_type: str = "int8"
    asr_vad_filter: bool = True
    enable_diarization: bool = False
    diarization_model: str = "pyannote/speaker-diarization-3.1"
    diarization_auth_token: str | None = None

    # M2 Visual scene & keyframe settings
    scene_threshold: float = 27.0
    min_scene_len_seconds: float = 0.5
    scene_frame_skip: int = 1
    max_keyframes_per_scene: int = 1

    # M3 Alignment & Indexing settings
    alignment_window_padding_seconds: float = 0.25
    min_aligned_segment_seconds: float = 2.5
    enable_visual_indexing: bool = False
    text_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    vision_embedding_model: str = "openai/clip-vit-base-patch32"
    enable_reranker: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    vector_backend: Literal["faiss", "qdrant", "local"] = "local"
    qdrant_url: str | None = None
    qdrant_collection: str = "video_segments"

    # M4 Vision-Language Model, Captioning & Grounded QA settings
    enable_keyframe_captioning: bool = False
    caption_backend: Literal["none", "blip", "hf", "openai_compatible", "ollama"] = "none"
    caption_model_name: str = "Salesforce/blip-image-captioning-base"
    vlm_backend: Literal["extractive", "hf", "openai_compatible", "ollama"] = "extractive"
    vlm_model_name: str = "Qwen/Qwen2-VL-2B-Instruct"
    vlm_api_base: str | None = None
    vlm_api_key: str | None = None
    ollama_base_url: str = "http://localhost:11434/v1"
    vlm_timeout_seconds: float = 60.0
    qa_top_k: int = 4
    qa_min_retrieval_score: float = 0.1
    qa_max_context_chars: int = 4000
    qa_max_frames: int = 4
    qa_neighbor_window: int = 1

    # M5 Async worker & retention settings
    celery_enabled: bool = False
    job_retention_hours: float = 168.0

    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    ffprobe_timeout_seconds: float = 30.0
    ffmpeg_timeout_seconds: float = 300.0


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
