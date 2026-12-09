"""FFmpeg and ffprobe wrapper for deterministic media preprocessing with timeouts."""

import json
import os
import subprocess
from pathlib import Path

from pydantic import BaseModel

from video_ai.config import Settings
from video_ai.ingestion.models import MediaMetadata
from video_ai.logging import get_logger

logger = get_logger(__name__)


class MediaProcessingError(RuntimeError):
    """Raised when FFmpeg or ffprobe fails, times out, or cannot inspect media."""


class MediaExtractionResult(BaseModel):
    """Paths to deterministic media artefacts extracted for a video job."""

    audio_path: str | None = None
    frames_dir: str
    frame_paths: list[str]
    thumbnail_path: str | None = None


def _parse_fps(raw_rate: str | None) -> float:
    """Parse an ffprobe rational frame rate like '30000/1001' into a float."""
    if not raw_rate or raw_rate in ("0/0", "N/A"):
        return 0.0
    if "/" in raw_rate:
        num_str, den_str = raw_rate.split("/", maxsplit=1)
        num = float(num_str)
        den = float(den_str)
        return round(num / den, 4) if den != 0 else 0.0
    return round(float(raw_rate), 4)


class MediaPreprocessor:
    """Deterministic FFmpeg/ffprobe wrapper for metadata, audio, frames, and thumbnails."""

    def __init__(
        self,
        ffmpeg_bin: str = "ffmpeg",
        ffprobe_bin: str = "ffprobe",
        *,
        ffprobe_timeout_seconds: float = 30.0,
        ffmpeg_timeout_seconds: float = 300.0,
    ) -> None:
        self.ffmpeg_bin = ffmpeg_bin
        self.ffprobe_bin = ffprobe_bin
        self.ffprobe_timeout_seconds = ffprobe_timeout_seconds
        self.ffmpeg_timeout_seconds = ffmpeg_timeout_seconds

    def _run(
        self,
        cmd: list[str],
        *,
        timeout_seconds: float,
        cleanup_paths: list[Path] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
                timeout=timeout_seconds,
            )
        except FileNotFoundError as exc:
            self._cleanup(cleanup_paths)
            raise MediaProcessingError(f"Required media binary not found: {cmd[0]}") from exc
        except subprocess.TimeoutExpired as exc:
            self._cleanup(cleanup_paths)
            raise MediaProcessingError(
                f"Media command timed out after {timeout_seconds}s ({cmd[0]})"
            ) from exc

        if result.returncode != 0:
            self._cleanup(cleanup_paths)
            stderr = (result.stderr or "").strip()
            raise MediaProcessingError(f"Command failed ({cmd[0]}): {stderr}")
        return result

    @staticmethod
    def _cleanup(paths: list[Path] | None) -> None:
        for path in paths or ():
            if path.is_dir():
                for child in path.glob("frame_*.jpg"):
                    child.unlink(missing_ok=True)
            else:
                path.unlink(missing_ok=True)

    def probe(self, video_path: Path) -> MediaMetadata:
        """Inspect video and audio streams using ffprobe."""
        if not video_path.is_file():
            raise MediaProcessingError(f"Video file does not exist: {video_path}")

        cmd = [
            self.ffprobe_bin,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(video_path),
        ]
        result = self._run(cmd, timeout_seconds=self.ffprobe_timeout_seconds)
        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise MediaProcessingError("ffprobe returned invalid JSON") from exc

        streams = payload.get("streams", [])
        fmt = payload.get("format", {})

        video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        if video_stream is None:
            raise MediaProcessingError("No video stream found in media file")

        audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

        duration_raw = fmt.get("duration") or video_stream.get("duration") or 0.0
        fps = _parse_fps(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate"))

        return MediaMetadata(
            duration_seconds=round(float(duration_raw), 4),
            fps=fps,
            width=int(video_stream.get("width", 0)),
            height=int(video_stream.get("height", 0)),
            video_codec=str(video_stream.get("codec_name", "unknown")),
            audio_codec=str(audio_stream["codec_name"]) if audio_stream else None,
            audio_sample_rate=(
                int(audio_stream["sample_rate"])
                if audio_stream and audio_stream.get("sample_rate")
                else None
            ),
            has_audio=audio_stream is not None,
            file_size_bytes=video_path.stat().st_size,
        )

    def extract_audio(
        self,
        video_path: Path,
        output_path: Path,
        *,
        sample_rate: int = 16000,
        channels: int = 1,
        overwrite: bool = False,
    ) -> Path:
        """Extract normalized mono PCM WAV audio atomically from the video."""
        if output_path.is_file() and not overwrite:
            return output_path

        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")
        cmd = [
            self.ffmpeg_bin,
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            str(tmp_path),
        ]
        self._run(
            cmd,
            timeout_seconds=self.ffmpeg_timeout_seconds,
            cleanup_paths=[tmp_path],
        )
        os.replace(tmp_path, output_path)
        return output_path

    def extract_frames(
        self,
        video_path: Path,
        frames_dir: Path,
        *,
        fps: float = 1.0,
        overwrite: bool = False,
    ) -> list[Path]:
        """Extract sampled JPEG frames at a fixed rate."""
        frames_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(frames_dir.glob("frame_*.jpg"))
        if existing and not overwrite:
            return existing

        pattern = str(frames_dir / "frame_%06d.jpg")
        cmd = [
            self.ffmpeg_bin,
            "-y",
            "-i",
            str(video_path),
            "-vf",
            f"fps={fps}",
            "-q:v",
            "2",
            pattern,
        ]
        self._run(
            cmd,
            timeout_seconds=self.ffmpeg_timeout_seconds,
            cleanup_paths=[frames_dir],
        )
        return sorted(frames_dir.glob("frame_*.jpg"))

    def extract_thumbnail(
        self,
        video_path: Path,
        output_path: Path,
        *,
        timestamp_seconds: float = 1.0,
        overwrite: bool = False,
    ) -> Path:
        """Extract a single JPEG thumbnail atomically at the requested timestamp."""
        if output_path.is_file() and not overwrite:
            return output_path

        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")
        cmd = [
            self.ffmpeg_bin,
            "-y",
            "-ss",
            f"{max(0.0, timestamp_seconds):.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(tmp_path),
        ]
        self._run(
            cmd,
            timeout_seconds=self.ffmpeg_timeout_seconds,
            cleanup_paths=[tmp_path],
        )
        os.replace(tmp_path, output_path)
        return output_path

    def process(
        self,
        video_path: Path,
        job_dir: Path,
        metadata: MediaMetadata,
        settings: Settings,
    ) -> MediaExtractionResult:
        """Run deterministic audio, frame, and thumbnail extraction for a job."""
        media_dir = job_dir / "media"
        frames_dir = media_dir / "frames"

        audio_path: Path | None = None
        if metadata.has_audio:
            audio_path = self.extract_audio(
                video_path,
                media_dir / "audio.wav",
                sample_rate=settings.audio_sample_rate,
                channels=settings.audio_channels,
            )

        frame_paths: list[Path] = []
        if settings.extract_sampled_frames:
            frame_paths = self.extract_frames(
                video_path,
                frames_dir,
                fps=settings.frame_sample_fps,
            )

        thumb_ts = min(1.0, max(0.0, metadata.duration_seconds * 0.5))
        thumbnail_path = self.extract_thumbnail(
            video_path,
            media_dir / "thumbnail.jpg",
            timestamp_seconds=thumb_ts,
        )

        logger.info(
            "media_preprocessing_completed",
            frames_count=len(frame_paths),
            has_audio=audio_path is not None,
        )
        return MediaExtractionResult(
            audio_path=str(audio_path) if audio_path else None,
            frames_dir=str(frames_dir),
            frame_paths=[str(p) for p in frame_paths],
            thumbnail_path=str(thumbnail_path),
        )
