"""Scene boundary detection, single-pass keyframe selection, and vision artefact caching."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from video_ai.config import Settings
from video_ai.logging import get_logger
from video_ai.vision.models import KeyframeRecord, SceneBoundary, VisionArtefact

logger = get_logger(__name__)


class VisionExtractionError(RuntimeError):
    """Raised when scene detection or keyframe extraction fails."""


@dataclass(frozen=True)
class DetectedScene:
    """Raw scene interval returned by a scene detector backend."""

    start_seconds: float
    end_seconds: float
    start_frame: int
    end_frame: int


class SceneDetectorBackend(Protocol):
    """Pluggable scene boundary detector."""

    detector_name: str

    def detect_scenes(
        self,
        video_path: Path,
        *,
        threshold: float,
        min_scene_len_seconds: float,
        duration_seconds: float | None = None,
        fps: float | None = None,
    ) -> list[DetectedScene]: ...


class KeyframeExtractorBackend(Protocol):
    """Pluggable keyframe extractor for detected scenes."""

    def extract_keyframes(
        self,
        video_path: Path,
        scenes: list[DetectedScene],
        keyframes_dir: Path,
        *,
        max_keyframes_per_scene: int,
    ) -> dict[int, list[KeyframeRecord]]: ...


def select_keyframe_timestamps(
    start_seconds: float,
    end_seconds: float,
    max_keyframes: int,
) -> list[float]:
    """Select evenly spaced interior timestamps within a scene interval."""
    if max_keyframes <= 0 or end_seconds <= start_seconds:
        return []
    duration = end_seconds - start_seconds
    return [
        round(start_seconds + duration * (idx + 1) / (max_keyframes + 1), 3)
        for idx in range(max_keyframes)
    ]


class PySceneDetectBackend:
    """Lazy-loaded PySceneDetect ContentDetector backend with optional frame skipping."""

    detector_name = "pyscenedetect:content"

    def __init__(self, frame_skip: int = 1) -> None:
        self.frame_skip = max(0, frame_skip)

    def detect_scenes(
        self,
        video_path: Path,
        *,
        threshold: float,
        min_scene_len_seconds: float,
        duration_seconds: float | None = None,
        fps: float | None = None,
    ) -> list[DetectedScene]:
        """Detect scene cuts in a video file, falling back to one full-video scene."""
        try:
            from scenedetect import ContentDetector, SceneManager, open_video
        except ImportError as exc:
            raise VisionExtractionError(
                "scenedetect is not installed. Install with: pip install -e '.[media]'"
            ) from exc

        video = open_video(str(video_path))
        frame_rate = float(video.frame_rate or fps or 24.0)
        effective_fps = frame_rate / (self.frame_skip + 1)
        min_scene_frames = max(1, int(round(min_scene_len_seconds * effective_fps)))

        scene_manager = SceneManager()
        scene_manager.add_detector(
            ContentDetector(threshold=threshold, min_scene_len=min_scene_frames)
        )
        scene_manager.detect_scenes(
            video=video,
            frame_skip=self.frame_skip,
            show_progress=False,
        )
        scene_list = scene_manager.get_scene_list()

        if not scene_list:
            total_frames = int(video.duration.get_frames()) if video.duration else 0
            end_sec = (
                round(float(video.duration.get_seconds()), 3)
                if video.duration
                else float(duration_seconds or 0.0)
            )
            if end_sec <= 0:
                return []
            return [
                DetectedScene(
                    start_seconds=0.0,
                    end_seconds=end_sec,
                    start_frame=0,
                    end_frame=max(0, total_frames),
                )
            ]

        return [
            DetectedScene(
                start_seconds=round(float(start.get_seconds()), 3),
                end_seconds=round(float(end.get_seconds()), 3),
                start_frame=int(start.get_frames()),
                end_frame=int(end.get_frames()),
            )
            for start, end in scene_list
        ]


@dataclass
class _KeyframeTarget:
    scene_idx: int
    kf_idx: int
    scene_id: str
    target_ts: float
    window_start: int
    window_end: int
    best_sharpness: float = -1.0
    best_frame_idx: int = -1
    best_frame: object = None


def _plan_keyframe_targets(
    scenes: list[DetectedScene],
    *,
    fps: float,
    total_frames: int,
    max_keyframes_per_scene: int,
) -> list[_KeyframeTarget]:
    """Compute sorted candidate frame windows for all scenes without seeking."""
    targets: list[_KeyframeTarget] = []
    for scene_idx, scene in enumerate(scenes):
        scene_id = f"scene_{scene_idx:04d}"
        timestamps = select_keyframe_timestamps(
            scene.start_seconds,
            scene.end_seconds,
            max_keyframes_per_scene,
        )
        for kf_idx, ts in enumerate(timestamps):
            target_frame = int(round(ts * fps))
            if total_frames > 0:
                target_frame = min(max(0, target_frame), total_frames - 1)
            w_start = max(scene.start_frame, target_frame - 1)
            if scene.end_frame > scene.start_frame:
                w_end = min(scene.end_frame - 1, target_frame + 1)
            else:
                w_end = target_frame + 1
            w_end = max(w_start, w_end)
            if total_frames > 0:
                w_end = min(w_end, total_frames - 1)
                w_start = min(w_start, w_end)
            targets.append(
                _KeyframeTarget(
                    scene_idx=scene_idx,
                    kf_idx=kf_idx,
                    scene_id=scene_id,
                    target_ts=ts,
                    window_start=w_start,
                    window_end=w_end,
                )
            )
    return targets


class OpenCVKeyframeBackend:
    """Single-pass sequential OpenCV keyframe extractor with local sharpness scoring."""

    def extract_keyframes(
        self,
        video_path: Path,
        scenes: list[DetectedScene],
        keyframes_dir: Path,
        *,
        max_keyframes_per_scene: int,
    ) -> dict[int, list[KeyframeRecord]]:
        """Extract sharp JPEG keyframes in one sequential forward pass (zero random seeks)."""
        try:
            import cv2
        except ImportError as exc:
            raise VisionExtractionError(
                "opencv-python-headless is not installed. Install with: pip install -e '.[media]'"
            ) from exc

        keyframes_dir.mkdir(parents=True, exist_ok=True)
        results: dict[int, list[KeyframeRecord]] = {idx: [] for idx in range(len(scenes))}
        if not scenes or max_keyframes_per_scene <= 0:
            return results

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise VisionExtractionError(f"OpenCV could not open video: {video_path}")

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            targets = _plan_keyframe_targets(
                scenes,
                fps=fps,
                total_frames=total_frames,
                max_keyframes_per_scene=max_keyframes_per_scene,
            )
            if not targets:
                return results

            frame_to_targets: dict[int, list[_KeyframeTarget]] = {}
            ending_at_frame: dict[int, list[_KeyframeTarget]] = {}
            max_frame = 0
            for target in targets:
                max_frame = max(max_frame, target.window_end)
                ending_at_frame.setdefault(target.window_end, []).append(target)
                for f_idx in range(target.window_start, target.window_end + 1):
                    frame_to_targets.setdefault(f_idx, []).append(target)

            def _flush_target(target: _KeyframeTarget) -> None:
                if target.best_frame is None:
                    return
                out_file = keyframes_dir / f"{target.scene_id}_kf_{target.kf_idx:02d}.jpg"
                cv2.imwrite(str(out_file), target.best_frame)
                actual_ts = round(target.best_frame_idx / fps, 3) if fps > 0 else target.target_ts
                results[target.scene_idx].append(
                    KeyframeRecord(
                        frame_id=f"{target.scene_id}_kf_{target.kf_idx:02d}",
                        scene_id=target.scene_id,
                        timestamp_seconds=actual_ts,
                        frame_index=target.best_frame_idx,
                        image_path=str(out_file),
                        sharpness_score=round(target.best_sharpness, 2),
                    )
                )
                target.best_frame = None

            for frame_idx in range(max_frame + 1):
                if not cap.grab():
                    break
                watchers = frame_to_targets.get(frame_idx)
                if watchers:
                    ok, frame = cap.retrieve()
                    if ok and frame is not None:
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                        for target in watchers:
                            if sharpness > target.best_sharpness:
                                target.best_sharpness = sharpness
                                target.best_frame_idx = frame_idx
                                target.best_frame = frame
                for finished in ending_at_frame.get(frame_idx, ()):
                    _flush_target(finished)

            # Flush any remaining targets if video ended slightly before total_frames
            for target in targets:
                if target.best_frame is not None:
                    _flush_target(target)
        finally:
            cap.release()

        return results


class VisionPipeline:
    """Coordinates scene boundary detection, keyframe extraction, and artefact caching."""

    def __init__(
        self,
        settings: Settings,
        scene_detector: SceneDetectorBackend | None = None,
        keyframe_extractor: KeyframeExtractorBackend | None = None,
    ) -> None:
        self.settings = settings
        self.scene_detector: SceneDetectorBackend = scene_detector or PySceneDetectBackend(
            frame_skip=settings.scene_frame_skip
        )
        self.keyframe_extractor: KeyframeExtractorBackend = (
            keyframe_extractor or OpenCVKeyframeBackend()
        )

    @staticmethod
    def artefact_path(job_dir: Path) -> Path:
        """Return the canonical vision scenes artefact path for a job."""
        return job_dir / "vision" / "scenes.json"

    def run(
        self,
        media_job_id: str,
        video_path: Path,
        job_dir: Path,
        *,
        duration_seconds: float | None = None,
        fps: float | None = None,
        force: bool = False,
    ) -> VisionArtefact:
        """Detect scenes and extract keyframes (or load cached artefact if valid)."""
        out_path = self.artefact_path(job_dir)
        if out_path.is_file() and not force:
            cached = VisionArtefact.model_validate_json(out_path.read_text(encoding="utf-8"))
            if all(Path(kf.image_path).is_file() for kf in cached.keyframes):
                logger.info("vision_artefact_cache_hit", path=str(out_path))
                return cached
            logger.warning("vision_cache_incomplete_rebuilding", path=str(out_path))

        if not video_path.is_file():
            raise VisionExtractionError(f"Video file not found: {video_path}")

        detected = self.scene_detector.detect_scenes(
            video_path,
            threshold=self.settings.scene_threshold,
            min_scene_len_seconds=self.settings.min_scene_len_seconds,
            duration_seconds=duration_seconds,
            fps=fps,
        )

        keyframes_dir = job_dir / "vision" / "keyframes"
        extracted = self.keyframe_extractor.extract_keyframes(
            video_path,
            detected,
            keyframes_dir,
            max_keyframes_per_scene=self.settings.max_keyframes_per_scene,
        )

        scenes: list[SceneBoundary] = []
        all_keyframes: list[KeyframeRecord] = []
        for idx, raw_scene in enumerate(detected):
            scene_id = f"scene_{idx:04d}"
            scene_kfs = extracted.get(idx, [])
            scenes.append(
                SceneBoundary(
                    scene_id=scene_id,
                    start_seconds=raw_scene.start_seconds,
                    end_seconds=raw_scene.end_seconds,
                    duration_seconds=round(raw_scene.end_seconds - raw_scene.start_seconds, 3),
                    start_frame=raw_scene.start_frame,
                    end_frame=raw_scene.end_frame,
                    keyframes=scene_kfs,
                )
            )
            all_keyframes.extend(scene_kfs)

        artefact = VisionArtefact(
            media_job_id=media_job_id,
            detector=self.scene_detector.detector_name,
            scene_threshold=self.settings.scene_threshold,
            scenes=scenes,
            keyframes=all_keyframes,
        )
        self._write_artefact(out_path, artefact)
        logger.info(
            "vision_extraction_completed",
            scene_count=len(scenes),
            keyframe_count=len(all_keyframes),
        )
        return artefact

    @staticmethod
    def _write_artefact(path: Path, artefact: VisionArtefact) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(artefact.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp_path, path)
