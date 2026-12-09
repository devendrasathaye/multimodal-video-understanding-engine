"""Canonical media clock normalization and multimodal timeline construction."""

import json
import os
from pathlib import Path

from video_ai.alignment.models import (
    AlignedSegment,
    TimelineKeyframe,
    TimelineTranscriptSegment,
    UnifiedTimeline,
)
from video_ai.audio.models import TranscriptArtefact
from video_ai.config import Settings
from video_ai.ingestion.models import JobManifest
from video_ai.logging import get_logger
from video_ai.vision.models import SceneBoundary, VisionArtefact
from video_ai.vision.vlm import VLMBackend, build_caption_backend

logger = get_logger(__name__)


def seconds_to_ms(seconds: float) -> int:
    """Convert non-negative seconds to integer milliseconds on the canonical clock."""
    return max(0, int(round(seconds * 1000.0)))


def clamp_timestamp(seconds: float, duration_seconds: float) -> float:
    """Clamp a timestamp onto [0.0, duration_seconds] rounded to 3 decimal places."""
    if duration_seconds > 0:
        clamped = min(max(0.0, seconds), duration_seconds)
    else:
        clamped = max(0.0, seconds)
    return round(clamped, 3)


def _overlap_duration(
    a_start: float,
    a_end: float,
    b_start: float,
    b_end: float,
    padding: float = 0.0,
) -> float:
    return max(0.0, min(a_end + padding, b_end) - max(a_start - padding, b_start))


def _coalesce_scenes(
    scenes: list[SceneBoundary],
    min_segment_seconds: float,
) -> list[list[SceneBoundary]]:
    """Merge consecutive short scenes until each group reaches min_segment_seconds."""
    if not scenes:
        return []
    if min_segment_seconds <= 0.0:
        return [[scene] for scene in scenes]

    groups: list[list[SceneBoundary]] = []
    current: list[SceneBoundary] = []
    for scene in scenes:
        current.append(scene)
        span = current[-1].end_seconds - current[0].start_seconds
        if span >= min_segment_seconds:
            groups.append(current)
            current = []

    if current:
        if groups:
            tail_span = current[-1].end_seconds - current[0].start_seconds
            if tail_span < min_segment_seconds:
                groups[-1].extend(current)
            else:
                groups.append(current)
        else:
            groups.append(current)
    return groups


def _assign_transcripts_uniquely(
    transcripts: list[TimelineTranscriptSegment],
    group_bounds: list[tuple[float, float]],
    padding_seconds: float,
) -> dict[int, list[TimelineTranscriptSegment]]:
    """Assign each transcript segment to the single best-overlapping timeline group."""
    assigned: dict[int, list[TimelineTranscriptSegment]] = {
        idx: [] for idx in range(len(group_bounds))
    }
    if not group_bounds:
        return assigned

    for t in transcripts:
        best_idx: int | None = None
        best_overlap = 0.0
        for idx, (g_start, g_end) in enumerate(group_bounds):
            overlap = _overlap_duration(g_start, g_end, t.start_seconds, t.end_seconds)
            if overlap > best_overlap:
                best_overlap = overlap
                best_idx = idx

        if best_idx is None and padding_seconds > 0.0:
            for idx, (g_start, g_end) in enumerate(group_bounds):
                overlap = _overlap_duration(
                    g_start,
                    g_end,
                    t.start_seconds,
                    t.end_seconds,
                    padding=padding_seconds,
                )
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_idx = idx

        if best_idx is not None:
            assigned[best_idx].append(t)

    return assigned


def align_timeline(
    *,
    media_job_id: str,
    duration_seconds: float,
    fps: float,
    transcript: TranscriptArtefact,
    vision: VisionArtefact,
    padding_seconds: float = 0.25,
    min_segment_seconds: float = 2.5,
) -> UnifiedTimeline:
    """Merge transcript, scene, and keyframe artefacts onto one canonical timeline."""
    normalized_duration = round(max(0.0, duration_seconds), 3)
    if normalized_duration == 0.0:
        max_scene_end = max((s.end_seconds for s in vision.scenes), default=0.0)
        max_asr_end = max((t.end for t in transcript.segments), default=0.0)
        normalized_duration = round(max(max_scene_end, max_asr_end), 3)

    norm_transcripts: list[TimelineTranscriptSegment] = []
    for seg in sorted(transcript.segments, key=lambda s: (s.start, s.end)):
        start_s = clamp_timestamp(seg.start, normalized_duration)
        end_s = max(start_s, clamp_timestamp(seg.end, normalized_duration))
        norm_transcripts.append(
            TimelineTranscriptSegment(
                segment_id=seg.segment_id,
                start_seconds=start_s,
                end_seconds=end_s,
                start_ms=seconds_to_ms(start_s),
                end_ms=seconds_to_ms(end_s),
                text=seg.text.strip(),
                speaker=seg.speaker,
            )
        )

    sharpness_by_frame = {kf.frame_id: (kf.sharpness_score or 0.0) for kf in vision.keyframes}
    norm_keyframes: list[TimelineKeyframe] = []
    keyframes_by_scene: dict[str, list[TimelineKeyframe]] = {}
    for kf in sorted(vision.keyframes, key=lambda k: (k.timestamp_seconds, k.frame_index)):
        ts_s = clamp_timestamp(kf.timestamp_seconds, normalized_duration)
        tkf = TimelineKeyframe(
            frame_id=kf.frame_id,
            scene_id=kf.scene_id,
            timestamp_seconds=ts_s,
            timestamp_ms=seconds_to_ms(ts_s),
            frame_index=kf.frame_index,
            image_path=kf.image_path,
        )
        norm_keyframes.append(tkf)
        keyframes_by_scene.setdefault(kf.scene_id, []).append(tkf)

    norm_scenes: list[SceneBoundary] = []
    for scene in sorted(vision.scenes, key=lambda s: (s.start_seconds, s.end_seconds)):
        s_start = clamp_timestamp(scene.start_seconds, normalized_duration)
        s_end = max(s_start, clamp_timestamp(scene.end_seconds, normalized_duration))
        norm_scenes.append(
            scene.model_copy(
                update={
                    "start_seconds": s_start,
                    "end_seconds": s_end,
                    "duration_seconds": round(s_end - s_start, 3),
                }
            )
        )

    aligned_segments: list[AlignedSegment] = []
    if norm_scenes:
        scene_groups = _coalesce_scenes(norm_scenes, min_segment_seconds)
        group_bounds = [(grp[0].start_seconds, grp[-1].end_seconds) for grp in scene_groups]
        transcripts_by_group = _assign_transcripts_uniquely(
            norm_transcripts,
            group_bounds,
            padding_seconds,
        )

        for idx, grp in enumerate(scene_groups):
            g_start = grp[0].start_seconds
            g_end = grp[-1].end_seconds
            group_asr = transcripts_by_group[idx]

            group_kfs: list[TimelineKeyframe] = []
            for scene in grp:
                group_kfs.extend(keyframes_by_scene.get(scene.scene_id, []))
            if not group_kfs:
                group_kfs = [k for k in norm_keyframes if g_start <= k.timestamp_seconds <= g_end]

            speakers = sorted({t.speaker for t in group_asr if t.speaker})
            transcript_text = " ".join(t.text for t in group_asr if t.text).strip()
            preview = None
            if group_kfs:
                best_kf = max(
                    group_kfs,
                    key=lambda kf: sharpness_by_frame.get(kf.frame_id, 0.0),
                )
                preview = best_kf.image_path

            aligned_segments.append(
                AlignedSegment(
                    segment_id=f"seg_{idx:04d}",
                    media_job_id=media_job_id,
                    scene_id=grp[0].scene_id,
                    start_seconds=g_start,
                    end_seconds=g_end,
                    start_ms=seconds_to_ms(g_start),
                    end_ms=seconds_to_ms(g_end),
                    duration_seconds=round(g_end - g_start, 3),
                    transcript_segment_ids=[t.segment_id for t in group_asr],
                    transcript_text=transcript_text,
                    speakers=speakers,
                    keyframes=group_kfs,
                    preview_frame_path=preview,
                )
            )
    else:
        for idx, t in enumerate(norm_transcripts):
            aligned_segments.append(
                AlignedSegment(
                    segment_id=f"seg_{idx:04d}",
                    media_job_id=media_job_id,
                    scene_id=None,
                    start_seconds=t.start_seconds,
                    end_seconds=t.end_seconds,
                    start_ms=t.start_ms,
                    end_ms=t.end_ms,
                    duration_seconds=round(t.end_seconds - t.start_seconds, 3),
                    transcript_segment_ids=[t.segment_id],
                    transcript_text=t.text,
                    speakers=[t.speaker] if t.speaker else [],
                    keyframes=[],
                    preview_frame_path=None,
                )
            )

    return UnifiedTimeline(
        media_job_id=media_job_id,
        duration_seconds=normalized_duration,
        duration_ms=seconds_to_ms(normalized_duration),
        fps=round(fps, 4),
        scenes=norm_scenes,
        transcript_segments=norm_transcripts,
        keyframes=norm_keyframes,
        segments=aligned_segments,
    )


class AlignmentPipeline:
    """Builds and caches the unified timeline JSON artefact (with optional VLM captions)."""

    def __init__(
        self,
        settings: Settings,
        caption_backend: VLMBackend | None = None,
    ) -> None:
        self.settings = settings
        self.caption_backend: VLMBackend | None = caption_backend or build_caption_backend(settings)

    @staticmethod
    def artefact_path(job_dir: Path) -> Path:
        """Return the canonical timeline artefact path for a job."""
        return job_dir / "alignment" / "timeline.json"

    @staticmethod
    def captions_path(job_dir: Path) -> Path:
        """Return the cached keyframe captions artefact path for a job."""
        return job_dir / "vision" / "captions.json"

    def _enrich_preview_captions(
        self,
        timeline: UnifiedTimeline,
        job_dir: Path,
        *,
        force: bool = False,
    ) -> UnifiedTimeline:
        if self.caption_backend is None:
            return timeline

        cap_file = self.captions_path(job_dir)
        captions: dict[str, str] = {}
        if cap_file.is_file() and not force:
            captions = json.loads(cap_file.read_text(encoding="utf-8"))

        updated = False
        for seg in timeline.segments:
            if not seg.keyframes:
                continue
            preview_kf = next(
                (k for k in seg.keyframes if k.image_path == seg.preview_frame_path),
                seg.keyframes[0],
            )
            if preview_kf.frame_id in captions:
                continue
            img_path = Path(preview_kf.image_path)
            if img_path.is_file():
                captions[preview_kf.frame_id] = self.caption_backend.caption_frame(img_path)
                updated = True

        if updated or (captions and not cap_file.is_file()):
            cap_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_cap = cap_file.with_suffix(".json.tmp")
            tmp_cap.write_text(json.dumps(captions, indent=2), encoding="utf-8")
            os.replace(tmp_cap, cap_file)

        if not captions:
            return timeline

        for kf in timeline.keyframes:
            if kf.frame_id in captions:
                kf.caption = captions[kf.frame_id]
        for seg in timeline.segments:
            for kf in seg.keyframes:
                if kf.frame_id in captions:
                    kf.caption = captions[kf.frame_id]
        return timeline

    def run(
        self,
        media_job_id: str,
        manifest: JobManifest,
        transcript: TranscriptArtefact,
        vision: VisionArtefact,
        job_dir: Path,
        *,
        force: bool = False,
    ) -> UnifiedTimeline:
        """Align transcript and visual artefacts onto one canonical timeline."""
        out_path = self.artefact_path(job_dir)
        if out_path.is_file() and not force:
            logger.info("alignment_artefact_cache_hit", path=str(out_path))
            return UnifiedTimeline.model_validate_json(out_path.read_text(encoding="utf-8"))

        duration = manifest.media_metadata.duration_seconds if manifest.media_metadata else 0.0
        fps = manifest.media_metadata.fps if manifest.media_metadata else 0.0

        timeline = align_timeline(
            media_job_id=media_job_id,
            duration_seconds=duration,
            fps=fps,
            transcript=transcript,
            vision=vision,
            padding_seconds=self.settings.alignment_window_padding_seconds,
            min_segment_seconds=self.settings.min_aligned_segment_seconds,
        )
        timeline = self._enrich_preview_captions(timeline, job_dir, force=force)
        self._write_artefact(out_path, timeline)
        logger.info(
            "alignment_completed",
            segment_count=len(timeline.segments),
            duration_seconds=timeline.duration_seconds,
        )
        return timeline

    @staticmethod
    def _write_artefact(path: Path, timeline: UnifiedTimeline) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(timeline.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp_path, path)
