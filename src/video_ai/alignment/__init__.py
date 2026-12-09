"""Canonical media clock and unified multimodal timeline builder."""

from video_ai.alignment.builder import (
    AlignmentPipeline,
    align_timeline,
    clamp_timestamp,
    seconds_to_ms,
)
from video_ai.alignment.models import (
    AlignedSegment,
    TimelineKeyframe,
    TimelineTranscriptSegment,
    UnifiedTimeline,
)

__all__ = [
    "AlignedSegment",
    "AlignmentPipeline",
    "TimelineKeyframe",
    "TimelineTranscriptSegment",
    "UnifiedTimeline",
    "align_timeline",
    "clamp_timestamp",
    "seconds_to_ms",
]
