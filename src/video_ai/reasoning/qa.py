"""Bounded multimodal context assembly and evidence-grounded QA service."""

from pathlib import Path

from video_ai.alignment.models import AlignedSegment, UnifiedTimeline
from video_ai.config import Settings
from video_ai.indexing.models import RetrievalHit
from video_ai.indexing.pipeline import IndexingPipeline
from video_ai.logging import get_logger
from video_ai.reasoning.models import (
    FrameReference,
    GroundedAnswerResponse,
    QuestionRequest,
    TimestampCitation,
    TranscriptSnippet,
)
from video_ai.vision.vlm import VLMBackend, build_vlm_backend

logger = get_logger(__name__)

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "Insufficient evidence in the indexed video segments to answer this question."
)


class ReasoningError(ValueError):
    """Raised on invalid QA parameters or missing prerequisites."""


def build_bounded_context(
    hits: list[RetrievalHit],
    timeline: UnifiedTimeline,
    *,
    max_chars: int,
    max_frames: int,
    neighbor_window: int = 0,
) -> tuple[
    str,
    list[TimestampCitation],
    list[FrameReference],
    list[TranscriptSnippet],
    list[Path],
]:
    """Assemble a bounded multimodal evidence window from retrieved hits and neighbors."""
    segments_by_id: dict[str, AlignedSegment] = {s.segment_id: s for s in timeline.segments}
    index_by_id: dict[str, int] = {s.segment_id: idx for idx, s in enumerate(timeline.segments)}
    blocks: list[str] = []
    citations: list[TimestampCitation] = []
    frame_refs: list[FrameReference] = []
    snippets: list[TranscriptSnippet] = []
    frame_paths: list[Path] = []
    seen_frames: set[str] = set()
    included_seg_ids: set[str] = set()
    used_chars = 0

    for hit in hits:
        seg = segments_by_id.get(hit.segment_id)
        if seg is None:
            continue

        speaker_tag = f" speakers={','.join(seg.speakers)}" if seg.speakers else ""
        header = (
            f"[{seg.segment_id} | {seg.start_seconds:.2f}s-{seg.end_seconds:.2f}s{speaker_tag}]"
        )
        body_parts: list[str] = []
        if seg.transcript_text:
            body_parts.append(f"Transcript: {seg.transcript_text}")
        captions = [kf.caption for kf in seg.keyframes if kf.caption]
        if captions:
            body_parts.append(f"Visual: {' '.join(captions)}")
        if not body_parts:
            body_parts.append("Visual scene segment (no speech transcript).")

        block = f"{header}\n" + "\n".join(body_parts)
        if blocks and used_chars + len(block) + 2 > max_chars:
            break
        if not blocks and len(block) > max_chars:
            block = block[:max_chars]

        blocks.append(block)
        used_chars += len(block) + 2
        included_seg_ids.add(seg.segment_id)

        citations.append(
            TimestampCitation(
                segment_id=seg.segment_id,
                start_seconds=seg.start_seconds,
                end_seconds=seg.end_seconds,
                start_ms=seg.start_ms,
                end_ms=seg.end_ms,
                score=hit.score,
            )
        )
        if seg.transcript_text:
            snippets.append(
                TranscriptSnippet(
                    segment_id=seg.segment_id,
                    start_seconds=seg.start_seconds,
                    end_seconds=seg.end_seconds,
                    speaker=seg.speakers[0] if len(seg.speakers) == 1 else None,
                    text=seg.transcript_text,
                )
            )

        for kf in seg.keyframes:
            if len(frame_refs) >= max_frames:
                break
            if kf.frame_id in seen_frames:
                continue
            seen_frames.add(kf.frame_id)
            frame_refs.append(
                FrameReference(
                    frame_id=kf.frame_id,
                    scene_id=kf.scene_id,
                    timestamp_seconds=kf.timestamp_seconds,
                    image_path=kf.image_path,
                    caption=kf.caption,
                )
            )
            kf_path = Path(kf.image_path)
            if kf_path.is_file():
                frame_paths.append(kf_path)

    if neighbor_window > 0 and blocks:
        for hit in hits:
            center_idx = index_by_id.get(hit.segment_id)
            if center_idx is None:
                continue
            for offset in range(-neighbor_window, neighbor_window + 1):
                if offset == 0:
                    continue
                n_idx = center_idx + offset
                if n_idx < 0 or n_idx >= len(timeline.segments):
                    continue
                n_seg = timeline.segments[n_idx]
                if n_seg.segment_id in included_seg_ids or not n_seg.transcript_text:
                    continue
                n_block = (
                    f"[Context {n_seg.segment_id} | "
                    f"{n_seg.start_seconds:.2f}s-{n_seg.end_seconds:.2f}s]\n"
                    f"Transcript: {n_seg.transcript_text}"
                )
                if used_chars + len(n_block) + 2 > max_chars:
                    continue
                blocks.append(n_block)
                used_chars += len(n_block) + 2
                included_seg_ids.add(n_seg.segment_id)

    return "\n\n".join(blocks), citations, frame_refs, snippets, frame_paths


class GroundedQAService:
    """Retrieves multimodal evidence and generates timestamp-grounded answers."""

    def __init__(
        self,
        settings: Settings,
        indexing_pipeline: IndexingPipeline,
        vlm_backend: VLMBackend | None = None,
    ) -> None:
        self.settings = settings
        self.indexing_pipeline = indexing_pipeline
        self.vlm_backend: VLMBackend = vlm_backend or build_vlm_backend(settings)

    def answer(
        self,
        media_job_id: str,
        timeline: UnifiedTimeline,
        job_dir: Path,
        request: QuestionRequest,
    ) -> GroundedAnswerResponse:
        """Answer a question strictly from retrieved video evidence with citations."""
        if (
            request.start_ts is not None
            and request.end_ts is not None
            and request.start_ts > request.end_ts
        ):
            raise ReasoningError("start_ts must be less than or equal to end_ts.")

        top_k = request.top_k or self.settings.qa_top_k
        raw_hits = self.indexing_pipeline.search(
            timeline,
            job_dir,
            request.question,
            top_k=top_k,
            start_seconds=request.start_ts,
            end_seconds=request.end_ts,
        )

        qualifying_hits = [
            hit
            for hit in raw_hits
            if hit.score >= self.settings.qa_min_retrieval_score and hit.score > 0.0
        ]

        if not qualifying_hits:
            logger.info(
                "qa_insufficient_evidence",
                job_id=media_job_id,
                raw_hit_count=len(raw_hits),
            )
            return GroundedAnswerResponse(
                media_job_id=media_job_id,
                question=request.question,
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                insufficient_evidence=True,
                confidence_note="No retrieved segments met the minimum evidence relevance score.",
                model_name=self.vlm_backend.model_name,
            )

        context_text, citations, frame_refs, snippets, frame_paths = build_bounded_context(
            qualifying_hits,
            timeline,
            max_chars=self.settings.qa_max_context_chars,
            max_frames=self.settings.qa_max_frames,
            neighbor_window=self.settings.qa_neighbor_window,
        )

        if not citations:
            return GroundedAnswerResponse(
                media_job_id=media_job_id,
                question=request.question,
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                insufficient_evidence=True,
                confidence_note="Retrieved segment IDs were absent from the aligned timeline.",
                model_name=self.vlm_backend.model_name,
            )

        answer_text = self.vlm_backend.answer_with_evidence(
            request.question,
            context_text,
            frame_paths,
        )
        insufficient = "insufficient evidence" in answer_text.lower()

        logger.info(
            "qa_answered",
            job_id=media_job_id,
            citation_count=len(citations),
            insufficient_evidence=insufficient,
        )
        return GroundedAnswerResponse(
            media_job_id=media_job_id,
            question=request.question,
            answer=answer_text,
            insufficient_evidence=insufficient,
            citations=citations,
            frame_references=frame_refs,
            transcript_snippets=snippets,
            model_name=self.vlm_backend.model_name,
        )
