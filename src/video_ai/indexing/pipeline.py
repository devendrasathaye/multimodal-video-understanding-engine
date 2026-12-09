"""Multimodal indexing and hybrid dense+BM25 timestamp-aware retrieval pipeline."""

import os
from pathlib import Path

from video_ai.alignment.models import AlignedSegment, UnifiedTimeline
from video_ai.config import Settings
from video_ai.indexing.bm25 import bm25_score_documents
from video_ai.indexing.embedders import (
    SentenceTransformerEmbedder,
    TextEmbedder,
    VisionEmbedder,
)
from video_ai.indexing.models import IndexArtefact, IndexedChunkRecord, RetrievalHit
from video_ai.indexing.reranker import CrossEncoderReranker, Reranker
from video_ai.indexing.store import (
    FaissVectorStore,
    LocalVectorStore,
    QdrantVectorStore,
    VectorStore,
)
from video_ai.logging import get_logger

logger = get_logger(__name__)


def _build_vector_store(settings: Settings) -> VectorStore:
    if settings.vector_backend == "faiss":
        return FaissVectorStore()
    if settings.vector_backend == "qdrant":
        return QdrantVectorStore(
            url=settings.qdrant_url or "http://localhost:6333",
            collection_prefix=settings.qdrant_collection,
        )
    return LocalVectorStore()


def _segment_text_for_indexing(segment: AlignedSegment) -> str:
    parts: list[str] = []
    if segment.transcript_text:
        parts.append(segment.transcript_text.strip())
    captions = [kf.caption.strip() for kf in segment.keyframes if kf.caption]
    if captions:
        parts.append(" ".join(captions))
    return " ".join(parts).strip()


def _within_temporal_window(
    chunk: IndexedChunkRecord,
    start_seconds: float | None,
    end_seconds: float | None,
) -> bool:
    if start_seconds is not None and chunk.end_seconds < start_seconds:
        return False
    return not (end_seconds is not None and chunk.start_seconds > end_seconds)


class IndexingPipeline:
    """Indexes aligned multimodal segments and supports hybrid semantic + temporal search."""

    def __init__(
        self,
        settings: Settings,
        text_embedder: TextEmbedder | None = None,
        vision_embedder: VisionEmbedder | None = None,
        vector_store: VectorStore | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.settings = settings
        self.text_embedder: TextEmbedder = text_embedder or SentenceTransformerEmbedder(
            model_name=settings.text_embedding_model
        )
        self.vision_embedder = vision_embedder
        self.vector_store: VectorStore = vector_store or _build_vector_store(settings)
        self.reranker: Reranker | None = reranker or (
            CrossEncoderReranker(model_name=settings.reranker_model)
            if settings.enable_reranker
            else None
        )

    @staticmethod
    def artefact_path(job_dir: Path) -> Path:
        """Return the canonical index artefact path for a job."""
        return job_dir / "indexing" / "index.json"

    @staticmethod
    def index_dir(job_dir: Path) -> Path:
        """Return the directory storing vector index files for a job."""
        return job_dir / "indexing"

    def index_timeline(
        self,
        timeline: UnifiedTimeline,
        job_dir: Path,
        *,
        force: bool = False,
    ) -> IndexArtefact:
        """Embed text/visual segment chunks and persist index artefacts."""
        out_path = self.artefact_path(job_dir)
        if out_path.is_file() and not force:
            logger.info("indexing_artefact_cache_hit", path=str(out_path))
            return IndexArtefact.model_validate_json(out_path.read_text(encoding="utf-8"))

        idx_dir = self.index_dir(job_dir)
        chunks: list[IndexedChunkRecord] = []

        text_chunks: list[IndexedChunkRecord] = []
        texts: list[str] = []
        for seg in timeline.segments:
            combined_text = _segment_text_for_indexing(seg)
            if not combined_text:
                continue
            chunk = IndexedChunkRecord(
                chunk_id=f"{timeline.media_job_id}:{seg.segment_id}:text",
                media_job_id=timeline.media_job_id,
                segment_id=seg.segment_id,
                modality="text",
                start_seconds=seg.start_seconds,
                end_seconds=seg.end_seconds,
                text=combined_text,
                frame_path=seg.preview_frame_path,
                scene_id=seg.scene_id,
            )
            text_chunks.append(chunk)
            texts.append(combined_text)

        text_dim = 0
        if texts:
            text_vectors = self.text_embedder.embed_texts(texts)
            text_dim = len(text_vectors[0]) if text_vectors else 0
            self.vector_store.save(
                idx_dir,
                "text",
                [c.chunk_id for c in text_chunks],
                text_vectors,
            )
            chunks.extend(text_chunks)

        visual_dim = 0
        if self.vision_embedder is not None:
            visual_chunks: list[IndexedChunkRecord] = []
            image_paths: list[Path] = []
            for seg in timeline.segments:
                for kf in seg.keyframes:
                    kf_path = Path(kf.image_path)
                    if not kf_path.is_file():
                        continue
                    visual_chunks.append(
                        IndexedChunkRecord(
                            chunk_id=f"{timeline.media_job_id}:{seg.segment_id}:visual:{kf.frame_id}",
                            media_job_id=timeline.media_job_id,
                            segment_id=seg.segment_id,
                            modality="visual",
                            start_seconds=seg.start_seconds,
                            end_seconds=seg.end_seconds,
                            frame_path=kf.image_path,
                            scene_id=seg.scene_id,
                        )
                    )
                    image_paths.append(kf_path)

            if image_paths:
                visual_vectors = self.vision_embedder.embed_images(image_paths)
                visual_dim = len(visual_vectors[0]) if visual_vectors else 0
                self.vector_store.save(
                    idx_dir,
                    "visual",
                    [c.chunk_id for c in visual_chunks],
                    visual_vectors,
                )
                chunks.extend(visual_chunks)

        artefact = IndexArtefact(
            media_job_id=timeline.media_job_id,
            backend=self.vector_store.backend_name,
            text_model=self.text_embedder.model_name,
            vision_model=self.vision_embedder.model_name if self.vision_embedder else None,
            text_dimension=text_dim,
            vision_dimension=visual_dim,
            chunk_count=len(chunks),
            chunks=chunks,
        )
        self._write_artefact(out_path, artefact)
        logger.info(
            "indexing_completed",
            backend=artefact.backend,
            chunk_count=artefact.chunk_count,
        )
        return artefact

    def search(
        self,
        timeline: UnifiedTimeline,
        job_dir: Path,
        query: str,
        *,
        top_k: int = 5,
        start_seconds: float | None = None,
        end_seconds: float | None = None,
    ) -> list[RetrievalHit]:
        """Search indexed segments using hybrid dense+BM25 fusion and temporal filtering."""
        if not query.strip() or top_k <= 0:
            return []

        artefact_file = self.artefact_path(job_dir)
        if not artefact_file.is_file():
            return []
        artefact = IndexArtefact.model_validate_json(artefact_file.read_text(encoding="utf-8"))
        idx_dir = self.index_dir(job_dir)

        chunks_by_id = {c.chunk_id: c for c in artefact.chunks}
        eligible_text_ids = {
            c.chunk_id
            for c in artefact.chunks
            if c.modality == "text"
            and c.media_job_id == timeline.media_job_id
            and _within_temporal_window(c, start_seconds, end_seconds)
        }
        eligible_visual_ids = {
            c.chunk_id
            for c in artefact.chunks
            if c.modality == "visual"
            and c.media_job_id == timeline.media_job_id
            and _within_temporal_window(c, start_seconds, end_seconds)
        }

        dense_text_by_seg: dict[str, float] = {}
        lexical_by_seg: dict[str, float] = {}
        visual_by_seg: dict[str, float] = {}
        fetch_k = max(top_k * 3, 15)

        if eligible_text_ids:
            text_query_vec = self.text_embedder.embed_texts([query])[0]
            text_matches = self.vector_store.search(
                idx_dir,
                "text",
                text_query_vec,
                eligible_text_ids,
                fetch_k,
            )
            for chunk_id, score in text_matches:
                if score <= 0.0:
                    continue
                seg_id = chunks_by_id[chunk_id].segment_id
                dense_text_by_seg[seg_id] = max(dense_text_by_seg.get(seg_id, 0.0), score)

            bm25_docs = {
                cid: chunks_by_id[cid].text or ""
                for cid in eligible_text_ids
                if chunks_by_id[cid].text
            }
            bm25_raw = bm25_score_documents(query, bm25_docs)
            for chunk_id, raw_score in bm25_raw.items():
                seg_id = chunks_by_id[chunk_id].segment_id
                norm_score = raw_score / (raw_score + 1.5)
                lexical_by_seg[seg_id] = max(lexical_by_seg.get(seg_id, 0.0), norm_score)

        if eligible_visual_ids and self.vision_embedder is not None:
            visual_query_vec = self.vision_embedder.embed_text_queries([query])[0]
            visual_matches = self.vector_store.search(
                idx_dir,
                "visual",
                visual_query_vec,
                eligible_visual_ids,
                fetch_k,
            )
            for chunk_id, score in visual_matches:
                if score <= 0.0:
                    continue
                seg_id = chunks_by_id[chunk_id].segment_id
                visual_by_seg[seg_id] = max(visual_by_seg.get(seg_id, 0.0), score)

        # Rank dictionaries for Reciprocal Rank Fusion (RRF) across dense, lexical, visual
        dense_ranks = {
            seg_id: rank
            for rank, (seg_id, _) in enumerate(
                sorted(dense_text_by_seg.items(), key=lambda item: item[1], reverse=True),
                start=1,
            )
        }
        lexical_ranks = {
            seg_id: rank
            for rank, (seg_id, _) in enumerate(
                sorted(lexical_by_seg.items(), key=lambda item: item[1], reverse=True),
                start=1,
            )
        }
        visual_ranks = {
            seg_id: rank
            for rank, (seg_id, _) in enumerate(
                sorted(visual_by_seg.items(), key=lambda item: item[1], reverse=True),
                start=1,
            )
        }

        candidate_seg_ids = set(dense_text_by_seg) | set(lexical_by_seg) | set(visual_by_seg)
        segments_by_id = {seg.segment_id: seg for seg in timeline.segments}
        hits: list[RetrievalHit] = []
        rrf_k = 20.0

        for seg_id in candidate_seg_ids:
            seg = segments_by_id.get(seg_id)
            if seg is None:
                continue

            matched_modalities: list[str] = []
            d_score = dense_text_by_seg.get(seg_id, 0.0)
            l_score = lexical_by_seg.get(seg_id, 0.0)
            v_score = visual_by_seg.get(seg_id, 0.0)

            if d_score > 0.0:
                matched_modalities.append("text")
            if l_score > 0.0:
                matched_modalities.append("lexical")
            if v_score > 0.0:
                matched_modalities.append("visual")

            text_hybrid = 0.0
            if d_score > 0.0 or l_score > 0.0:
                text_hybrid = 0.65 * d_score + 0.35 * l_score

            active_scores = [s for s in (text_hybrid, v_score) if s > 0.0]
            base_score = sum(active_scores) / len(active_scores) if active_scores else 0.0

            rrf_boost = 0.0
            if seg_id in dense_ranks:
                rrf_boost += 1.0 / (rrf_k + dense_ranks[seg_id])
            if seg_id in lexical_ranks:
                rrf_boost += 1.0 / (rrf_k + lexical_ranks[seg_id])
            if seg_id in visual_ranks:
                rrf_boost += 1.0 / (rrf_k + visual_ranks[seg_id])

            # Small tie-breaking & consensus boost from RRF without inflating unrelated hits
            final_score = round(min(1.0, base_score + 0.15 * rrf_boost), 6)

            hits.append(
                RetrievalHit(
                    segment_id=seg.segment_id,
                    media_job_id=timeline.media_job_id,
                    score=final_score,
                    matched_modalities=sorted(matched_modalities),
                    start_seconds=seg.start_seconds,
                    end_seconds=seg.end_seconds,
                    text=seg.transcript_text,
                    preview_frame_path=seg.preview_frame_path,
                    scene_id=seg.scene_id,
                    speakers=seg.speakers,
                )
            )

        hits.sort(key=lambda h: h.score, reverse=True)
        if self.reranker is not None and hits:
            candidate_count = min(len(hits), max(top_k * 3, 12))
            candidates = hits[:candidate_count]
            passages = [
                _segment_text_for_indexing(segments_by_id[h.segment_id]) for h in candidates
            ]
            rerank_scores = self.reranker.score_pairs(query, passages)
            reranked: list[RetrievalHit] = []
            for hit, rr_score in zip(candidates, rerank_scores, strict=True):
                blended = round(0.60 * rr_score + 0.40 * hit.score, 6)
                mods = sorted({*hit.matched_modalities, "reranked"})
                reranked.append(
                    hit.model_copy(update={"score": blended, "matched_modalities": mods})
                )
            reranked.sort(key=lambda h: h.score, reverse=True)
            return reranked[:top_k]

        return hits[:top_k]

    @staticmethod
    def _write_artefact(path: Path, artefact: IndexArtefact) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(artefact.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp_path, path)
