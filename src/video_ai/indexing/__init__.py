"""Multimodal embeddings and vector/metadata storage."""

from video_ai.indexing.bm25 import bm25_score_documents, tokenize_bm25
from video_ai.indexing.embedders import (
    CLIPEmbedder,
    HashingTextEmbedder,
    IndexingError,
    SentenceTransformerEmbedder,
    TextEmbedder,
    VisionEmbedder,
    l2_normalize,
)
from video_ai.indexing.models import IndexArtefact, IndexedChunkRecord, RetrievalHit
from video_ai.indexing.pipeline import IndexingPipeline
from video_ai.indexing.reranker import CrossEncoderReranker, Reranker
from video_ai.indexing.store import (
    FaissVectorStore,
    LocalVectorStore,
    QdrantVectorStore,
    VectorStore,
)

__all__ = [
    "CLIPEmbedder",
    "CrossEncoderReranker",
    "FaissVectorStore",
    "HashingTextEmbedder",
    "IndexArtefact",
    "IndexedChunkRecord",
    "IndexingError",
    "IndexingPipeline",
    "LocalVectorStore",
    "QdrantVectorStore",
    "Reranker",
    "RetrievalHit",
    "SentenceTransformerEmbedder",
    "TextEmbedder",
    "VectorStore",
    "VisionEmbedder",
    "bm25_score_documents",
    "l2_normalize",
    "tokenize_bm25",
]
