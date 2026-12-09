"""Multimodal embeddings and vector/metadata storage."""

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
from video_ai.indexing.store import (
    FaissVectorStore,
    LocalVectorStore,
    QdrantVectorStore,
    VectorStore,
)

__all__ = [
    "CLIPEmbedder",
    "FaissVectorStore",
    "HashingTextEmbedder",
    "IndexArtefact",
    "IndexedChunkRecord",
    "IndexingError",
    "IndexingPipeline",
    "LocalVectorStore",
    "QdrantVectorStore",
    "RetrievalHit",
    "SentenceTransformerEmbedder",
    "TextEmbedder",
    "VectorStore",
    "VisionEmbedder",
    "l2_normalize",
]
