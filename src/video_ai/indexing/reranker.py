"""Local cross-encoder reranker for second-stage retrieval precision."""

import math
from typing import Protocol

from video_ai.indexing.embedders import IndexingError


class Reranker(Protocol):
    """Protocol for scoring (query, passage) pairs into [0.0, 1.0]."""

    model_name: str

    def score_pairs(self, query: str, texts: list[str]) -> list[float]: ...


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class CrossEncoderReranker:
    """Lazy-loaded open-weights SentenceTransformers CrossEncoder reranker."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise IndexingError(
                    "sentence-transformers is required for CrossEncoder reranking. "
                    "Install with: pip install -e '.[indexing]'"
                ) from exc
            self._model = CrossEncoder(self.model_name)
        return self._model

    def score_pairs(self, query: str, texts: list[str]) -> list[float]:
        """Score (query, text) pairs and map raw logits to [0.0, 1.0]."""
        if not texts:
            return []
        model = self._get_model()
        pairs = [(query, text) for text in texts]
        raw_scores = model.predict(pairs)
        return [round(_sigmoid(float(score)), 6) for score in raw_scores]
