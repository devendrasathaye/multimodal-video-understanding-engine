"""Pluggable text and vision embedding backends."""

import hashlib
import math
import re
from pathlib import Path
from typing import Protocol

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
    }
)


class IndexingError(RuntimeError):
    """Raised when embedding generation or vector indexing fails."""


def l2_normalize(vector: list[float]) -> list[float]:
    """Return an L2-normalized copy of a float vector."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return [0.0 for _ in vector]
    return [v / norm for v in vector]


class TextEmbedder(Protocol):
    """Protocol for text embedding models."""

    model_name: str

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


class VisionEmbedder(Protocol):
    """Protocol for joint image/text embedding models such as CLIP."""

    model_name: str

    def embed_images(self, image_paths: list[Path]) -> list[list[float]]: ...

    def embed_text_queries(self, queries: list[str]) -> list[list[float]]: ...


class HashingTextEmbedder:
    """Lightweight deterministic n-gram hashing embedder for testing/offline smoke runs."""

    def __init__(self, dimension: int = 256) -> None:
        self.dimension = dimension
        self.model_name = f"hashing:{dimension}"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dimension
            tokens = [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]
            for token in tokens:
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dimension
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[bucket] += sign
            vectors.append(l2_normalize(vec))
        return vectors


class SentenceTransformerEmbedder:
    """Lazy-loaded Sentence Transformers embedder."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise IndexingError(
                    "sentence-transformers is not installed. "
                    "Install with: pip install -e '.[indexing]'"
                ) from exc
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        embeddings = model.encode(texts, normalize_embeddings=True)
        return [l2_normalize([float(x) for x in row]) for row in embeddings]


class CLIPEmbedder:
    """Lazy-loaded Hugging Face CLIP embedder for keyframes and visual text queries."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32") -> None:
        self.model_name = model_name
        self._model = None
        self._processor = None

    def _load(self):
        if self._model is None or self._processor is None:
            try:
                import torch
                from PIL import Image
                from transformers import CLIPModel, CLIPProcessor
            except ImportError as exc:
                raise IndexingError(
                    "CLIP dependencies (transformers, torch, pillow) are not installed."
                ) from exc
            self._torch = torch
            self._image_cls = Image
            self._processor = CLIPProcessor.from_pretrained(self.model_name)
            self._model = CLIPModel.from_pretrained(self.model_name)
            self._model.eval()
        return self._model, self._processor

    def embed_images(self, image_paths: list[Path]) -> list[list[float]]:
        if not image_paths:
            return []
        model, processor = self._load()
        images = []
        for path in image_paths:
            with self._image_cls.open(path) as img:
                images.append(img.convert("RGB"))
        inputs = processor(images=images, return_tensors="pt")
        with self._torch.no_grad():
            features = model.get_image_features(**inputs)
        return [l2_normalize([float(x) for x in row]) for row in features.tolist()]

    def embed_text_queries(self, queries: list[str]) -> list[list[float]]:
        if not queries:
            return []
        model, processor = self._load()
        inputs = processor(text=queries, return_tensors="pt", padding=True, truncation=True)
        with self._torch.no_grad():
            features = model.get_text_features(**inputs)
        return [l2_normalize([float(x) for x in row]) for row in features.tolist()]
