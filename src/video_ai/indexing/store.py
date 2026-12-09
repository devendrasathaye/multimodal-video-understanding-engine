"""Vector storage backends (Local cosine store, FAISS, and Qdrant)."""

import json
import os
from pathlib import Path
from typing import Protocol

from video_ai.indexing.embedders import IndexingError


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=False))


class VectorStore(Protocol):
    """Protocol for persisting and querying per-modality normalized embeddings."""

    backend_name: str

    def save(
        self,
        index_dir: Path,
        modality: str,
        chunk_ids: list[str],
        vectors: list[list[float]],
    ) -> None: ...

    def search(
        self,
        index_dir: Path,
        modality: str,
        query_vector: list[float],
        candidate_chunk_ids: set[str] | None,
        top_k: int,
    ) -> list[tuple[str, float]]: ...


class LocalVectorStore:
    """Zero-dependency local JSON cosine vector store for embedded/test runs."""

    backend_name = "local"

    @staticmethod
    def _file_path(index_dir: Path, modality: str) -> Path:
        return index_dir / f"{modality}_vectors.json"

    def save(
        self,
        index_dir: Path,
        modality: str,
        chunk_ids: list[str],
        vectors: list[list[float]],
    ) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        path = self._file_path(index_dir, modality)
        payload = {"chunk_ids": chunk_ids, "vectors": vectors}
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp_path, path)

    def search(
        self,
        index_dir: Path,
        modality: str,
        query_vector: list[float],
        candidate_chunk_ids: set[str] | None,
        top_k: int,
    ) -> list[tuple[str, float]]:
        path = self._file_path(index_dir, modality)
        if not path.is_file() or top_k <= 0:
            return []
        payload = json.loads(path.read_text(encoding="utf-8"))
        chunk_ids: list[str] = payload.get("chunk_ids", [])
        vectors: list[list[float]] = payload.get("vectors", [])

        scored: list[tuple[str, float]] = []
        for chunk_id, vec in zip(chunk_ids, vectors, strict=True):
            if candidate_chunk_ids is not None and chunk_id not in candidate_chunk_ids:
                continue
            scored.append((chunk_id, round(_dot(query_vector, vec), 6)))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


class FaissVectorStore:
    """Embedded FAISS IndexFlatIP vector store."""

    backend_name = "faiss"

    @staticmethod
    def _require_faiss():
        try:
            import faiss
            import numpy as np
        except ImportError as exc:
            raise IndexingError(
                "faiss-cpu is not installed. Install with: pip install -e '.[indexing]'"
            ) from exc
        return faiss, np

    def save(
        self,
        index_dir: Path,
        modality: str,
        chunk_ids: list[str],
        vectors: list[list[float]],
    ) -> None:
        faiss, np = self._require_faiss()
        index_dir.mkdir(parents=True, exist_ok=True)
        ids_path = index_dir / f"{modality}_ids.json"
        ids_path.write_text(json.dumps(chunk_ids), encoding="utf-8")

        if not vectors:
            return
        matrix = np.asarray(vectors, dtype="float32")
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        faiss.write_index(index, str(index_dir / f"{modality}.faiss"))

    def search(
        self,
        index_dir: Path,
        modality: str,
        query_vector: list[float],
        candidate_chunk_ids: set[str] | None,
        top_k: int,
    ) -> list[tuple[str, float]]:
        faiss, np = self._require_faiss()
        index_path = index_dir / f"{modality}.faiss"
        ids_path = index_dir / f"{modality}_ids.json"
        if not index_path.is_file() or not ids_path.is_file() or top_k <= 0:
            return []

        chunk_ids: list[str] = json.loads(ids_path.read_text(encoding="utf-8"))
        if not chunk_ids:
            return []

        index = faiss.read_index(str(index_path))
        query = np.asarray([query_vector], dtype="float32")
        k = len(chunk_ids) if candidate_chunk_ids is not None else min(top_k, len(chunk_ids))
        scores, indices = index.search(query, k)

        results: list[tuple[str, float]] = []
        for score, idx in zip(scores[0], indices[0], strict=True):
            if idx < 0 or idx >= len(chunk_ids):
                continue
            chunk_id = chunk_ids[int(idx)]
            if candidate_chunk_ids is not None and chunk_id not in candidate_chunk_ids:
                continue
            results.append((chunk_id, round(float(score), 6)))
            if len(results) >= top_k:
                break
        return results


class QdrantVectorStore:
    """Qdrant vector store adapter for service-backed multimodal indexing."""

    backend_name = "qdrant"

    def __init__(self, url: str, collection_prefix: str = "video_segments") -> None:
        self.url = url
        self.collection_prefix = collection_prefix
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from qdrant_client import QdrantClient
            except ImportError as exc:
                raise IndexingError(
                    "qdrant-client is not installed. Install qdrant-client to use Qdrant."
                ) from exc
            self._client = QdrantClient(url=self.url)
        return self._client

    def _collection_name(self, modality: str) -> str:
        return f"{self.collection_prefix}_{modality}"

    def save(
        self,
        index_dir: Path,
        modality: str,
        chunk_ids: list[str],
        vectors: list[list[float]],
    ) -> None:
        if not vectors:
            return
        from qdrant_client.models import Distance, PointStruct, VectorParams

        client = self._get_client()
        collection = self._collection_name(modality)
        dim = len(vectors[0])
        if not client.collection_exists(collection):
            client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
        points = [
            PointStruct(
                id=abs(hash(chunk_id)) % (2**63),
                vector=vec,
                payload={"chunk_id": chunk_id},
            )
            for chunk_id, vec in zip(chunk_ids, vectors, strict=True)
        ]
        client.upsert(collection_name=collection, points=points)

    def search(
        self,
        index_dir: Path,
        modality: str,
        query_vector: list[float],
        candidate_chunk_ids: set[str] | None,
        top_k: int,
    ) -> list[tuple[str, float]]:
        if top_k <= 0:
            return []
        from qdrant_client.models import FieldCondition, Filter, MatchAny

        client = self._get_client()
        collection = self._collection_name(modality)
        if not client.collection_exists(collection):
            return []
        query_filter = None
        if candidate_chunk_ids is not None:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="chunk_id",
                        match=MatchAny(any=list(candidate_chunk_ids)),
                    )
                ]
            )
        hits = client.query_points(
            collection_name=collection,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
        ).points
        return [
            (str(hit.payload["chunk_id"]), round(float(hit.score), 6))
            for hit in hits
            if hit.payload and "chunk_id" in hit.payload
        ]
