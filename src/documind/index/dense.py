"""Dense (semantic) index: fastembed ONNX embeddings stored in Qdrant."""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from documind.models import Chunk


class Embedder(Protocol):
    def passage_embed(self, texts: Iterable[str], **kw) -> Iterable[np.ndarray]: ...
    def query_embed(self, query: str | Iterable[str], **kw) -> Iterable[np.ndarray]: ...


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class DenseIndex:
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        query_prefix: str = "",
        path: Path | None = None,
        url: str | None = None,
        collection: str = "documind",
        embedder: Embedder | None = None,
    ):
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.collection = collection
        self._embedder = embedder
        if url:
            self.client = QdrantClient(url=url)
        elif path:
            path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(path))
        else:
            self.client = QdrantClient(":memory:")

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            from fastembed import TextEmbedding  # lazy: model download on first use

            self._embedder = TextEmbedding(self.model_name)
        return self._embedder

    def _ensure_collection(self, dim: int) -> None:
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE),
            )

    def count(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return self.client.count(self.collection).count

    def add(self, chunks: Sequence[Chunk], batch_size: int = 128) -> None:
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            vectors = list(self.embedder.passage_embed([c.index_text for c in batch]))
            self._ensure_collection(len(vectors[0]))
            self.client.upsert(
                self.collection,
                points=[
                    qm.PointStruct(
                        id=_point_id(c.chunk_id),
                        vector=np.asarray(v, dtype=np.float32).tolist(),
                        payload={"chunk_id": c.chunk_id, "doc_id": c.doc_id},
                    )
                    for c, v in zip(batch, vectors, strict=True)
                ],
            )

    def embed_queries(self, queries: Sequence[str]) -> list[np.ndarray]:
        return list(self.embedder.query_embed([self.query_prefix + q for q in queries]))

    def search_vector(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        if not self.client.collection_exists(self.collection):
            return []
        res = self.client.query_points(
            self.collection,
            query=np.asarray(vector, dtype=np.float32).tolist(),
            limit=k,
            with_payload=["chunk_id"],
        )
        return [(p.payload["chunk_id"], float(p.score)) for p in res.points]

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        return self.search_vector(self.embed_queries([query])[0], k)

    def clear(self) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)

    def close(self) -> None:
        self.client.close()
