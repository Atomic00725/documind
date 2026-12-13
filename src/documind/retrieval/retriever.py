"""Two-stage hybrid retrieval: (BM25 ∪ dense) --RRF--> candidates --cross-encoder--> top-k."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from documind.config import RetrievalMode
from documind.index import BM25Index, ChunkStore, DenseIndex
from documind.models import ScoredChunk
from documind.retrieval.fusion import reciprocal_rank_fusion
from documind.retrieval.reranker import Reranker

MODES: tuple[RetrievalMode, ...] = ("bm25", "dense", "hybrid", "hybrid_rerank")


@dataclass
class RetrievalResult:
    hits: list[ScoredChunk]
    timings_ms: dict[str, float] = field(default_factory=dict)


class HybridRetriever:
    def __init__(
        self,
        store: ChunkStore,
        dense: DenseIndex,
        bm25: BM25Index,
        reranker: Reranker | None = None,
        candidates: int = 30,
        rrf_k: int = 60,
    ):
        self.store = store
        self.dense = dense
        self.bm25 = bm25
        self.reranker = reranker
        self.candidates = candidates
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        k: int = 5,
        mode: RetrievalMode = "hybrid_rerank",
        query_vector: np.ndarray | None = None,
    ) -> RetrievalResult:
        """Retrieve the top-k chunks. ``query_vector`` lets callers pre-batch embeddings."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "hybrid_rerank" and self.reranker is None:
            raise ValueError("hybrid_rerank needs a reranker")

        timings: dict[str, float] = {}
        pool = max(k, self.candidates)
        dense_hits: list[tuple[str, float]] = []
        bm25_hits: list[tuple[str, float]] = []

        if mode in ("dense", "hybrid", "hybrid_rerank"):
            t = time.perf_counter()
            if query_vector is None:
                dense_hits = self.dense.search(query, pool)
            else:
                dense_hits = self.dense.search_vector(query_vector, pool)
            timings["dense"] = (time.perf_counter() - t) * 1000
        if mode in ("bm25", "hybrid", "hybrid_rerank"):
            t = time.perf_counter()
            bm25_hits = self.bm25.search(query, pool)
            timings["bm25"] = (time.perf_counter() - t) * 1000

        dense_rank = {cid: r for r, (cid, _) in enumerate(dense_hits, start=1)}
        bm25_rank = {cid: r for r, (cid, _) in enumerate(bm25_hits, start=1)}

        def make(cid: str, score: float, fused: int | None = None) -> ScoredChunk:
            return ScoredChunk(
                chunk=self.store.get(cid),
                score=score,
                dense_rank=dense_rank.get(cid),
                bm25_rank=bm25_rank.get(cid),
                fused_rank=fused,
            )

        if mode == "dense":
            return RetrievalResult([make(c, s) for c, s in dense_hits[:k]], timings)
        if mode == "bm25":
            return RetrievalResult([make(c, s) for c, s in bm25_hits[:k]], timings)

        fused = reciprocal_rank_fusion(
            [[c for c, _ in dense_hits], [c for c, _ in bm25_hits]], k=self.rrf_k
        )[:pool]
        candidates = [make(c, s, fused=i) for i, (c, s) in enumerate(fused, start=1)]
        if mode == "hybrid":
            return RetrievalResult(candidates[:k], timings)

        t = time.perf_counter()
        scores = self.reranker.score(query, [h.chunk.index_text for h in candidates])
        timings["rerank"] = (time.perf_counter() - t) * 1000
        for h, s in zip(candidates, scores, strict=True):
            h.rerank_score = s
            h.score = s
        candidates.sort(key=lambda h: h.score, reverse=True)
        return RetrievalResult(candidates[:k], timings)
