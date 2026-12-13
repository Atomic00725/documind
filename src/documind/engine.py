"""DocuMind facade: one object for ingestion, retrieval and cited answer generation."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from documind.config import RetrievalMode, Settings, get_settings
from documind.generation import (
    LLM,
    NO_CONTEXT_ANSWER,
    build_llm,
    build_messages,
    check_citations,
)
from documind.generation.citations import normalize_citations, normalize_delta
from documind.index import BM25Index, ChunkStore, DenseIndex
from documind.index.dense import Embedder
from documind.index.store import RELOADED
from documind.ingest import chunk_documents, load_bytes, load_path
from documind.models import Answer, Document, ScoredChunk
from documind.retrieval import CrossEncoderReranker, HybridRetriever
from documind.retrieval.reranker import Reranker


@dataclass
class IngestStats:
    documents: int
    chunks_added: int
    chunks_skipped: int  # already indexed (ingestion is idempotent)

    def to_dict(self) -> dict[str, int]:
        return self.__dict__.copy()


@dataclass
class StreamEvent:
    kind: Literal["sources", "token", "done"]
    data: Any


class DocuMind:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        llm: LLM | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        in_memory: bool = False,
    ):
        self.settings = s = settings or get_settings()
        self.store = ChunkStore(None if in_memory else s.data_dir / "chunks.jsonl")
        self.dense = DenseIndex(
            model_name=s.embedding_model,
            query_prefix=s.query_prefix,
            path=None if in_memory else s.data_dir / "qdrant",
            url=None if in_memory else s.qdrant_url,
            collection=s.collection,
            embedder=embedder,
        )
        self.bm25 = BM25Index()
        self.bm25.build(self.store.all())
        self.reranker = reranker or CrossEncoderReranker(s.reranker_model)
        self.retriever = HybridRetriever(
            self.store, self.dense, self.bm25, self.reranker, s.candidates, s.rrf_k
        )
        self._llm = llm

    def _sync(self) -> None:
        """Pick up chunks added/cleared by another process sharing the same store."""
        changed = self.store.refresh()
        if changed is RELOADED:
            self.bm25.build(self.store.all())
        elif changed:
            self.bm25.add(changed)

    # ------------------------------------------------------------------ ingestion
    def ingest_documents(self, docs: list[Document]) -> IngestStats:
        self._sync()
        chunks = chunk_documents(docs, self.settings.chunk_size, self.settings.chunk_overlap)
        new = [c for c in chunks if c.chunk_id not in self.store]
        if new:
            self.dense.add(new)  # embed first: if it fails, the store stays consistent
            self.bm25.add(new)
            self.store.add(new)
        return IngestStats(len(docs), len(new), len(chunks) - len(new))

    def ingest_path(self, path: str | Path) -> IngestStats:
        return self.ingest_documents(load_path(path))

    def ingest_bytes(self, data: bytes, filename: str) -> IngestStats:
        return self.ingest_documents([load_bytes(data, filename)])

    # ------------------------------------------------------------------ retrieval
    def retrieve(
        self, question: str, k: int | None = None, mode: RetrievalMode | None = None
    ) -> list[ScoredChunk]:
        self._sync()
        res = self.retriever.retrieve(
            question, k or self.settings.top_k, mode or self.settings.retrieval_mode
        )
        return res.hits

    # ------------------------------------------------------------------ generation
    @property
    def llm(self) -> LLM:
        if self._llm is None:
            self._llm = build_llm(self.settings)  # lazy: ingestion works without an API key
        return self._llm

    def stream(
        self,
        question: str,
        k: int | None = None,
        mode: RetrievalMode | None = None,
        search_query: str | None = None,
    ) -> Iterator[StreamEvent]:
        """Yield ``sources`` once, then ``token`` deltas, then ``done`` with the Answer.

        ``search_query`` (optional) is what gets retrieved with, while ``question`` is what
        the LLM answers, e.g. to search with the bare claim but ask "is this claim true?",
        or to plug in query rewriting.
        """
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")
        self._sync()
        t0 = time.perf_counter()
        res = self.retriever.retrieve(
            (search_query or question).strip(),
            k or self.settings.top_k,
            mode or self.settings.retrieval_mode,
        )
        latency = {f"retrieve_{name}": ms for name, ms in res.timings_ms.items()}
        latency["retrieve_total"] = (time.perf_counter() - t0) * 1000
        hits = res.hits
        yield StreamEvent("sources", hits)

        if not hits:
            yield StreamEvent("token", NO_CONTEXT_ANSWER)
            yield StreamEvent(
                "done", Answer(question, NO_CONTEXT_ANSWER, [], [], [], "none", latency)
            )
            return

        t1 = time.perf_counter()
        parts: list[str] = []
        for delta in self.llm.stream(build_messages(question, hits)):
            if not parts:
                latency["llm_first_token"] = (time.perf_counter() - t1) * 1000
            delta = normalize_delta(delta)
            parts.append(delta)
            yield StreamEvent("token", delta)
        latency["llm_total"] = (time.perf_counter() - t1) * 1000
        latency["total"] = (time.perf_counter() - t0) * 1000

        text = normalize_citations("".join(parts).strip())
        report = check_citations(text, len(hits))
        yield StreamEvent(
            "done",
            Answer(question, text, hits, report.cited, report.invalid, self.llm.model, latency),
        )

    def ask(
        self,
        question: str,
        k: int | None = None,
        mode: RetrievalMode | None = None,
        search_query: str | None = None,
    ) -> Answer:
        answer: Answer | None = None
        for event in self.stream(question, k, mode, search_query):
            if event.kind == "done":
                answer = event.data
        assert answer is not None
        return answer

    # ------------------------------------------------------------------ admin
    def stats(self) -> dict[str, Any]:
        self._sync()
        return {
            "documents": len(self.store.doc_ids),
            "chunks": len(self.store),
            "vectors": self.dense.count(),
            "sources": self.store.sources(),
            "embedding_model": self.settings.embedding_model,
            "reranker_model": self.settings.reranker_model,
            "llm_provider": self.settings.llm_provider,
            "llm_model": self.settings.llm_model or self.settings.preset.default_model,
        }

    def reset(self) -> None:
        self.dense.clear()
        self.bm25.clear()
        self.store.clear()

    def close(self) -> None:
        self.dense.close()
