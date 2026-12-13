"""Core data structures shared by ingestion, retrieval and generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Section:
    """A contiguous piece of a document under one heading (or one PDF page)."""

    text: str
    heading: str | None = None  # e.g. "Installation > Docker"
    page: int | None = None


@dataclass
class Document:
    doc_id: str
    source: str  # file name or dataset id, shown to the user in citations
    sections: list[Section]
    title: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    source: str
    title: str | None = None
    heading: str | None = None
    page: int | None = None
    position: int = 0  # index of the chunk inside its document

    @property
    def context_header(self) -> str:
        """Title/heading breadcrumb prepended before embedding ("contextual chunk headers")."""
        parts = [p for p in (self.title, self.heading) if p]
        return " > ".join(parts)

    @property
    def index_text(self) -> str:
        """Text that is embedded and BM25-indexed: header + body."""
        header = self.context_header
        return f"{header}\n\n{self.text}" if header else self.text

    @property
    def location(self) -> str:
        """Human-readable location used in citations, e.g. 'guide.pdf, p. 3'."""
        loc = self.source
        if self.heading:
            loc += f" › {self.heading}"
        if self.page is not None:
            loc += f", p. {self.page}"
        return loc

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        return cls(**data)


@dataclass
class ScoredChunk:
    """A retrieved chunk plus the evidence of how it was ranked (shown in the UI)."""

    chunk: Chunk
    score: float
    dense_rank: int | None = None
    bm25_rank: int | None = None
    fused_rank: int | None = None
    rerank_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["chunk"] = self.chunk.to_dict()
        d["location"] = self.chunk.location
        return d


@dataclass
class Answer:
    question: str
    text: str
    sources: list[ScoredChunk]
    cited: list[int]  # 1-based source numbers the answer cites
    invalid_citations: list[int]  # cited numbers that don't match any source
    model: str
    latency_ms: dict[str, float] = field(default_factory=dict)

    @property
    def citations_valid(self) -> bool:
        return not self.invalid_citations

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.text,
            "model": self.model,
            "cited": self.cited,
            "invalid_citations": self.invalid_citations,
            "citations_valid": self.citations_valid,
            "latency_ms": self.latency_ms,
            "sources": [s.to_dict() for s in self.sources],
        }
