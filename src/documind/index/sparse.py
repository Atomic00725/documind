"""Sparse (lexical) index: BM25 via bm25s with English stemming and stopword removal.

The index is rebuilt from the chunk store on startup and after each ingest. bm25s indexes
tens of thousands of chunks in well under a second, so this keeps persistence simple.
"""

from __future__ import annotations

from collections.abc import Sequence

import bm25s
import Stemmer

from documind.models import Chunk


class BM25Index:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self._stemmer = Stemmer.Stemmer("english")
        self._ids: list[str] = []
        self._texts: list[str] = []
        self._bm25: bm25s.BM25 | None = None

    def __len__(self) -> int:
        return len(self._ids)

    def _tokenize(self, texts: list[str]):
        return bm25s.tokenize(texts, stopwords="en", stemmer=self._stemmer, show_progress=False)

    def build(self, chunks: Sequence[Chunk]) -> None:
        self._ids = [c.chunk_id for c in chunks]
        self._texts = [c.index_text for c in chunks]
        self._rebuild()

    def add(self, chunks: Sequence[Chunk]) -> None:
        self._ids += [c.chunk_id for c in chunks]
        self._texts += [c.index_text for c in chunks]
        self._rebuild()

    def _rebuild(self) -> None:
        if not self._ids:
            self._bm25 = None
            return
        self._bm25 = bm25s.BM25(k1=self.k1, b=self.b)
        self._bm25.index(self._tokenize(self._texts), show_progress=False)

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        if self._bm25 is None:
            return []
        tokens = self._tokenize([query])
        if not tokens.ids or not tokens.ids[0]:
            return []  # query was only stopwords / punctuation
        k = min(k, len(self._ids))
        docs, scores = self._bm25.retrieve(tokens, k=k, show_progress=False)
        return [
            (self._ids[int(i)], float(s)) for i, s in zip(docs[0], scores[0], strict=True) if s > 0
        ]

    def clear(self) -> None:
        self._ids, self._texts, self._bm25 = [], [], None
