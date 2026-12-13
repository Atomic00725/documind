"""Offline fakes so the suite runs in seconds with no model downloads or API keys."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pytest

from documind.config import Settings
from documind.engine import DocuMind
from documind.generation import FakeLLM

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class HashEmbedder:
    """Bag-of-words hashing embedder: deterministic, lexical, good enough for tests."""

    dim = 256

    def _embed(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in _tokens(text):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def passage_embed(self, texts: Iterable[str], **kw) -> Iterable[np.ndarray]:
        return [self._embed(t) for t in texts]

    def query_embed(self, query, **kw) -> Iterable[np.ndarray]:
        queries = [query] if isinstance(query, str) else list(query)
        return [self._embed(q) for q in queries]


class OverlapReranker:
    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        q = set(_tokens(query))
        return [float(len(q.intersection(_tokens(p)))) for p in passages]


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path, chunk_size=80, chunk_overlap=10, candidates=10, top_k=3)


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM("Vacation is 25 days per year [1]. Carry-over is limited [2].")


@pytest.fixture
def engine(settings, fake_llm) -> DocuMind:
    dm = DocuMind(
        settings, llm=fake_llm, embedder=HashEmbedder(), reranker=OverlapReranker(), in_memory=True
    )
    yield dm
    dm.close()


@pytest.fixture
def loaded_engine(engine) -> DocuMind:
    engine.ingest_path(EXAMPLES)
    return engine
