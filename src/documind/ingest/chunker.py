"""Structure-aware chunking.

Chunks never cross a section boundary (heading or PDF page), so every chunk can be cited
with a precise location. Inside a section, text is packed paragraph -> sentence -> word
up to ``chunk_size`` words, with ``overlap`` words carried into the next chunk.
"""

from __future__ import annotations

import re

from documind.models import Chunk, Document

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def _split_units(text: str, max_words: int) -> list[str]:
    """Break text into units no longer than max_words: paragraphs, then sentences, then words."""
    units: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if not para:
            continue
        if len(para.split()) <= max_words:
            units.append(para)
            continue
        for sent in _SENTENCE_END.split(para):
            words = sent.split()
            for i in range(0, len(words), max_words):
                units.append(" ".join(words[i : i + max_words]))
    return units


def split_text(text: str, chunk_size: int = 220, overlap: int = 40) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be in [0, chunk_size)")

    chunks: list[str] = []
    current: list[str] = []  # words in the chunk being built
    for unit in _split_units(text, chunk_size):
        words = unit.split()
        if current and len(current) + len(words) > chunk_size:
            chunks.append(" ".join(current))
            current = current[-overlap:] if overlap else []
            # if the carried overlap plus the new unit still doesn't fit, drop the overlap
            if len(current) + len(words) > chunk_size:
                current = []
        current.extend(words)
    if current:  # always holds at least one unit not yet emitted
        chunks.append(" ".join(current))
    return chunks


def chunk_document(doc: Document, chunk_size: int = 220, overlap: int = 40) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in doc.sections:
        for piece in split_text(section.text, chunk_size, overlap):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}::{len(chunks)}",
                    doc_id=doc.doc_id,
                    text=piece,
                    source=doc.source,
                    title=doc.title,
                    heading=section.heading,
                    page=section.page,
                    position=len(chunks),
                )
            )
    return chunks


def chunk_documents(docs: list[Document], chunk_size: int = 220, overlap: int = 40) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, chunk_size, overlap)]
