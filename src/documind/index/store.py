"""Source of truth for chunk text + metadata, persisted as an append-only JSON Lines file.

Several processes (e.g. the API and the Streamlit UI sharing one Qdrant server) can use the
same file: ``refresh()`` picks up lines appended by other processes, or reloads everything
if the file was truncated / deleted (another process cleared the index).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from documind.models import Chunk

RELOADED = None  # sentinel returned by refresh() after a full reload


class ChunkStore:
    def __init__(self, path: Path | None = None):
        self.path = path
        self._chunks: dict[str, Chunk] = {}
        self._offset = 0  # bytes of the file already loaded
        self.refresh()

    def __len__(self) -> int:
        return len(self._chunks)

    def __contains__(self, chunk_id: str) -> bool:
        return chunk_id in self._chunks

    @property
    def doc_ids(self) -> set[str]:
        return {c.doc_id for c in self._chunks.values()}

    def sources(self) -> dict[str, int]:
        """source name -> number of chunks."""
        out: dict[str, int] = {}
        for c in self._chunks.values():
            out[c.source] = out.get(c.source, 0) + 1
        return out

    def refresh(self) -> list[Chunk] | None:
        """Load lines appended since the last read. Returns the new chunks, or RELOADED."""
        if self.path is None:
            return []
        size = self.path.stat().st_size if self.path.exists() else 0
        if size < self._offset:  # truncated or deleted by another process
            self._chunks.clear()
            self._offset = 0
            self._read_new()
            return RELOADED
        return self._read_new() if size > self._offset else []

    def _read_new(self) -> list[Chunk]:
        if self.path is None or not self.path.exists():
            return []
        with self.path.open("rb") as f:
            f.seek(self._offset)
            data = f.read()
        complete = data[: data.rfind(b"\n") + 1]  # ignore a half-written last line
        self._offset += len(complete)
        new = []
        for line in complete.decode("utf-8").splitlines():
            if line.strip():
                c = Chunk.from_dict(json.loads(line))
                if c.chunk_id not in self._chunks:
                    self._chunks[c.chunk_id] = c
                    new.append(c)
        return new

    def add(self, chunks: Iterable[Chunk]) -> list[Chunk]:
        """Add chunks, skipping ones already stored. Returns the newly added chunks."""
        new = [c for c in chunks if c.chunk_id not in self._chunks]
        for c in new:
            self._chunks[c.chunk_id] = c
        if new and self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write("".join(json.dumps(c.to_dict(), ensure_ascii=False) + "\n" for c in new))
            self._offset = self.path.stat().st_size
        return new

    def get(self, chunk_id: str) -> Chunk:
        return self._chunks[chunk_id]

    def all(self) -> list[Chunk]:
        return list(self._chunks.values())

    def clear(self) -> None:
        self._chunks.clear()
        self._offset = 0
        if self.path and self.path.exists():
            self.path.unlink()
