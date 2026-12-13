"""FastAPI service: upload documents, ask questions (JSON or Server-Sent Events stream)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from documind import __version__
from documind.config import RetrievalMode
from documind.engine import DocuMind
from documind.ingest import SUPPORTED_EXTENSIONS

MAX_UPLOAD_BYTES = 25 * 1024 * 1024


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    mode: RetrievalMode | None = None


def create_app(engine: DocuMind | None = None) -> FastAPI:
    state: dict[str, DocuMind] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        state["dm"] = engine or DocuMind()
        yield
        state["dm"].close()

    app = FastAPI(title="DocuMind", version=__version__, lifespan=lifespan)

    def dm() -> DocuMind:
        return state["dm"]

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/stats")
    def stats() -> dict:
        return dm().stats()

    @app.post("/documents")
    async def upload(files: list[UploadFile] = File(...)) -> dict:
        results = []
        for f in files:
            name = f.filename or "upload.txt"
            if not any(name.lower().endswith(ext) for ext in SUPPORTED_EXTENSIONS):
                raise HTTPException(415, f"{name}: unsupported type {sorted(SUPPORTED_EXTENSIONS)}")
            data = await f.read()
            if len(data) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, f"{name}: larger than {MAX_UPLOAD_BYTES // 2**20} MB")
            stats = await run_in_threadpool(dm().ingest_bytes, data, name)
            results.append({"file": name, **stats.to_dict()})
        return {"ingested": results}

    @app.delete("/documents")
    def reset() -> dict:
        dm().reset()
        return {"status": "index cleared"}

    @app.post("/search")
    def search(req: QueryRequest) -> dict:
        hits = dm().retrieve(req.question, req.top_k, req.mode)
        return {"question": req.question, "results": [h.to_dict() for h in hits]}

    @app.post("/query")
    def query(req: QueryRequest) -> dict:
        try:
            return dm().ask(req.question, req.top_k, req.mode).to_dict()
        except ValueError as e:  # e.g. missing API key
            raise HTTPException(400, str(e)) from e

    @app.post("/query/stream")
    def query_stream(req: QueryRequest) -> EventSourceResponse:
        """SSE events: `sources` (retrieved chunks), `token` (answer deltas), `done` (final)."""

        def events() -> Iterator[dict]:
            try:
                for ev in dm().stream(req.question, req.top_k, req.mode):
                    if ev.kind == "sources":
                        data = [h.to_dict() for h in ev.data]
                    elif ev.kind == "token":
                        data = ev.data
                    else:
                        data = ev.data.to_dict()
                    yield {"event": ev.kind, "data": json.dumps(data)}
            except Exception as e:  # surface errors to the client instead of a dead stream
                yield {"event": "error", "data": json.dumps(str(e))}

        return EventSourceResponse(events())

    return app


app = create_app()
