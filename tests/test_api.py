import json

import pytest
from fastapi.testclient import TestClient

from documind.api import create_app


@pytest.fixture
def client(engine):
    with TestClient(create_app(engine)) as c:
        yield c


def upload_examples(client):
    files = [
        (
            "files",
            (
                "handbook.md",
                b"# Handbook\n\n## Vacation\n\nYou get 25 vacation days.",
                "text/markdown",
            ),
        ),
        ("files", ("errors.txt", b"Error NS-507 means the storage quota is full.", "text/plain")),
    ]
    return client.post("/documents", files=files)


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_upload_and_stats(client):
    r = upload_examples(client)
    assert r.status_code == 200
    assert [i["file"] for i in r.json()["ingested"]] == ["handbook.md", "errors.txt"]
    stats = client.get("/stats").json()
    assert stats["documents"] == 2 and stats["chunks"] >= 2


def test_rejects_unsupported_file(client):
    r = client.post("/documents", files=[("files", ("x.exe", b"MZ", "application/octet-stream"))])
    assert r.status_code == 415


def test_search_and_query(client):
    upload_examples(client)
    r = client.post("/search", json={"question": "NS-507 quota", "top_k": 1, "mode": "bm25"})
    assert r.json()["results"][0]["chunk"]["source"] == "errors.txt"

    r = client.post("/query", json={"question": "How many vacation days?"})
    body = r.json()
    assert r.status_code == 200
    assert body["cited"] == [1, 2] and body["citations_valid"]
    assert body["sources"][0]["location"]


def test_query_validation(client):
    assert client.post("/query", json={"question": ""}).status_code == 422
    assert client.post("/query", json={"question": "x", "mode": "nope"}).status_code == 422


def test_stream_emits_sse_events(client):
    upload_examples(client)
    with client.stream("POST", "/query/stream", json={"question": "vacation days?"}) as r:
        body = "".join(r.iter_text())
    events = [
        line.split(": ", 1)[1].strip() for line in body.splitlines() if line.startswith("event:")
    ]
    assert events[0] == "sources" and events[-1] == "done" and "token" in events
    done = [line for line in body.splitlines() if line.startswith("data:")][-1]
    assert json.loads(done.split(": ", 1)[1])["citations_valid"] is True


def test_reset(client):
    upload_examples(client)
    client.delete("/documents")
    assert client.get("/stats").json()["chunks"] == 0
