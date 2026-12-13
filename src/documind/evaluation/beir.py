"""Download and load BEIR-format datasets (corpus.jsonl, queries.jsonl, qrels/test.tsv)."""

from __future__ import annotations

import csv
import io
import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from documind.models import Document, Section

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"


@dataclass
class BeirDataset:
    name: str
    corpus: dict[str, tuple[str, str]]  # doc_id -> (title, text)
    queries: dict[str, str]  # query_id -> text (only queries that have qrels)
    qrels: dict[str, dict[str, int]]  # query_id -> {doc_id: relevance}

    def documents(self) -> list[Document]:
        return [
            Document(
                doc_id=doc_id,
                source=f"{self.name}:{doc_id}",
                title=title or None,
                sections=[Section(text=text)],
            )
            for doc_id, (title, text) in self.corpus.items()
        ]


def download(name: str, root: Path) -> Path:
    target = root / name
    if (target / "corpus.jsonl").exists():
        return target
    root.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(BEIR_URL.format(name=name), timeout=120) as resp:
        data = resp.read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for member in zf.namelist():  # guard against path traversal in the archive
            if Path(member).is_absolute() or ".." in Path(member).parts:
                raise ValueError(f"unsafe path in archive: {member}")
        zf.extractall(root)
    return target


def load(name: str, root: Path = Path("eval/datasets"), split: str = "test") -> BeirDataset:
    path = download(name, root)
    corpus = {}
    with (path / "corpus.jsonl").open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            corpus[str(d["_id"])] = (d.get("title", ""), d.get("text", ""))

    qrels: dict[str, dict[str, int]] = {}
    with (path / "qrels" / f"{split}.tsv").open(encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # header
        for qid, did, score in reader:
            qrels.setdefault(qid, {})[did] = int(score)

    queries = {}
    with (path / "queries.jsonl").open(encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            if str(q["_id"]) in qrels:
                queries[str(q["_id"])] = q["text"]
    return BeirDataset(name, corpus, queries, qrels)
