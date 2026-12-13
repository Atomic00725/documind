"""Retrieval benchmark: BM25 vs dense vs hybrid vs hybrid+rerank on a BEIR dataset.

Runs the exact production retriever (same chunker, indexes, fusion and reranker) and scores
document-level rankings against human relevance labels. No LLM or API key needed.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import time
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from documind.config import Settings
from documind.engine import DocuMind
from documind.evaluation import beir
from documind.evaluation.metrics import dedupe_preserve_order, mrr_at_k, ndcg_at_k, recall_at_k
from documind.generation import FakeLLM
from documind.retrieval import CrossEncoderReranker

DEFAULT_RERANKERS = [
    "Xenova/ms-marco-MiniLM-L-6-v2",
    "Xenova/ms-marco-MiniLM-L-12-v2",
    "jinaai/jina-reranker-v1-turbo-en",
    "BAAI/bge-reranker-base",
]


@dataclass
class Row:
    name: str
    mode: str
    reranker: str | None
    ndcg_at_10: float
    recall_at_5: float
    recall_at_10: float
    mrr_at_10: float
    latency_p50_ms: float
    latency_p95_ms: float


def _evaluate(dm: DocuMind, ds: beir.BeirDataset, mode: str, k_chunks: int) -> dict[str, float]:
    ndcg, r5, r10, mrr, lat = [], [], [], [], []
    queries = list(ds.queries.items())
    dm.retriever.retrieve(queries[0][1], k=k_chunks, mode=mode)  # warm-up (model load)
    for qid, text in queries:
        t = time.perf_counter()
        res = dm.retriever.retrieve(text, k=k_chunks, mode=mode)
        lat.append((time.perf_counter() - t) * 1000)
        ranked = dedupe_preserve_order([h.chunk.doc_id for h in res.hits])
        qrels = ds.qrels[qid]
        ndcg.append(ndcg_at_k(ranked, qrels, 10))
        r5.append(recall_at_k(ranked, qrels, 5))
        r10.append(recall_at_k(ranked, qrels, 10))
        mrr.append(mrr_at_k(ranked, qrels, 10))
    lat.sort()
    return {
        "ndcg_at_10": statistics.mean(ndcg),
        "recall_at_5": statistics.mean(r5),
        "recall_at_10": statistics.mean(r10),
        "mrr_at_10": statistics.mean(mrr),
        "latency_p50_ms": lat[len(lat) // 2],
        "latency_p95_ms": lat[int(len(lat) * 0.95) - 1],
    }


def run(
    dataset: str = "scifact",
    rerankers: list[str] | None = None,
    candidates: int = 30,
    data_dir: Path = Path("data/bench"),
    datasets_dir: Path = Path("eval/datasets"),
    out_dir: Path = Path("eval/results"),
    log=print,
) -> dict:
    rerankers = DEFAULT_RERANKERS if rerankers is None else rerankers
    ds = beir.load(dataset, datasets_dir)
    log(f"{dataset}: {len(ds.corpus)} docs, {len(ds.queries)} test queries")

    settings = Settings(data_dir=data_dir / dataset, collection=dataset, candidates=candidates)
    dm = DocuMind(settings, llm=FakeLLM())
    t = time.perf_counter()
    ingest = dm.ingest_documents(ds.documents())  # idempotent: cached after the first run
    index_s = time.perf_counter() - t
    log(f"indexed: {ingest} in {index_s:.1f}s ({len(dm.store)} chunks)")

    configs: list[tuple[str, str, str | None, str | None]] = [
        ("BM25", "bm25", None, None),
        ("Dense, no query instruction", "dense", None, ""),
        ("Dense (bge-small-en-v1.5)", "dense", None, None),
        ("Hybrid (BM25 + dense, RRF)", "hybrid", None, None),
    ] + [(f"Hybrid + rerank ({m.split('/')[-1]})", "hybrid_rerank", m, None) for m in rerankers]

    rows: list[Row] = []
    default_prefix = dm.dense.query_prefix
    for name, mode, reranker, prefix in configs:
        dm.dense.query_prefix = default_prefix if prefix is None else prefix
        if reranker:
            dm.retriever.reranker = CrossEncoderReranker(reranker)
        t = time.perf_counter()
        m = _evaluate(dm, ds, mode, k_chunks=candidates)
        rows.append(Row(name, mode, reranker, **m))
        log(
            f"{name:45} nDCG@10={m['ndcg_at_10']:.4f} R@10={m['recall_at_10']:.4f} "
            f"MRR@10={m['mrr_at_10']:.4f} p50={m['latency_p50_ms']:.0f}ms "
            f"({time.perf_counter() - t:.0f}s)"
        )
    dm.dense.query_prefix = default_prefix

    result = {
        "dataset": dataset,
        "date": date.today().isoformat(),
        "num_docs": len(ds.corpus),
        "num_queries": len(ds.queries),
        "num_chunks": len(dm.store),
        "embedding_model": settings.embedding_model,
        "candidates_reranked": candidates,
        "chunk_size_words": settings.chunk_size,
        "hardware": f"{platform.machine()}, {os.cpu_count()} CPU cores, no GPU",
        "rows": [asdict(r) for r in rows],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"retrieval_{dataset}.json").write_text(json.dumps(result, indent=2))
    (out_dir / f"retrieval_{dataset}.md").write_text(to_markdown(result))
    dm.close()
    return result


def _ms(x: float) -> str:
    return f"{x:.1f} ms" if x < 10 else f"{x:,.0f} ms"


def to_markdown(result: dict) -> str:
    rows = result["rows"]
    base = next(r for r in rows if r["mode"] == "bm25")["ndcg_at_10"]
    best = max(r["ndcg_at_10"] for r in rows)
    lines = [
        f"### Retrieval on BEIR {result['dataset']} "
        f"({result['num_queries']} queries, {result['num_docs']:,} docs)",
        "",
        "| Pipeline | nDCG@10 | Δ vs BM25 | Recall@5 | Recall@10 | MRR@10 | p50 latency |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        nd = f"{r['ndcg_at_10']:.3f}"
        if r["ndcg_at_10"] == best:
            nd = f"**{nd}**"
        delta = (r["ndcg_at_10"] - base) / base * 100
        lines.append(
            f"| {r['name']} | {nd} | {delta:+.1f}% | {r['recall_at_5']:.3f} | "
            f"{r['recall_at_10']:.3f} | {r['mrr_at_10']:.3f} | {_ms(r['latency_p50_ms'])} |"
        )
    lines += [
        "",
        f"Embeddings: `{result['embedding_model']}`; rerankers score the top "
        f"{result['candidates_reranked']} fused chunks. Latency is per query, end to end "
        f"(query embedding + search + rerank) on {result['hardware']}. Run date {result['date']}.",
    ]
    return "\n".join(lines) + "\n"
