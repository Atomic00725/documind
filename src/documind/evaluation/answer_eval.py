"""Answer-quality evaluation on a BEIR dataset with an LLM generator and an LLM judge.

Metrics
- context_recall: a human-labelled relevant document is among the sources given to the LLM
- citation_rate: answer cites at least one source (or correctly abstains)
- citation_validity: every [n] refers to a real source (no hallucinated citations)
- citation_precision: share of cited sources that humans labelled relevant
  (a lower bound: an unlabelled source can still legitimately support a sentence)
- faithfulness: an independent LLM judge checks every claim against the cited sources
"""

from __future__ import annotations

import json
import re
import statistics
import time
from datetime import date
from pathlib import Path

import openai

from documind.config import Settings, get_settings
from documind.engine import DocuMind
from documind.evaluation import beir
from documind.generation.llm import OpenAICompatibleLLM
from documind.generation.prompts import format_sources

JUDGE_SYSTEM = """\
You are a strict evaluator of retrieval-augmented answers. You receive numbered sources and \
an answer that cites them as [n]. Check every factual claim in the answer against the sources.

Return only JSON: {"verdict": "faithful" | "partial" | "unfaithful", \
"unsupported_claims": [<claims not supported by the sources>], "reason": "<one sentence>"}

- faithful: every claim is supported by the sources (an answer that correctly says the sources \
are insufficient is faithful)
- partial: the main point is supported but at least one detail is not
- unfaithful: the main point is unsupported or contradicts the sources"""

ABSTAIN = re.compile(r"don.t contain enough information|not enough information", re.I)


def _with_retry(fn, *args, attempts: int = 6, log=print):
    for i in range(attempts):
        try:
            return fn(*args)
        except openai.RateLimitError:
            wait = 15 * (i + 1)
            log(f"  rate limited, sleeping {wait}s")
            time.sleep(wait)
    return fn(*args)


VERDICTS = {"faithful", "partial", "unfaithful"}
_VERDICT_FIELD = re.compile(r'"verdict"\s*:\s*"(faithful|partial|unfaithful)"')


def _parse_judge(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    verdict = data.get("verdict")
    if verdict not in VERDICTS:
        # truncated JSON (judge hit its token limit): the verdict field comes first
        field = _VERDICT_FIELD.search(text)
        verdict = field.group(1) if field else "unparsed"
    return {
        "verdict": verdict,
        "unsupported_claims": data.get("unsupported_claims", []),
        "reason": data.get("reason", ""),
        "judge_raw": text,
    }


def run(
    dataset: str = "scifact",
    n: int = 30,
    judge_model: str = "openai/gpt-oss-20b",
    data_dir: Path = Path("data/bench"),
    datasets_dir: Path = Path("eval/datasets"),
    out_dir: Path = Path("eval/results"),
    log=print,
) -> dict:
    ds = beir.load(dataset, datasets_dir)
    base = get_settings()
    settings = Settings(data_dir=data_dir / dataset, collection=dataset)
    dm = DocuMind(settings)
    if len(dm.store) == 0:
        log("index empty, building it (first run only)…")
        dm.ingest_documents(ds.documents())
    judge = OpenAICompatibleLLM(
        base_url=base.resolved_base_url,
        api_key=base.resolved_api_key,
        model=judge_model,
        temperature=0.0,
        max_tokens=2048,
        reasoning_effort="medium",
    )

    qids = sorted(ds.queries, key=lambda q: int(q) if q.isdigit() else q)[:n]
    records = []
    for i, qid in enumerate(qids, start=1):
        claim = ds.queries[qid]
        question = (
            f"Is the following claim supported or contradicted by the research? Claim: {claim}"
        )
        # retrieve with the bare claim; the wrapper words would only add noise to search
        ans = _with_retry(dm.ask, question, 5, "hybrid_rerank", claim, log=log)
        relevant = {d for d, r in ds.qrels[qid].items() if r > 0}
        src_docs = [h.chunk.doc_id for h in ans.sources]
        cited_docs = [src_docs[c - 1] for c in ans.cited]
        abstained = bool(ABSTAIN.search(ans.text))

        verdict = _with_retry(
            judge.complete,
            [
                {"role": "system", "content": JUDGE_SYSTEM},
                {
                    "role": "user",
                    "content": f"Sources:\n\n{format_sources(ans.sources)}\n\n"
                    f"Question: {question}\n\nAnswer:\n{ans.text}",
                },
            ],
            log=log,
        )
        judged = _parse_judge(verdict)
        rec = {
            "query_id": qid,
            "claim": claim,
            "answer": ans.text,
            "context_hit": bool(relevant.intersection(src_docs)),
            "cited": ans.cited,
            "invalid_citations": ans.invalid_citations,
            "cited_relevant": sum(d in relevant for d in cited_docs),
            "abstained": abstained,
            "latency_total_ms": ans.latency_ms.get("total"),
            "latency_first_token_ms": ans.latency_ms.get("llm_first_token"),
            **judged,
        }
        records.append(rec)
        log(
            f"[{i}/{len(qids)}] {judged['verdict']:10} cited={ans.cited} "
            f"relevant_cited={rec['cited_relevant']} context_hit={rec['context_hit']}"
        )

    meta = {
        "dataset": dataset,
        "date": date.today().isoformat(),
        "generator": f"{base.llm_provider}/{base.resolved_model}",
        "judge": judge_model,
        "retrieval": "hybrid_rerank, top 5 sources",
        "reranker": settings.reranker_model,
    }
    summary = write_results(meta, records, out_dir)
    log(json.dumps(summary, indent=2))
    dm.close()
    return summary


def _pct(xs) -> float:
    xs = list(xs)
    return round(100 * sum(xs) / len(xs), 1) if xs else 0.0


def summarize(meta: dict, records: list[dict]) -> dict:
    cited_total = sum(len(r["cited"]) for r in records)
    verdicts = [r["verdict"] for r in records]
    lat = [r["latency_total_ms"] for r in records if r.get("latency_total_ms")]
    return {
        **meta,
        "questions": len(records),
        "context_recall_pct": _pct(r["context_hit"] for r in records),
        "citation_rate_pct": _pct(bool(r["cited"]) or r["abstained"] for r in records),
        "citation_validity_pct": _pct(not r["invalid_citations"] for r in records),
        "citation_precision_pct": round(
            100 * sum(r["cited_relevant"] for r in records) / cited_total, 1
        )
        if cited_total
        else 0.0,
        "faithful_pct": _pct(v == "faithful" for v in verdicts),
        "partial_pct": _pct(v == "partial" for v in verdicts),
        "unfaithful_pct": _pct(v == "unfaithful" for v in verdicts),
        "unparsed_pct": _pct(v == "unparsed" for v in verdicts),
        "abstain_pct": _pct(r["abstained"] for r in records),
        # includes free-tier rate-limit waits, so it is not a measure of pipeline speed
        "latency_total_p50_ms_incl_rate_limits": round(statistics.median(lat)) if lat else None,
    }


def write_results(meta: dict, records: list[dict], out_dir: Path) -> dict:
    summary = summarize(meta, records)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"answers_{meta['dataset']}"
    (out_dir / f"{name}.json").write_text(
        json.dumps({"summary": summary, "records": records}, indent=2, ensure_ascii=False)
    )
    (out_dir / f"{name}.md").write_text(to_markdown(summary))
    return summary


def rescore(path: Path) -> dict:
    """Re-parse saved judge outputs (no API calls) and rewrite the summary."""
    data = json.loads(path.read_text())
    for r in data["records"]:
        if r["verdict"] not in VERDICTS:
            raw = r.get("judge_raw") or r.get("reason", "")
            r.update({k: v for k, v in _parse_judge(raw).items() if v or k == "verdict"})
    meta_keys = ("dataset", "date", "generator", "judge", "retrieval", "reranker")
    meta = {k: data["summary"][k] for k in meta_keys}
    return write_results(meta, data["records"], path.parent)


def to_markdown(s: dict) -> str:
    return f"""### Answer quality on BEIR {s["dataset"]} ({s["questions"]} questions)

| Metric | Value |
|---|---:|
| Context recall (relevant doc in top-5 sources) | {s["context_recall_pct"]}% |
| Answers with citations (or correct abstention) | {s["citation_rate_pct"]}% |
| Citation validity (no hallucinated source numbers) | {s["citation_validity_pct"]}% |
| Citation precision vs. human labels (lower bound) | {s["citation_precision_pct"]}% |
| Faithful, judged by LLM | {s["faithful_pct"]}% |
| Partially faithful | {s["partial_pct"]}% |
| Unfaithful | {s["unfaithful_pct"]}% |
| Abstained ("the documents don't contain enough information") | {s["abstain_pct"]}% |

Generator `{s["generator"]}`, judge `{s["judge"]}` (a different model, to reduce \
self-preference bias), retrieval {s["retrieval"]} with `{s["reranker"]}`. Run date {s["date"]}.
"""
