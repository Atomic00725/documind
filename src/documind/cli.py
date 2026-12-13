"""Command-line interface: `documind ingest|ask|search|stats|reset|serve|bench`."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from documind.config import RetrievalMode

app = typer.Typer(
    help="DocuMind: hybrid-search RAG with verifiable citations.", no_args_is_help=True
)
bench = typer.Typer(help="Run evaluations.", no_args_is_help=True)
app.add_typer(bench, name="bench")


def _engine():
    from documind.engine import DocuMind

    return DocuMind()


@app.command()
def ingest(paths: list[Path] = typer.Argument(..., help="Files or folders to index")) -> None:
    """Index PDF, Markdown, HTML and text files."""
    dm = _engine()
    for p in paths:
        stats = dm.ingest_path(p)
        typer.echo(
            f"{p}: {stats.documents} docs, +{stats.chunks_added} chunks "
            f"({stats.chunks_skipped} already indexed)"
        )
    typer.echo(f"Index now holds {len(dm.store)} chunks from {len(dm.store.doc_ids)} documents.")


@app.command()
def ask(
    question: str,
    k: int = typer.Option(None, "--k", help="Number of sources to give the LLM"),
    mode: RetrievalMode = typer.Option(None, "--mode"),
    show_sources: bool = typer.Option(True, "--sources/--no-sources"),
) -> None:
    """Ask a question; the answer streams to the terminal with [n] citations."""
    dm = _engine()
    for ev in dm.stream(question, k, mode):
        if ev.kind == "token":
            typer.echo(ev.data, nl=False)
        elif ev.kind == "done":
            a = ev.data
            typer.echo("\n")
            if a.invalid_citations:
                typer.secho(f"⚠ invalid citations: {a.invalid_citations}", fg="yellow")
            if show_sources:
                for i, h in enumerate(a.sources, start=1):
                    mark = "*" if i in a.cited else " "
                    typer.echo(f"{mark}[{i}] {h.chunk.location}  (score {h.score:.3f})")
            typer.echo(f"\n{a.model} · {a.latency_ms.get('total', 0):.0f} ms")


@app.command()
def search(
    query: str,
    k: int = typer.Option(5, "--k"),
    mode: RetrievalMode = typer.Option(None, "--mode"),
) -> None:
    """Retrieve chunks without calling the LLM."""
    for i, h in enumerate(_engine().retrieve(query, k, mode), start=1):
        typer.secho(
            f"[{i}] {h.chunk.location}  score={h.score:.3f} "
            f"dense#{h.dense_rank} bm25#{h.bm25_rank}",
            bold=True,
        )
        typer.echo(f"    {h.chunk.text[:240]}...\n")


@app.command()
def stats() -> None:
    """Show index statistics."""
    typer.echo(json.dumps(_engine().stats(), indent=2))


@app.command()
def reset(yes: bool = typer.Option(False, "--yes", help="Skip confirmation")) -> None:
    """Delete the whole index."""
    if yes or typer.confirm("Delete all indexed documents?"):
        _engine().reset()
        typer.echo("Index cleared.")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start the REST API (docs at /docs)."""
    import uvicorn

    uvicorn.run("documind.api:app", host=host, port=port)


@bench.command("retrieval")
def bench_retrieval(
    dataset: str = typer.Option("scifact", help="BEIR dataset name"),
    reranker: list[str] = typer.Option(None, help="Reranker model(s); default: a preset list"),
    candidates: int = typer.Option(30, help="Fused candidates passed to the reranker"),
) -> None:
    """BM25 vs dense vs hybrid vs hybrid+rerank on a BEIR benchmark (no API key needed)."""
    from documind.evaluation.retrieval_bench import run

    run(dataset, reranker or None, candidates)


@bench.command("answers")
def bench_answers(
    dataset: str = typer.Option("scifact"),
    n: int = typer.Option(30, help="Number of questions (each costs 2 LLM calls)"),
    judge_model: str = typer.Option("openai/gpt-oss-20b", help="LLM-as-judge model"),
) -> None:
    """Answer-quality eval: citation precision + LLM-judged faithfulness."""
    from documind.evaluation.answer_eval import run

    run(dataset, n, judge_model)


if __name__ == "__main__":
    app()
