# 📚 DocuMind

**A RAG engine that combines hybrid search, cross-encoder reranking and verified citations, with a reproducible evaluation harness.**

Ask questions about your PDFs, Markdown, HTML and text files. DocuMind finds the right passages with **BM25 + dense vectors fused by Reciprocal Rank Fusion**, reorders them with a **cross-encoder**, and streams an answer in which every claim cites its source as **[n]**. The code then checks each citation against what was actually retrieved.

It runs **entirely free**: local ONNX models for embeddings and reranking, and any OpenAI-compatible LLM for answers (Groq free tier by default, or fully offline with Ollama).

[![CI](https://github.com/Atomic00725/documind/actions/workflows/ci.yml/badge.svg)](https://github.com/Atomic00725/documind/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

<!-- RESULTS -->

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        F[PDF / MD / HTML / TXT] --> P[Structure-aware parser<br/>headings, pages]
        P --> C[Chunker<br/>220 words, 40 overlap,<br/>never crosses a section]
        C --> E[bge-small-en-v1.5<br/>ONNX embeddings]
        C --> B[(BM25 index<br/>stemmed, stopwords)]
        E --> Q[(Qdrant)]
    end
    subgraph Query
        U[Question] --> D[Dense search]
        U --> K[BM25 search]
        D --> R[Reciprocal Rank Fusion]
        K --> R
        R -->|top 30| X[Cross-encoder reranker]
        X -->|top 5| L[LLM: Groq / Ollama / Gemini]
        L --> V[Citation verifier]
        V --> A[Answer with clickable sources]
    end
    Q -.-> D
    B -.-> K
```

| Stage | Implementation | Why |
|---|---|---|
| Parsing | `pypdf`, `markdown-it`, BeautifulSoup | Keeps heading breadcrumbs and page numbers, so citations point to *where* in a file |
| Chunking | Paragraph → sentence → word packing with overlap | Chunks never straddle two sections; the heading is prepended before embedding ("contextual chunk headers") |
| Dense retrieval | `BAAI/bge-small-en-v1.5` via fastembed (ONNX, CPU) + Qdrant | Semantic matches for paraphrased questions |
| Lexical retrieval | BM25 (`bm25s`) with Snowball stemming | Exact terms that embeddings blur: error codes, names, IDs |
| Fusion | Reciprocal Rank Fusion, k = 60 | Combines rankings without normalising incompatible scores |
| Reranking | Cross-encoder over the top 30 fused chunks | Reads query and passage *together*: the biggest precision lever |
| Generation | Any OpenAI-compatible endpoint, streamed | Swap Groq ↔ Ollama ↔ Gemini with one env var |
| Grounding | System prompt + citation parser/verifier | Flags any `[n]` that doesn't match a retrieved source; abstains when the context lacks the answer |

## Quick start

```bash
git clone https://github.com/Atomic00725/documind.git
cd documind
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env      # then paste your free Groq key into .env
```

Get a free Groq API key at <https://console.groq.com/keys> (no credit card). To run with **no API at all**, install [Ollama](https://ollama.com), run `ollama pull llama3.2` and set `DOCUMIND_LLM_PROVIDER=ollama` in `.env`.

```bash
# Web UI: upload files or click "Load example documents"
streamlit run app/streamlit_app.py

# CLI
documind ingest examples/
documind ask "How many vacation days do I get, and can I carry them over?"
documind search "NS-507" --mode bm25        # retrieval only, no LLM

# REST API with streaming (OpenAPI docs at http://localhost:8000/docs)
documind serve

# Everything in Docker: Qdrant server + API + UI
docker compose up --build
```

The first run downloads the embedding and reranker models (~150 MB, cached afterwards).

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/documents` | Upload one or more files (multipart) |
| `POST` | `/query` | `{"question", "top_k"?, "mode"?}` → answer, citations, sources, latency |
| `POST` | `/query/stream` | Same, as Server-Sent Events: `sources` → `token`… → `done` |
| `POST` | `/search` | Retrieval only, with each hit's dense/BM25/fused rank and rerank score |
| `GET` | `/stats` | Index statistics |
| `DELETE` | `/documents` | Clear the index |

`mode` is one of `bm25`, `dense`, `hybrid`, `hybrid_rerank` (default).

## Evaluation

Both evaluations are reproducible with one command each:

```bash
documind bench retrieval --dataset scifact   # no API key needed, ~15 min on a laptop CPU
documind bench answers --dataset scifact --n 30   # 60 LLM calls, fits the Groq free tier
```

- **Retrieval benchmark** runs the production retriever (same chunker, indexes, fusion and reranker) on [BEIR SciFact](https://github.com/beir-cellar/beir): 5,183 scientific abstracts and 300 expert-written claims with human relevance labels. Chunk hits are collapsed to document rankings and scored with nDCG@10, Recall@k and MRR@10.
- **Answer evaluation** asks the full pipeline whether each claim is supported, then measures citation validity, citation precision against the human labels, and faithfulness judged by a *different* LLM (to reduce self-preference bias).

Raw per-query outputs are in [`eval/results/`](eval/results).

## Project layout

```
src/documind/
├── ingest/        loaders.py (PDF/MD/HTML/TXT → sections), chunker.py
├── index/         dense.py (fastembed + Qdrant), sparse.py (BM25), store.py (chunk store)
├── retrieval/     fusion.py (RRF), reranker.py (cross-encoder), retriever.py (pipeline)
├── generation/    llm.py (provider-agnostic), prompts.py, citations.py
├── evaluation/    metrics.py, beir.py, retrieval_bench.py, answer_eval.py
├── engine.py      DocuMind facade: ingest → retrieve → stream answer → verify
├── api.py         FastAPI + SSE
└── cli.py         Typer CLI
app/streamlit_app.py   chat UI with source inspector
tests/                 55 tests: offline fakes for CI, plus real-model integration tests
```

## Configuration

All settings are environment variables (or `.env`) with the `DOCUMIND_` prefix. See [`config.py`](src/documind/config.py).

| Variable | Default | |
|---|---|---|
| `DOCUMIND_LLM_PROVIDER` | `groq` | `groq`, `ollama`, `gemini`, `openai_compatible` |
| `DOCUMIND_LLM_MODEL` | per provider | e.g. `openai/gpt-oss-120b`, `llama3.2` |
| `DOCUMIND_RETRIEVAL_MODE` | `hybrid_rerank` | `bm25`, `dense`, `hybrid`, `hybrid_rerank` |
| `DOCUMIND_TOP_K` | `5` | Sources passed to the LLM |
| `DOCUMIND_CANDIDATES` | `30` | Fused candidates the reranker scores |
| `DOCUMIND_RERANKER_MODEL` | see config | Any fastembed cross-encoder |
| `DOCUMIND_QDRANT_URL` | unset | Use a Qdrant server instead of embedded storage |

## Testing

```bash
make test       # 55 offline tests in ~1 s (fake embedder / reranker / LLM)
make test-all   # + integration tests with the real ONNX models
make lint
```

CI runs lint, the offline suite on Python 3.10 and 3.12, the real-model integration tests, and a Docker build.

## License

MIT
