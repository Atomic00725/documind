### Answer quality on BEIR scifact (30 questions)

| Metric | Value |
|---|---:|
| Context recall (relevant doc in top-5 sources) | 83.3% |
| Answers with citations (or correct abstention) | 100.0% |
| Citation validity (no hallucinated source numbers) | 100.0% |
| Citation precision vs. human labels (lower bound) | 73.0% |
| Faithful, judged by LLM | 96.7% |
| Partially faithful | 3.3% |
| Unfaithful | 0.0% |
| Abstained ("the documents don't contain enough information") | 40.0% |

Generator `groq/openai/gpt-oss-120b`, judge `openai/gpt-oss-20b` (a different model, to reduce self-preference bias), retrieval hybrid_rerank, top 5 sources with `jinaai/jina-reranker-v1-turbo-en`. Run date 2026-12-13.
