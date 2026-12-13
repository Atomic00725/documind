### Retrieval on BEIR scifact (300 queries, 5,183 docs)

| Pipeline | nDCG@10 | Δ vs BM25 | Recall@5 | Recall@10 | MRR@10 | p50 latency |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.692 | +0.0% | 0.745 | 0.815 | 0.659 | 0.3 ms |
| Dense, no query instruction | 0.724 | +4.5% | 0.769 | 0.844 | 0.690 | 40 ms |
| Dense (bge-small-en-v1.5) | 0.718 | +3.6% | 0.766 | 0.833 | 0.690 | 48 ms |
| Hybrid (BM25 + dense, RRF) | 0.724 | +4.6% | 0.781 | 0.851 | 0.691 | 49 ms |
| Hybrid + rerank (ms-marco-MiniLM-L-6-v2) | 0.706 | +1.9% | 0.757 | 0.829 | 0.675 | 1,452 ms |
| Hybrid + rerank (ms-marco-MiniLM-L-12-v2) | 0.719 | +3.9% | 0.760 | 0.843 | 0.688 | 2,540 ms |
| Hybrid + rerank (jina-reranker-v1-turbo-en) | **0.750** | +8.4% | 0.805 | 0.862 | 0.724 | 1,721 ms |
| Hybrid + rerank (bge-reranker-base) | 0.726 | +4.8% | 0.798 | 0.853 | 0.691 | 7,631 ms |

Embeddings: `BAAI/bge-small-en-v1.5`; rerankers score the top 30 fused chunks. Latency is per query, end to end (query embedding + search + rerank) on x86_64, 4 CPU cores, no GPU. Run date 2026-12-13.
