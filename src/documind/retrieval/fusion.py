"""Reciprocal Rank Fusion (Cormack et al., SIGIR 2009).

RRF merges ranked lists using only rank positions: score(d) = sum_i 1 / (k + rank_i(d)).
It needs no score normalisation, which matters because BM25 scores are unbounded while
cosine similarities live in [-1, 1].
"""

from __future__ import annotations

from collections.abc import Sequence


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse ranked id lists (best first). Returns (id, score) sorted by fused score."""
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights must match the number of rankings")

    scores: dict[str, float] = {}
    for ranking, w in zip(rankings, weights, strict=True):
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + w / (k + rank)
    # ties broken by id for deterministic output
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
