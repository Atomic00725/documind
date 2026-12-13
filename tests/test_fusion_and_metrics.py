import math

import pytest

from documind.evaluation.metrics import dedupe_preserve_order, mrr_at_k, ndcg_at_k, recall_at_k
from documind.retrieval.fusion import reciprocal_rank_fusion


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d", "a"]], k=60)
    ids = [i for i, _ in fused]
    assert ids[:2] == ["b", "a"]  # in both lists, b ranked higher on average
    assert set(ids) == {"a", "b", "c", "d"}


def test_rrf_score_formula():
    fused = dict(reciprocal_rank_fusion([["x"], ["y", "x"]], k=60))
    assert fused["x"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["y"] == pytest.approx(1 / 61)


def test_rrf_weights_and_validation():
    fused = reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0, 2.0])
    assert fused[0][0] == "b"
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], weights=[1.0, 2.0])


def test_rrf_is_deterministic_on_ties():
    assert reciprocal_rank_fusion([["b"], ["a"]])[0][0] == "a"


def test_ndcg():
    qrels = {"d1": 1, "d2": 1}
    assert ndcg_at_k(["d1", "d2", "x"], qrels, 10) == pytest.approx(1.0)
    # one of two relevant docs, at rank 2: DCG = 1/log2(3), IDCG = 1 + 1/log2(3)
    expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(["x", "d1"], qrels, 10) == pytest.approx(expected)
    assert ndcg_at_k(["x", "y"], qrels, 10) == 0.0
    # single relevant doc at rank 2 -> 1/log2(3)
    assert ndcg_at_k(["x", "d1"], {"d1": 1}, 10) == pytest.approx(1 / math.log2(3))


def test_recall_and_mrr():
    qrels = {"d1": 1, "d2": 1}
    assert recall_at_k(["d1", "x", "d2"], qrels, 2) == 0.5
    assert recall_at_k(["d1", "x", "d2"], qrels, 3) == 1.0
    assert mrr_at_k(["x", "y", "d2"], qrels, 10) == pytest.approx(1 / 3)
    assert mrr_at_k(["x"], qrels, 10) == 0.0
    assert recall_at_k(["d1"], {}, 10) == 0.0


def test_dedupe_keeps_first_occurrence():
    assert dedupe_preserve_order(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]
