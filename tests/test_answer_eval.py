from documind.evaluation.answer_eval import _parse_judge, summarize


def test_parse_complete_json():
    out = _parse_judge('ok {"verdict": "faithful", "unsupported_claims": [], "reason": "fine"}')
    assert out["verdict"] == "faithful" and out["reason"] == "fine"


def test_parse_truncated_json_recovers_verdict():
    out = _parse_judge('{"verdict":"partial","unsupported_claims":["x"],"reason":"The first par')
    assert out["verdict"] == "partial"


def test_parse_garbage():
    assert _parse_judge("no json here")["verdict"] == "unparsed"
    assert _parse_judge('{"verdict": "maybe"}')["verdict"] == "unparsed"


def test_summarize_counts():
    base = {"invalid_citations": [], "latency_total_ms": 100.0}
    records = [
        {
            **base,
            "context_hit": True,
            "cited": [1, 2],
            "cited_relevant": 1,
            "abstained": False,
            "verdict": "faithful",
        },
        {
            **base,
            "context_hit": False,
            "cited": [],
            "cited_relevant": 0,
            "abstained": True,
            "verdict": "faithful",
        },
    ]
    s = summarize({"dataset": "x"}, records)
    assert s["context_recall_pct"] == 50.0
    assert s["citation_rate_pct"] == 100.0
    assert s["citation_precision_pct"] == 50.0
    assert s["faithful_pct"] == 100.0 and s["abstain_pct"] == 50.0
