import pytest

from documind.engine import DocuMind
from documind.generation import NO_CONTEXT_ANSWER
from documind.retrieval.retriever import MODES
from tests.conftest import EXAMPLES, HashEmbedder, OverlapReranker


def test_ingest_is_idempotent(loaded_engine):
    n = len(loaded_engine.store)
    assert n > 0
    assert loaded_engine.dense.count() == n
    stats = loaded_engine.ingest_path(EXAMPLES)
    assert stats.chunks_added == 0 and stats.chunks_skipped == n


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_finds_the_right_document(loaded_engine, mode):
    hits = loaded_engine.retrieve("NS-507 bucket storage quota error code", k=3, mode=mode)
    assert hits, mode
    assert hits[0].chunk.source == "nimbus_api_guide.html"


def test_hybrid_records_provenance(loaded_engine):
    hits = loaded_engine.retrieve("parental leave weeks", k=3, mode="hybrid_rerank")
    top = hits[0]
    assert top.chunk.heading.endswith("Parental Leave")
    assert top.fused_rank is not None and top.rerank_score is not None
    assert top.dense_rank is not None or top.bm25_rank is not None


def test_stream_event_order_and_answer(loaded_engine, fake_llm):
    events = list(loaded_engine.stream("How many vacation days do I get?"))
    kinds = [e.kind for e in events]
    assert kinds[0] == "sources" and kinds[-1] == "done"
    assert set(kinds[1:-1]) == {"token"}
    answer = events[-1].data
    assert answer.cited == [1, 2]
    assert answer.citations_valid
    assert "".join(e.data for e in events if e.kind == "token").strip() == answer.text
    # the prompt actually contained the numbered sources
    user_msg = fake_llm.calls[-1][-1]["content"]
    assert "[1] (" in user_msg and "Question: How many vacation days" in user_msg


def test_hallucinated_citation_is_flagged(loaded_engine, fake_llm):
    fake_llm.answer = "Something [9]."
    answer = loaded_engine.ask("vacation days", k=3)
    assert answer.invalid_citations == [9]
    assert not answer.citations_valid


def test_empty_index_abstains_without_calling_llm(engine, fake_llm):
    answer = engine.ask("anything?")
    assert answer.text == NO_CONTEXT_ANSWER
    assert fake_llm.calls == []


def test_empty_question_rejected(loaded_engine):
    with pytest.raises(ValueError):
        loaded_engine.ask("   ")


def test_reset_clears_everything(loaded_engine):
    loaded_engine.reset()
    assert len(loaded_engine.store) == 0
    assert loaded_engine.dense.count() == 0
    assert loaded_engine.retrieve("vacation", mode="bm25") == []


def test_persistence_across_instances(settings, fake_llm):
    kw = {"llm": fake_llm, "embedder": HashEmbedder(), "reranker": OverlapReranker()}
    dm = DocuMind(settings, **kw)
    dm.ingest_path(EXAMPLES)
    n = len(dm.store)
    dm.close()
    dm2 = DocuMind(settings, **kw)  # reloads chunks + Qdrant from disk, rebuilds BM25
    assert len(dm2.store) == n and dm2.dense.count() == n
    assert (
        dm2.retrieve("NS-409 retention", k=1, mode="bm25")[0].chunk.source
        == "nimbus_api_guide.html"
    )
    dm2.close()


def test_two_processes_share_one_store(settings, fake_llm):
    """API + UI scenario: one process ingests, the other sees it (BM25 stays in sync)."""
    from documind.index import ChunkStore

    kw = {"llm": fake_llm, "embedder": HashEmbedder(), "reranker": OverlapReranker()}
    writer = DocuMind(settings, **kw)
    reader_store = ChunkStore(settings.data_dir / "chunks.jsonl")
    writer.ingest_path(EXAMPLES)
    assert len(reader_store.refresh()) == len(writer.store)
    writer.reset()
    assert reader_store.refresh() is None and len(reader_store) == 0  # full reload after clear
    writer.close()


def test_search_query_decouples_retrieval_from_the_question(loaded_engine, fake_llm):
    answer = loaded_engine.ask(
        "Summarise what this error means for me.", k=1, mode="bm25", search_query="NS-507 quota"
    )
    assert answer.sources[0].chunk.source == "nimbus_api_guide.html"
    assert "Question: Summarise what this error means" in fake_llm.calls[-1][-1]["content"]
