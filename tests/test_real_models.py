"""Integration test with the real ONNX embedding + reranker models (downloads ~200 MB once)."""

import pytest

from documind.config import Settings
from documind.engine import DocuMind
from documind.generation import FakeLLM
from tests.conftest import EXAMPLES

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def real_engine(tmp_path_factory):
    dm = DocuMind(Settings(data_dir=tmp_path_factory.mktemp("real")), llm=FakeLLM(), in_memory=True)
    dm.ingest_path(EXAMPLES)
    yield dm
    dm.close()


@pytest.mark.parametrize(
    "question,source,heading",
    [
        # paraphrased (no keyword overlap with "Parental Leave") -> needs semantics
        (
            "How long can a new mom or dad stay home with their baby?",
            "nimbus_employee_handbook.md",
            "Parental Leave",
        ),
        # exact code -> BM25's strength
        ("What does NS-409 mean?", "nimbus_api_guide.html", "Error Codes"),
        (
            "Are text-message verification codes allowed for 2FA?",
            "nimbus_security_policy.txt",
            None,
        ),
    ],
)
def test_semantic_and_lexical_queries(real_engine, question, source, heading):
    top = real_engine.retrieve(question, k=1, mode="hybrid_rerank")[0]
    assert top.chunk.source == source
    if heading:
        assert top.chunk.heading.endswith(heading)
