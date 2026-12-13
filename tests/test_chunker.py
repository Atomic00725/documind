import pytest

from documind.ingest.chunker import chunk_document, split_text
from documind.models import Document, Section


def words(n: int, prefix: str = "w") -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_short_text_is_one_chunk():
    assert split_text("hello world", chunk_size=50, overlap=5) == ["hello world"]


def test_chunks_respect_size_limit():
    text = "\n\n".join(words(30, f"p{i}_") for i in range(10))
    chunks = split_text(text, chunk_size=70, overlap=10)
    assert len(chunks) > 1
    assert all(len(c.split()) <= 70 for c in chunks)


def test_overlap_carries_words_forward():
    text = "\n\n".join(words(40, f"p{i}_") for i in range(3))
    chunks = split_text(text, chunk_size=60, overlap=10)
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert prev.split()[-10:] == nxt.split()[:10]


def test_no_words_are_lost():
    text = "\n\n".join(words(25, f"p{i}_") for i in range(8))
    chunks = split_text(text, chunk_size=50, overlap=0)
    assert " ".join(chunks).split() == text.split()


def test_giant_sentence_is_split_by_words():
    chunks = split_text(words(500), chunk_size=100, overlap=0)
    assert len(chunks) == 5


def test_sentences_kept_whole_when_possible():
    para = "First sentence is here. Second sentence follows. Third one ends it."
    chunks = split_text(para * 1, chunk_size=6, overlap=0)
    assert chunks[0].startswith("First sentence is here.")


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, -1)])
def test_invalid_arguments(size, overlap):
    with pytest.raises(ValueError):
        split_text("text", chunk_size=size, overlap=overlap)


def test_chunks_never_cross_sections_and_keep_location():
    doc = Document(
        doc_id="d1",
        source="guide.pdf",
        title="Guide",
        sections=[
            Section(words(30, "a"), heading="Intro", page=1),
            Section(words(30, "b"), heading="Setup > Docker", page=2),
        ],
    )
    chunks = chunk_document(doc, chunk_size=100, overlap=0)
    assert [c.heading for c in chunks] == ["Intro", "Setup > Docker"]
    assert [c.page for c in chunks] == [1, 2]
    assert chunks[1].chunk_id == "d1::1"
    assert chunks[1].location == "guide.pdf › Setup > Docker, p. 2"
    assert chunks[1].index_text.startswith("Guide > Setup > Docker\n\n")
