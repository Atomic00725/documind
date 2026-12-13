import pytest

from documind.generation.citations import (
    check_citations,
    extract_citations,
    normalize_citations,
    normalize_delta,
)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Fact [1].", [1]),
        ("Facts [1][3] and [2].", [1, 2, 3]),
        ("Both [1, 2].", [1, 2]),
        ("Range [2-4].", [2, 3, 4]),
        ("Full-width 【1】 brackets.", [1]),
        ("gpt-oss style 【2†L3-L7】 marker.", [2]),
        ("No citations here.", []),
        ("Array index a[i] and year [2024].", [2024]),
    ],
)
def test_extract(text, expected):
    assert extract_citations(text) == expected


def test_check_flags_hallucinated_and_unused_sources():
    report = check_citations("A [1]. B [4]. C [2].", num_sources=3)
    assert report.cited == [1, 2]
    assert report.invalid == [4]
    assert report.uncited == [3]
    assert not report.valid


def test_normalization():
    assert normalize_delta("x 【1】") == "x [1]"
    assert normalize_citations("see 【3†L1-L2】.") == "see [3]."
