"""Parse and verify [n] citations in generated answers."""

from __future__ import annotations

import re
from dataclasses import dataclass

# matches [1], [1, 3], [1,2,3], [2-4] (ranges), and [1][2] (as separate matches)
_CITATION = re.compile(r"\[(\d+(?:\s*[-–,]\s*\d+)*)\]")
# gpt-oss models sometimes emit "【1】" or "【1†L3-L5】" instead of "[1]"
_DAGGER_SUFFIX = re.compile(r"\[(\d+)†[^\]]*\]")


def normalize_delta(delta: str) -> str:
    """Per-token normalisation that is safe to apply while streaming."""
    return delta.replace("【", "[").replace("】", "]")


def normalize_citations(text: str) -> str:
    """Rewrite non-standard citation markers in a full answer to plain [n]."""
    return _DAGGER_SUFFIX.sub(r"[\1]", normalize_delta(text))


def extract_citations(text: str) -> list[int]:
    """Return the sorted unique source numbers cited in ``text``."""
    found: set[int] = set()
    for group in _CITATION.findall(normalize_citations(text)):
        for part in re.split(r"\s*,\s*", group):
            if re.search(r"[-–]", part):
                lo, hi = (int(x) for x in re.split(r"\s*[-–]\s*", part))
                if lo <= hi and hi - lo <= 50:  # ignore absurd ranges
                    found.update(range(lo, hi + 1))
            else:
                found.add(int(part))
    return sorted(found)


@dataclass
class CitationReport:
    cited: list[int]  # valid cited source numbers
    invalid: list[int]  # numbers that don't correspond to any source (hallucinated)
    uncited: list[int]  # sources the answer never used

    @property
    def valid(self) -> bool:
        return not self.invalid


def check_citations(text: str, num_sources: int) -> CitationReport:
    nums = extract_citations(text)
    cited = [n for n in nums if 1 <= n <= num_sources]
    invalid = [n for n in nums if not 1 <= n <= num_sources]
    uncited = [n for n in range(1, num_sources + 1) if n not in cited]
    return CitationReport(cited=cited, invalid=invalid, uncited=uncited)
