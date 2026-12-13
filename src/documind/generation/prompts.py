"""Grounded-answer prompt: numbered sources in, cited answer out."""

from __future__ import annotations

from documind.models import ScoredChunk

NO_CONTEXT_ANSWER = (
    "I couldn't find anything relevant in the indexed documents. "
    "Try rephrasing the question or ingesting more documents."
)

SYSTEM_PROMPT = """\
You are DocuMind, a question-answering assistant that answers strictly from the numbered \
sources provided by the user.

Rules:
- Use only facts stated in the sources. Do not use outside knowledge.
- After every sentence that uses a source, cite it with its number in plain ASCII square \
brackets, e.g. [2] or [1][3]. Only cite numbers that appear in the sources list.
- If the sources do not contain the answer, say "The provided documents don't contain \
enough information to answer this." and briefly say what they do cover. Do not guess.
- If sources disagree, say so and cite both sides.
- Be concise: a direct answer first, then supporting detail. Use short paragraphs or bullets.
"""


def format_sources(hits: list[ScoredChunk]) -> str:
    blocks = []
    for i, hit in enumerate(hits, start=1):
        blocks.append(f"[{i}] ({hit.chunk.location})\n{hit.chunk.text}")
    return "\n\n".join(blocks)


def build_messages(question: str, hits: list[ScoredChunk]) -> list[dict[str, str]]:
    user = (
        f"Sources:\n\n{format_sources(hits)}\n\n"
        f"---\nQuestion: {question}\n\n"
        "Answer using only the sources above, with [n] citations."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
