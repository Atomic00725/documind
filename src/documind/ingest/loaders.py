"""Turn files (PDF, Markdown, HTML, text) into Documents made of heading-aware Sections."""

from __future__ import annotations

import hashlib
import io
import re
from collections.abc import Iterator
from pathlib import Path

from bs4 import BeautifulSoup
from markdown_it import MarkdownIt
from pypdf import PdfReader

from documind.models import Document, Section

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".markdown", ".html", ".htm", ".txt"}

_md = MarkdownIt("commonmark")


def _doc_id(source: str, data: bytes) -> str:
    return hashlib.sha1(source.encode() + b"\0" + data).hexdigest()[:16]


def _clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_markdown(text: str) -> list[Section]:
    """Split Markdown on headings; each section remembers its heading breadcrumb."""
    lines = text.splitlines()
    tokens = _md.parse(text)
    # (line_index, level, title) for every heading, using markdown-it so code blocks are skipped
    headings: list[tuple[int, int, str]] = []
    for i, tok in enumerate(tokens):
        if tok.type == "heading_open" and tok.map:
            level = int(tok.tag[1])
            title = tokens[i + 1].content.strip()
            headings.append((tok.map[0], level, title))

    sections: list[Section] = []
    stack: list[tuple[int, str]] = []  # (level, title)
    boundaries = [h[0] for h in headings] + [len(lines)]

    preamble = _clean("\n".join(lines[: boundaries[0]]))
    if preamble:
        sections.append(Section(text=preamble))

    for (start, level, title), end in zip(headings, boundaries[1:], strict=True):
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        body = _clean("\n".join(lines[start + 1 : end]))
        if body:
            sections.append(Section(text=body, heading=" > ".join(t for _, t in stack)))
    return sections


def parse_html(html: str) -> tuple[str | None, list[Section]]:
    """Convert HTML to Markdown-ish text (headings become #) and reuse the Markdown splitter."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "svg"]):
        tag.decompose()
    title = soup.title.get_text(strip=True) if soup.title else None
    for level in range(1, 7):
        for h in soup.find_all(f"h{level}"):
            h.replace_with(f"\n\n{'#' * level} {h.get_text(' ', strip=True)}\n\n")
    body = soup.body or soup
    text = body.get_text("\n")
    return title, parse_markdown(text)


def parse_pdf(data: bytes) -> list[Section]:
    reader = PdfReader(io.BytesIO(data))
    sections = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = _clean(page.extract_text() or "")
        if text:
            sections.append(Section(text=text, page=page_no))
    return sections


def load_bytes(data: bytes, filename: str) -> Document:
    """Parse an in-memory file (used by the API and the Streamlit uploader)."""
    ext = Path(filename).suffix.lower()
    title: str | None = None
    if ext == ".pdf":
        sections = parse_pdf(data)
    elif ext in {".md", ".markdown"}:
        sections = parse_markdown(data.decode("utf-8", errors="replace"))
    elif ext in {".html", ".htm"}:
        title, sections = parse_html(data.decode("utf-8", errors="replace"))
    elif ext == ".txt":
        text = _clean(data.decode("utf-8", errors="replace"))
        sections = [Section(text=text)] if text else []
    else:
        raise ValueError(
            f"Unsupported file type {ext!r}; supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    return Document(
        doc_id=_doc_id(filename, data),
        source=Path(filename).name,
        title=title or Path(filename).stem.replace("_", " ").replace("-", " "),
        sections=sections,
    )


def iter_files(path: Path) -> Iterator[Path]:
    if path.is_file():
        yield path
        return
    for p in sorted(path.rglob("*")):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield p


def load_path(path: str | Path) -> list[Document]:
    """Load a file or every supported file under a directory."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    return [load_bytes(p.read_bytes(), p.name) for p in iter_files(path)]
