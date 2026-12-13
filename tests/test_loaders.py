import pytest

from documind.ingest.loaders import load_bytes, load_path, parse_html, parse_markdown


def make_pdf(pages: list[str]) -> bytes:
    """Build a minimal valid PDF with one line of text per page (no extra dependencies)."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>"]
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(len(pages)))
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>")
    font_id = 3 + 2 * len(pages)
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {4 + 2 * i} 0 R >>"
        )
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    objs.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = b"%PDF-1.4\n"
    offsets = []
    for n, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return out


def test_markdown_heading_breadcrumbs():
    md = (
        "intro text\n\n# Guide\n\nwelcome\n\n## Install\n\nrun pip\n\n"
        "### Docker\n\nuse compose\n\n## Usage\n\ncall it\n"
    )
    secs = parse_markdown(md)
    assert [(s.heading, s.text) for s in secs] == [
        (None, "intro text"),
        ("Guide", "welcome"),
        ("Guide > Install", "run pip"),
        ("Guide > Install > Docker", "use compose"),
        ("Guide > Usage", "call it"),
    ]


def test_markdown_hash_in_code_block_is_not_a_heading():
    md = "# Title\n\n```bash\n# just a comment\necho hi\n```\n"
    secs = parse_markdown(md)
    assert len(secs) == 1
    assert "# just a comment" in secs[0].text


def test_html_drops_boilerplate_and_keeps_headings():
    html = """<html><head><title>T</title><script>var x=1</script></head><body>
    <nav>menu</nav><h1>API</h1><p>Intro para.</p><h2>Auth</h2><p>Use tokens.</p>
    <footer>copyright</footer></body></html>"""
    title, secs = parse_html(html)
    assert title == "T"
    assert ("API > Auth", "Use tokens.") in [(s.heading, s.text) for s in secs]
    joined = " ".join(s.text for s in secs)
    assert "menu" not in joined and "var x" not in joined and "copyright" not in joined


def test_pdf_pages_become_sections_with_page_numbers():
    doc = load_bytes(make_pdf(["Hello page one", "Second page text"]), "report.pdf")
    assert [(s.page, s.text) for s in doc.sections] == [
        (1, "Hello page one"),
        (2, "Second page text"),
    ]
    assert doc.source == "report.pdf"


def test_doc_id_is_content_addressed():
    a = load_bytes(b"same", "a.txt")
    b = load_bytes(b"same", "a.txt")
    c = load_bytes(b"different", "a.txt")
    assert a.doc_id == b.doc_id != c.doc_id


def test_unsupported_extension():
    with pytest.raises(ValueError):
        load_bytes(b"x", "image.png")


def test_load_path_reads_supported_files(tmp_path):
    (tmp_path / "a.md").write_text("# A\n\nalpha")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("beta")
    (tmp_path / "skip.png").write_bytes(b"\x89PNG")
    docs = load_path(tmp_path)
    assert sorted(d.source for d in docs) == ["a.md", "b.txt"]
