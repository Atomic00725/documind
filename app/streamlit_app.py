"""Streamlit chat UI: upload documents, ask questions, inspect cited sources."""

from __future__ import annotations

import re
from pathlib import Path

import streamlit as st

from documind.engine import DocuMind
from documind.ingest import SUPPORTED_EXTENSIONS

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
MODES = {
    "Hybrid + rerank (best)": "hybrid_rerank",
    "Hybrid (BM25 + dense)": "hybrid",
    "Dense only": "dense",
    "BM25 only": "bm25",
}

st.set_page_config(page_title="DocuMind", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Loading embedding and reranker models…")
def get_engine() -> DocuMind:
    return DocuMind()


def bold_citations(text: str) -> str:
    return re.sub(r"\[(\d+)\]", r"**[\1]**", text)


def render_sources(answer: dict) -> None:
    sources = answer["sources"]
    if not sources:
        return
    cited = set(answer["cited"])
    if answer["invalid_citations"]:
        st.warning(f"Answer cites sources that don't exist: {answer['invalid_citations']}")
    elif cited:
        st.caption(f"✅ {len(cited)} citation(s), all verified against retrieved sources")
    with st.expander(f"📎 {len(sources)} sources · {answer['model']}", expanded=False):
        for i, s in enumerate(sources, start=1):
            badges = []
            if s.get("dense_rank"):
                badges.append(f"dense #{s['dense_rank']}")
            if s.get("bm25_rank"):
                badges.append(f"BM25 #{s['bm25_rank']}")
            if s.get("rerank_score") is not None:
                badges.append(f"rerank {s['rerank_score']:.2f}")
            tag = "🟢 cited" if i in cited else "⚪ not cited"
            st.markdown(f"**[{i}] {s['location']}** · {tag}")
            st.caption("  ·  ".join(badges))
            st.text(s["chunk"]["text"][:1200])
        lat = answer.get("latency_ms", {})
        if lat:
            st.caption(
                f"retrieval {lat.get('retrieve_total', 0):.0f} ms · "
                f"first token {lat.get('llm_first_token', 0):.0f} ms · "
                f"total {lat.get('total', 0):.0f} ms"
            )


dm = get_engine()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("📚 DocuMind")
    st.caption("Hybrid search · cross-encoder reranking · verified citations")

    uploads = st.file_uploader(
        "Add documents",
        type=[e.lstrip(".") for e in sorted(SUPPORTED_EXTENSIONS)],
        accept_multiple_files=True,
    )
    if uploads and st.button("Index uploaded files", type="primary", width="stretch"):
        with st.spinner("Parsing, chunking and embedding…"):
            for f in uploads:
                stats = dm.ingest_bytes(f.getvalue(), f.name)
                st.success(f"{f.name}: +{stats.chunks_added} chunks")

    if EXAMPLES_DIR.exists() and st.button("Load example documents", width="stretch"):
        with st.spinner("Indexing examples…"):
            stats = dm.ingest_path(EXAMPLES_DIR)
        st.success(f"{stats.documents} example docs, +{stats.chunks_added} chunks")

    st.divider()
    mode_label = st.selectbox("Retrieval", list(MODES))
    top_k = st.slider("Sources per answer", 1, 10, dm.settings.top_k)

    info = dm.stats()
    c1, c2 = st.columns(2)
    c1.metric("Documents", info["documents"])
    c2.metric("Chunks", info["chunks"])
    if info["sources"]:
        with st.expander("Indexed files"):
            for name, n in sorted(info["sources"].items()):
                st.write(f"• {name} ({n} chunks)")
    st.caption(f"LLM: `{info['llm_provider']}` / `{info['llm_model']}`")

    if st.button("🗑️ Clear index", width="stretch"):
        dm.reset()
        st.session_state.messages = []
        st.rerun()

# ------------------------------------------------------------------ chat
st.header("Ask your documents")
if "messages" not in st.session_state:
    st.session_state.messages = []

if not info["chunks"]:
    st.info("Upload documents (or load the examples) in the sidebar to get started.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(
            bold_citations(msg["content"]) if msg["role"] == "assistant" else msg["content"]
        )
        if msg.get("answer"):
            render_sources(msg["answer"])

if question := st.chat_input("Ask a question about your documents…"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        final: dict = {}

        def token_stream():
            for ev in dm.stream(question, top_k, MODES[mode_label]):
                if ev.kind == "token":
                    yield ev.data
                elif ev.kind == "done":
                    final["answer"] = ev.data.to_dict()

        try:
            st.write_stream(token_stream())
        except Exception as e:  # missing key, rate limit, network…
            st.error(f"Generation failed: {e}")
        if "answer" in final:
            render_sources(final["answer"])
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": final["answer"]["answer"],
                    "answer": final["answer"],
                }
            )
