"""Financial Regulatory Intelligence Assistant - Streamlit UI.

A chat-first interface over the RBI NBFC Master Direction. The underlying
Gemini + FAISS + LangChain RAG pipeline lives in `src/rbi_nbfc_chatbot`.

Secrets: `GOOGLE_API_KEY` is read from `.env` locally, or from Streamlit
secrets (App settings -> Secrets) when deployed. It is never displayed.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

# Make `src` importable when launched via `streamlit run streamlit_app.py`.
sys.path.insert(0, str(Path(__file__).parent))

from src.rbi_nbfc_chatbot.chains import build_rag_chain  # noqa: E402
from src.rbi_nbfc_chatbot.config import (  # noqa: E402
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    GEMINI_MODEL,
    GOOGLE_API_KEY,
    GOOGLE_EMBEDDING_MODEL,
    PDF_PATH,
    RETRIEVAL_K,
    TEMPERATURE,
    VECTOR_STORE_PATH,
)

APP_TITLE = "Financial Regulatory Intelligence Assistant"
APP_SUBTITLE = "Ask questions about RBI regulations for Non-Banking Financial Companies (NBFCs), answered from the RBI Master Direction."

SAMPLE_QUESTIONS = [
    "What is a Non-Banking Financial Company (NBFC)?",
    "Can NBFCs accept demand deposits?",
    "What is the minimum Net Owned Fund requirement?",
    "What are the differences between banks and NBFCs?",
    "What is the Scale Based Regulatory Framework?",
]

# Fallback values; the real ones are read from the index build manifest.
_MANIFEST_DEFAULTS = {"pages": 330, "chunks": 858, "dimension": 3072}

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimal, neutral styling: the chat is the focus.
st.markdown(
    """
<style>
  .block-container { max-width: 1100px; padding-top: 2rem; }
  .app-title { font-size: 1.9rem; font-weight: 650; margin: 0; }
  .app-subtitle { color: #5b6470; margin: 0.25rem 0 1rem; }
  .source-meta { color: #5b6470; font-size: 0.85rem; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _load_manifest() -> Dict[str, Any]:
    """Index facts from build_manifest.json (falls back to known values)."""
    info = dict(_MANIFEST_DEFAULTS)
    try:
        path = Path(VECTOR_STORE_PATH) / "build_manifest.json"
        info.update({k: v for k, v in json.loads(path.read_text()).items() if k in info})
    except Exception:
        pass
    return info


@st.cache_resource(show_spinner="Loading the vector index...")
def _get_chain(model_name: str, k: int):
    return build_rag_chain(model_name=model_name, temperature=TEMPERATURE, k=k)


def _init_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pending_question", None)
    st.session_state.setdefault("top_k", int(RETRIEVAL_K))
    st.session_state.setdefault("show_sources", True)


def _clean_source(raw: Any) -> str:
    """File name only: never show absolute paths from the index metadata."""
    return str(raw or "Unknown").replace("\\", "/").rsplit("/", 1)[-1]


def _display_page(page: Any) -> str:
    """The index stores 0-based PDF page numbers; show 1-based ones."""
    try:
        return str(int(page) + 1)
    except (TypeError, ValueError):
        return "Unknown"


def _format_export(messages: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for m in messages:
        who = "You" if m.get("role") == "user" else "Assistant"
        lines.append(f"[{m.get('timestamp', '')}] {who}:\n{(m.get('content') or '').strip()}\n")
    return "\n".join(lines).strip() + "\n"


def _render_sources(sources: List[Dict[str, Any]]) -> None:
    with st.expander(f"Sources ({len(sources)} excerpts)"):
        for i, s in enumerate(sources, 1):
            st.markdown(
                f"**Source {i}** &nbsp;·&nbsp; page {_display_page(s.get('page'))} "
                f"&nbsp;·&nbsp; {_clean_source(s.get('source'))}"
            )
            text = (s.get("content") or "").strip()
            st.text(text[:700] + ("..." if len(text) > 700 else ""))
            if i < len(sources):
                st.divider()


def _friendly_error(exc: Exception) -> str:
    msg = str(exc).lower()
    if "429" in msg or "quota" in msg or "resource_exhausted" in msg or "rate" in msg:
        return "The Gemini API rate limit or quota was reached. Please wait a minute and try again."
    if "api key" in msg or "api_key" in msg or "permission" in msg or "401" in msg or "403" in msg:
        return "The Gemini API rejected the request. Check that GOOGLE_API_KEY is valid."
    return "Something went wrong while generating the answer. Please try again."


def _answer(chain, question: str) -> None:
    now = datetime.now().isoformat(timespec="seconds")
    st.session_state.messages.append({"role": "user", "content": question, "timestamp": now})
    try:
        response = chain.ask_question(question, return_sources=True)
        message = {
            "role": "assistant",
            "content": response.get("answer", ""),
            "sources": response.get("sources", []),
        }
    except Exception as exc:  # never surface raw provider errors (may echo request details)
        message = {"role": "assistant", "content": _friendly_error(exc), "sources": []}
    message["timestamp"] = datetime.now().isoformat(timespec="seconds")
    st.session_state.messages.append(message)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
_init_state()
manifest = _load_manifest()
index_ready = (Path(VECTOR_STORE_PATH) / "index.faiss").exists()

with st.sidebar:
    st.header("Assistant")

    st.markdown("**Status**")
    st.markdown(("🟢" if GOOGLE_API_KEY else "🔴") + " Gemini API key " + ("configured" if GOOGLE_API_KEY else "missing"))
    st.markdown(("🟢" if index_ready else "🔴") + f" Vector index {'loaded' if index_ready else 'not found'}")

    st.divider()
    st.markdown("**Retrieval settings**")
    st.slider(
        "Top-K excerpts",
        min_value=1,
        max_value=8,
        key="top_k",
        help="How many document chunks are retrieved for each question.",
    )
    st.toggle("Show source excerpts", key="show_sources")

    st.divider()
    st.markdown("**Sample questions**")
    for q in SAMPLE_QUESTIONS:
        if st.button(q, use_container_width=True):
            st.session_state.pending_question = q

    st.divider()
    if st.button("Reset conversation", use_container_width=True, type="primary"):
        st.session_state.messages = []
        st.session_state.pending_question = None
        st.rerun()
    if st.session_state.messages:
        st.download_button(
            "Export conversation",
            data=_format_export(st.session_state.messages),
            file_name=f"rbi_assistant_chat_{datetime.now():%Y%m%d_%H%M%S}.txt",
            mime="text/plain",
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
st.markdown(f'<p class="app-title">{APP_TITLE}</p>', unsafe_allow_html=True)
st.markdown(f'<p class="app-subtitle">{APP_SUBTITLE}</p>', unsafe_allow_html=True)

if not GOOGLE_API_KEY:
    st.error(
        "GOOGLE_API_KEY is not configured. Add it to a local `.env` file, "
        "or to Streamlit secrets (App settings -> Secrets) when deployed."
    )
    st.stop()

try:
    chain = _get_chain(GEMINI_MODEL, int(st.session_state.top_k))
except Exception:
    st.error(
        "The assistant could not be initialised. Check that the FAISS index exists in "
        "`data/vector_store/index.faiss/` and that your API key is valid."
    )
    st.stop()

tab_chat, tab_about = st.tabs(["Chat", "About / System"])

with tab_chat:
    if not st.session_state.messages:
        st.info(
            "Ask a question about NBFC regulations, or pick a sample question from the sidebar. "
            "Answers are grounded in retrieved excerpts from the RBI Master Direction."
        )
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant" and st.session_state.show_sources and m.get("sources"):
                _render_sources(m["sources"])

    st.caption(
        "Informational only. Verify against the official RBI text before relying on an answer; "
        "this is not legal or compliance advice."
    )

with tab_about:
    st.subheader("About")
    st.write(
        "A Retrieval-Augmented Generation (RAG) assistant that answers questions about "
        "RBI NBFC regulations. Each question is embedded, the most similar passages are "
        "retrieved from a FAISS index of the RBI Master Direction, and Gemini drafts an "
        "answer using only that retrieved context."
    )
    st.subheader("System")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("PDF pages", f"{manifest['pages']}")
    c2.metric("Indexed chunks", f"{manifest['chunks']}")
    c3.metric("Embedding dimensions", f"{manifest['dimension']}")
    c4.metric("Top-K (default)", f"{RETRIEVAL_K}")
    st.markdown(
        f"""
| Component | Detail |
|---|---|
| Knowledge source | RBI NBFC Master Direction (`{PDF_PATH.name}`) |
| Chunking | {CHUNK_SIZE} characters, {CHUNK_OVERLAP} overlap |
| Embeddings | `{GOOGLE_EMBEDDING_MODEL}` |
| Vector store | FAISS (L2 distance) |
| Generation | Google Gemini (`{GEMINI_MODEL}`) |
| Orchestration | LangChain |
| Frontend | Streamlit |
"""
    )
    st.caption(
        "Formal RAG evaluation (context precision/recall, faithfulness, answer correctness) "
        "has not yet been run, so no accuracy figures are reported."
    )

# Chat input stays pinned at the bottom of the page.
typed = st.chat_input("Ask about NBFC regulations...")
question = st.session_state.pending_question or typed
st.session_state.pending_question = None

if question and question.strip():
    with st.spinner("Searching the RBI Master Direction..."):
        _answer(chain, question.strip())
    st.rerun()
