"""Financial Regulatory Intelligence Assistant - Streamlit UI.

A chat-first interface over the RBI NBFC Master Direction. The underlying
Gemini + FAISS + LangChain RAG pipeline lives in `src/rbi_nbfc_chatbot`.

Secrets: `GOOGLE_API_KEY` is read from `.env` locally, or from Streamlit
secrets (App settings -> Secrets) when deployed. It is never displayed.
"""

from __future__ import annotations

import html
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

# Landing screen: three prominent, broad examples.
LANDING_QUESTIONS = [
    "What is a Non-Banking Financial Company (NBFC)?",
    "What is the minimum Net Owned Fund requirement?",
    "What is the Scale Based Regulatory Framework?",
]
# Sidebar: more detailed regulatory examples.
SIDEBAR_QUESTIONS = [
    "What are the Net Owned Fund requirements for NBFC-ICC and NBFC-P2P?",
    "What glide path applies to existing NBFC-ICCs to reach the Net Owned Fund requirement?",
    "What are the prudential norms for asset classification and provisioning?",
    "What are the KYC requirements for NBFCs?",
]

# Fallback values; the real ones are read from the index build manifest.
_MANIFEST_DEFAULTS = {"pages": 330, "chunks": 858, "dimension": 3072}

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="auto",  # collapsed on phones, open on desktop
)

# Minimal, neutral styling: the chat is the focus. Colours come from
# .streamlit/config.toml (navy accent); this only tunes spacing and type.
st.markdown(
    """
<style>
  .block-container { max-width: 980px; padding-top: 4rem; padding-bottom: 7rem; }
  .app-title { font-size: 1.85rem !important; font-weight: 650; letter-spacing: -0.01em; margin: 0 0 .15rem; line-height: 1.25; }
  .app-subtitle { color: #5b6470; margin: 0 0 .8rem; font-size: 1rem; }
  .facts { display: flex; flex-wrap: wrap; gap: .4rem; margin-bottom: 1.1rem; }
  .fact { background: #F3F5F8; border: 1px solid #E1E5EB; color: #3a4552; border-radius: 999px;
          padding: .15rem .65rem; font-size: .78rem; white-space: nowrap; }

  /* Sidebar */
  [data-testid="stSidebar"] .block-container, [data-testid="stSidebarUserContent"] { padding-top: 1.5rem; }
  [data-testid="stSidebar"] hr { margin: .9rem 0; }
  .side-label { font-size: .72rem; font-weight: 650; letter-spacing: .06em; text-transform: uppercase;
                color: #6b7684; margin: 0 0 .4rem; }
  .status-row { font-size: .88rem; margin: .1rem 0; }
  [data-testid="stSidebar"] .stButton > button { justify-content: flex-start; text-align: left;
        font-size: .84rem; line-height: 1.3; padding: .4rem .65rem; min-height: 0; }
  [data-testid="stSidebar"] .stButton > button p { text-align: left; }

  /* Tables / cards */
  .stMarkdown table { width: 100%; }
  .stMarkdown td:first-child { width: 32%; color: #5b6470; }
  [data-testid="stMetricValue"] { font-size: 1.7rem; }
  [data-testid="stMetricLabel"] p { color: #5b6470; font-size: .8rem; }

  /* Headings inside answers should not dwarf the chat */
  [data-testid="stChatMessage"] h1, [data-testid="stChatMessage"] h2,
  [data-testid="stChatMessage"] h3, [data-testid="stChatMessage"] h4 {
      font-size: 1.05rem; font-weight: 650; margin: .9rem 0 .3rem; padding: 0; }

  /* Phones: keep the landing on one screen (the chat input is pinned at the bottom) */
  @media (max-width: 640px) {
    .st-key-how_it_works { display: none; }
    .block-container { padding-top: 3.5rem; }
    .app-title { font-size: 1.4rem !important; }
    .app-subtitle { font-size: .9rem; margin-bottom: .6rem; }
    .facts { display: none; }
  }

  /* Sources */
  .src-head { font-size: .82rem; color: #5b6470; margin-bottom: .25rem; }
  .src-head b { color: #1B2430; }
  .pagechip { background: #E6EDF5; color: #1F4E79; border-radius: 6px; padding: .05rem .45rem;
              font-weight: 600; font-size: .78rem; }
  .excerpt { font-size: .88rem; line-height: 1.5; color: #2b3542; }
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
    with st.expander(f"Sources  ·  {len(sources)} retrieved excerpts"):
        for i, s in enumerate(sources, 1):
            with st.container(border=True):
                st.markdown(
                    f'<div class="src-head"><b>Source {i}</b> &nbsp; '
                    f'<span class="pagechip">Page {_display_page(s.get("page"))}</span> &nbsp; '
                    f"{html.escape(_clean_source(s.get('source')))}</div>",
                    unsafe_allow_html=True,
                )
                # PDF text has hard line breaks / double spaces: normalise for reading.
                text = " ".join((s.get("content") or "").split())
                snippet = text[:650] + ("..." if len(text) > 650 else "")
                st.markdown(f'<div class="excerpt">{html.escape(snippet)}</div>', unsafe_allow_html=True)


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


def _status(ok: bool, label: str) -> str:
    colour = "#2e7d4f" if ok else "#b3261e"
    return f'<div class="status-row"><span style="color:{colour}">●</span>&nbsp; {label}</div>'


with st.sidebar:
    st.markdown('<div class="side-label">Status</div>', unsafe_allow_html=True)
    st.markdown(_status(bool(GOOGLE_API_KEY), "Gemini API configured" if GOOGLE_API_KEY else "Gemini API key missing"),
                unsafe_allow_html=True)
    st.markdown(_status(index_ready, "FAISS index ready" if index_ready else "FAISS index not found"),
                unsafe_allow_html=True)

    st.divider()
    st.markdown('<div class="side-label">Conversation</div>', unsafe_allow_html=True)
    c_reset, c_export = st.columns(2)
    with c_reset:
        if st.button("Reset", use_container_width=True, icon=":material/restart_alt:", help="Clear the conversation"):
            st.session_state.messages = []
            st.session_state.pending_question = None
            st.rerun()
    with c_export:
        st.download_button(
            "Export",
            data=_format_export(st.session_state.messages),
            file_name=f"rbi_assistant_chat_{datetime.now():%Y%m%d_%H%M%S}.txt",
            mime="text/plain",
            use_container_width=True,
            icon=":material/download:",
            disabled=not st.session_state.messages,
        )

    st.divider()
    st.markdown('<div class="side-label">Retrieval</div>', unsafe_allow_html=True)
    st.slider(
        "Top-K excerpts",
        min_value=1,
        max_value=8,
        key="top_k",
        help="How many document chunks are retrieved for each question.",
    )
    st.toggle("Show source excerpts", key="show_sources")

    st.divider()
    st.markdown('<div class="side-label">Sample questions</div>', unsafe_allow_html=True)
    for i, q in enumerate(SIDEBAR_QUESTIONS):
        if st.button(q, use_container_width=True, key=f"side_q{i}"):
            st.session_state.pending_question = q


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
st.markdown(f'<div class="app-title">{APP_TITLE}</div>', unsafe_allow_html=True)
st.markdown(f'<div class="app-subtitle">{APP_SUBTITLE}</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="facts">'
    f'<span class="fact">{manifest["pages"]} PDF pages</span>'
    f'<span class="fact">{manifest["chunks"]} indexed chunks</span>'
    f'<span class="fact">{manifest["dimension"]}-d embeddings</span>'
    '<span class="fact">FAISS</span><span class="fact">Gemini</span><span class="fact">LangChain</span>'
    "</div>",
    unsafe_allow_html=True,
)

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

USER_AVATAR = ":material/person:"
ASSISTANT_AVATAR = ":material/account_balance:"

with tab_chat:
    if not st.session_state.messages:
        with st.container(border=True, key="how_it_works"):
            st.markdown("**How it works**")
            h1, h2, h3 = st.columns(3)
            h1.markdown("**1 · Retrieve**  \nYour question is embedded and matched against the RBI Master Direction in FAISS.")
            h2.markdown("**2 · Ground**  \nThe top excerpts are given to Gemini, which answers only from that context.")
            h3.markdown("**3 · Cite**  \nEvery answer lists the source excerpts and page numbers so you can verify it.")
        st.markdown('<div class="side-label" style="margin-top:1rem">Try asking</div>', unsafe_allow_html=True)
        cols = st.columns(3)
        for i, q in enumerate(LANDING_QUESTIONS):
            if cols[i].button(q, use_container_width=True, key=f"main_q{i}"):
                st.session_state.pending_question = q
                st.rerun()
    for m in st.session_state.messages:
        with st.chat_message(m["role"], avatar=USER_AVATAR if m["role"] == "user" else ASSISTANT_AVATAR):
            st.markdown(m["content"])
            if m["role"] == "assistant" and st.session_state.show_sources and m.get("sources"):
                _render_sources(m["sources"])

    st.caption(
        "Informational only. Verify against the official RBI text before relying on an answer; "
        "this is not legal or compliance advice."
    )

with tab_about:
    st.markdown("##### About")
    st.write(
        "A Retrieval-Augmented Generation (RAG) assistant for RBI NBFC regulations. Each question is "
        "embedded, the most similar passages are retrieved from a FAISS index of the RBI Master "
        "Direction, and Gemini drafts an answer using only that retrieved context."
    )
    st.markdown("##### System")
    c1, c2, c3, c4 = st.columns(4)
    for col, label, value in (
        (c1, "PDF pages", manifest["pages"]),
        (c2, "Indexed chunks", manifest["chunks"]),
        (c3, "Embedding dimensions", manifest["dimension"]),
        (c4, "Top-K (default)", RETRIEVAL_K),
    ):
        with col, st.container(border=True):
            st.metric(label, f"{value}")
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
    st.info(
        "Evaluation status: formal RAG evaluation (context precision/recall, faithfulness, "
        "answer correctness) has not yet been run, so no accuracy figures are reported.",
        icon=":material/info:",
    )

# Chat input stays pinned at the bottom of the page.
typed = st.chat_input("Ask about NBFC regulations...")
question = st.session_state.pending_question or typed
st.session_state.pending_question = None

if question and question.strip():
    with st.spinner("Searching the RBI Master Direction..."):
        _answer(chain, question.strip())
    st.rerun()
