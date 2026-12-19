"""Offline checks for the committed FAISS index and config (no API calls)."""

import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import faiss

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

INDEX_DIR = ROOT / "data" / "vector_store" / "index.faiss"


def test_faiss_index_shape():
    index = faiss.read_index(str(INDEX_DIR / "index.faiss"))
    assert index.ntotal == 858
    assert index.d == 3072
    assert index.metric_type == faiss.METRIC_L2


def test_docstore_matches_index():
    with open(INDEX_DIR / "index.pkl", "rb") as fh:
        docstore, ids = pickle.load(fh)
    assert len(ids) == 858
    pages = {d.metadata["page"] for d in docstore._dict.values()}
    assert min(pages) >= 0 and max(pages) <= 329


def test_manifest_consistent():
    manifest = json.loads((INDEX_DIR / "build_manifest.json").read_text())
    assert manifest["model"] == "models/gemini-embedding-001"
    assert (manifest["pages"], manifest["chunks"], manifest["dimension"]) == (330, 858, 3072)


def test_get_setting_falls_back_to_streamlit_secrets(monkeypatch):
    import streamlit as st

    from src.rbi_nbfc_chatbot.config import get_setting

    monkeypatch.delenv("UNIT_TEST_SECRET", raising=False)
    monkeypatch.setattr(st, "secrets", {"UNIT_TEST_SECRET": "from-secrets"}, raising=False)
    assert get_setting("UNIT_TEST_SECRET") == "from-secrets"

    monkeypatch.setenv("UNIT_TEST_SECRET", "from-env")
    assert get_setting("UNIT_TEST_SECRET") == "from-env"

    monkeypatch.delenv("UNIT_TEST_SECRET")
    monkeypatch.setattr(st, "secrets", SimpleNamespace(get=lambda k: (_ for _ in ()).throw(FileNotFoundError())))
    assert get_setting("UNIT_TEST_SECRET", "dflt") == "dflt"


# --- google_chat_compat: multipart Gemini responses -------------------------
def test_join_single_part_unchanged():
    from src.rbi_nbfc_chatbot.chains.google_chat_compat import join_content_parts

    assert join_content_parts("plain answer") == "plain answer"
    assert join_content_parts("") == ""
    assert join_content_parts(["only part"]) == "only part"


def test_join_multipart_preserves_order():
    from src.rbi_nbfc_chatbot.chains.google_chat_compat import join_content_parts

    assert join_content_parts(["one ", "two ", "three"]) == "one two three"
    assert join_content_parts(["a", {"type": "text", "text": "b"}, "c"]) == "abc"


def test_join_reconstructs_markdown_split_across_parts():
    from src.rbi_nbfc_chatbot.chains.google_chat_compat import join_content_parts

    parts = ["Based on **Paragraph 6.1**:\n\n* **\u20b9", "10 crore** for:\n  * NBFC-ICC\n\n* **\u20b92 cr", "ore** for P2P"]
    assert join_content_parts(parts) == (
        "Based on **Paragraph 6.1**:\n\n* **\u20b910 crore** for:\n  * NBFC-ICC\n\n* **\u20b92 crore** for P2P"
    )


def test_join_ignores_empty_and_non_text_parts():
    from src.rbi_nbfc_chatbot.chains.google_chat_compat import join_content_parts

    parts = ["start ", "", None, {"type": "image_url", "image_url": "x"}, {"text": ""}, 7, "end"]
    assert join_content_parts(parts) == "start end"
    assert join_content_parts([]) == ""
    assert join_content_parts([None, {}]) == ""


def test_generate_joins_parts_end_to_end(monkeypatch):
    """GeminiChatModel._generate must expose one complete string (no network)."""
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langchain_google_genai import ChatGoogleGenerativeAI

    from src.rbi_nbfc_chatbot.chains.google_chat_compat import GeminiChatModel

    def fake_generate(self, *args, **kwargs):
        msg = AIMessage(content=["NOF is **\u20b9", "10 crore**", ""])
        return ChatResult(generations=[ChatGeneration(message=msg)])

    monkeypatch.setattr(ChatGoogleGenerativeAI, "_generate", fake_generate)
    model = GeminiChatModel(model="gemini-test", google_api_key="not-a-real-key")
    result = model._generate([])
    gen = result.generations[0]
    assert gen.message.content == "NOF is **\u20b910 crore**"
    assert gen.text == "NOF is **\u20b910 crore**"
