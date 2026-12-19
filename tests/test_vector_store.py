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
