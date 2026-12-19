"""Configuration module for RBI NBFC Chatbot."""

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ---------------------------------------------------------------------------
# Provider
# ---------------------------------------------------------------------------
# The bundled FAISS index was built with Gemini `models/gemini-embedding-001`
# (3072 dimensions). If you change the embedding model, rebuild the index with
# scripts/rebuild_vectorstore.py (or the quota-aware
# scripts/rebuild_vectorstore_paced.py).

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
VECTOR_STORE_DIR = DATA_DIR / "vector_store"

# Ensure directories exist
DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

# PDF file path
PDF_PATH = DOCUMENTS_DIR / "rbi_nbfc_master_direction.pdf"

# FAISS index path
FAISS_INDEX_PATH = VECTOR_STORE_DIR / "index.faiss"

def get_setting(name: str, default: Optional[str] = None) -> Optional[str]:
    """Resolve a setting from the environment / .env, then Streamlit secrets.

    Locally the value comes from `.env` (loaded above) or the process
    environment. On Streamlit Community Cloud it comes from
    `st.secrets` (App settings -> Secrets). Nothing is ever hardcoded.
    """
    value = os.getenv(name)
    if value:
        return value
    try:
        import streamlit as st

        secret = st.secrets.get(name)
        if secret:
            return str(secret)
    except Exception:
        # No secrets file / not running under Streamlit: fall through.
        pass
    return default


# API Keys
GOOGLE_API_KEY = get_setting("GOOGLE_API_KEY")
LANGSMITH_API_KEY = get_setting("LANGSMITH_API_KEY")

# Model configuration
GEMINI_MODEL = get_setting("GEMINI_MODEL", "gemini-3.5-flash-lite")
GOOGLE_EMBEDDING_MODEL = get_setting("GOOGLE_EMBEDDING_MODEL", "models/gemini-embedding-001")
EXPECTED_EMBEDDING_DIMENSION = 3072

# Shared
TEMPERATURE = float(get_setting("TEMPERATURE", "0.1"))

# Backwards-compatible alias used across the codebase/tests.
EMBEDDING_MODEL = GOOGLE_EMBEDDING_MODEL

# Retriever configuration
RETRIEVAL_K = int(get_setting("RETRIEVAL_K", "4"))

# Path strings (for compatibility)
VECTOR_STORE_PATH = str(FAISS_INDEX_PATH)

# Chunking configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# API configuration
API_HOST = "0.0.0.0"
API_PORT = 8000

# LangSmith configuration
LANGSMITH_PROJECT_NAME = "rbi-nbfc-chatbot"
