# Financial Regulatory Intelligence Assistant using RAG

A Retrieval-Augmented Generation (RAG) assistant that answers questions about **RBI regulations for Non-Banking Financial Companies (NBFCs)**. It retrieves the most relevant passages from the RBI Master Direction using FAISS vector search and uses Google Gemini to draft an answer grounded in those passages, with source excerpts and page numbers shown next to every answer.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://rbi-nbfc-regulatory-assistant.streamlit.app/)
![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![Stack](https://img.shields.io/badge/stack-LangChain%20%7C%20FAISS%20%7C%20Gemini%20%7C%20Streamlit-informational.svg)

---

## Live Demo

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://rbi-nbfc-regulatory-assistant.streamlit.app/)

**[Open the deployed RBI NBFC Regulatory Assistant](https://rbi-nbfc-regulatory-assistant.streamlit.app/)**

| | |
|---|---|
| Deployment | Streamlit Community Cloud |
| Production branch | `main` |
| Entry point | `streamlit_app.py` |
| Knowledge source | RBI NBFC Master Direction |
| Indexed content | 330 PDF pages, 858 chunks |
| Embeddings | 3,072-dimensional (`gemini-embedding-001`) |
| Retrieval | Top-K = 4 (adjustable in the sidebar) |

The API key is stored only in Streamlit Secrets and is never part of this repository. Apps on the free Community Cloud tier go to sleep when idle, so the first load after a quiet period can take a moment.

---

## Overview

| Item | Value |
|---|---|
| Knowledge source | RBI NBFC Master Direction (PDF, **330 pages**) |
| Chunking | **1000** characters, **200** overlap |
| Indexed chunks | **858** |
| Embedding model | `models/gemini-embedding-001` (**3072**-dimensional) |
| Vector store | FAISS (`IndexFlatL2`, 858 vectors x 3072 dims) |
| Retrieval | Top-K = **4** (configurable in the UI) |
| Generation | Google Gemini via LangChain |
| Frontend | Streamlit |

## Problem statement

NBFC regulation is spread across long, dense documents. The RBI Master Direction alone runs to 330 pages, and answering a simple compliance question (for example, "what is the minimum Net Owned Fund requirement?") means searching, cross-referencing and quoting exact paragraphs. Keyword search misses paraphrases, and unaided LLMs can answer confidently but incorrectly about regulation.

## Why RAG

- **Grounding**: the model answers from retrieved regulatory text instead of from memory.
- **Traceability**: every answer is shown with its source excerpts and page numbers, so a reader can verify the wording.
- **Updatability**: when the document changes, you re-index the PDF; no model retraining is needed.
- **Cost and size**: only a handful of relevant chunks are sent to the LLM, not the full 330 pages.

## RAG Architecture

[![RAG architecture: online question-answering flow and offline document ingestion](docs/rag_architecture_preview.png)](docs/rag_architecture_preview.png)

*Click the image for full size. It is rendered from the interactive page below.*

### Interactive Architecture

[View the full interactive RAG architecture](docs/rag_architecture.html) (five tabs: end-to-end flow, document ingestion, query-time retrieval, component map, deployment and evaluation).
GitHub shows `.html` files as source, so to see it rendered either [open it through htmlpreview](https://htmlpreview.github.io/?https://github.com/Prudhvisunku14/Financial-Regulatory-Intelligence-Assistant-using-RAG/blob/main/docs/rag_architecture.html) or download the file and open it in a browser.

[Launch the deployed application](https://rbi-nbfc-regulatory-assistant.streamlit.app/)

### Pipeline at a glance

RBI PDF → 330 pages → 858 chunks → Gemini embeddings (3072-d) → FAISS → query embedding → L2 Top-4 retrieval → grounded LangChain prompt → Gemini → answer + source excerpts

FAISS uses **L2 (squared Euclidean) distance** in the current implementation: a lower distance means a closer chunk. The index is built once offline; a question only creates one new query embedding and searches the existing index.

<details>
<summary>Text version of the diagram (Mermaid)</summary>

```mermaid
flowchart LR
    subgraph Offline["Offline: indexing"]
        PDF["RBI Master Direction PDF (330 pages)"] --> Split["Split: 1000 chars / 200 overlap"]
        Split --> Embed1["Gemini embeddings (gemini-embedding-001, 3072-d)"]
        Embed1 --> FAISS[("FAISS index (858 vectors)")]
    end
    subgraph Online["Online: question answering"]
        User(["User"]) --> UI["Streamlit UI"]
        UI --> Embed2["Embed question"]
        Embed2 --> Search["FAISS search, Top-K = 4"]
        FAISS --> Search
        Search --> Prompt["Prompt: context + question"]
        Prompt --> LLM["Google Gemini"]
        LLM --> UI
        Search -. "excerpts + page numbers" .-> UI
    end
```

</details>

## RAG pipeline

1. **Load** the PDF page by page (`PyPDFLoader`), keeping page metadata.
2. **Split** pages into overlapping chunks with `RecursiveCharacterTextSplitter` (1000 / 200).
3. **Embed** every chunk with `gemini-embedding-001` (task type `RETRIEVAL_DOCUMENT`).
4. **Index** the vectors in FAISS and persist the index plus the LangChain docstore to `data/vector_store/index.faiss/`.
5. **At question time**: embed the question, retrieve the Top-K nearest chunks, build a prompt with those chunks as context, and call Gemini.
6. **Return** the answer together with the retrieved chunks (text, page, source file).

## Dataset / knowledge source

The single knowledge source is the RBI NBFC Master Direction, stored at `data/documents/rbi_nbfc_master_direction.pdf` (330 pages). The assistant answers only from this document; it has no access to later circulars, amendments or other RBI publications.

## Preprocessing

- Page-level PDF text extraction with `pypdf` via LangChain's loader.
- `RecursiveCharacterTextSplitter` with `chunk_size=1000` and `chunk_overlap=200`, which prefers paragraph, then line, then sentence boundaries.
- Result: **858 chunks**, each carrying `page` (0-based in the index; the UI shows 1-based pages) and `source` metadata.

## Embeddings

`models/gemini-embedding-001` returns **3072-dimensional** vectors. The index build manifest (`data/vector_store/index.faiss/build_manifest.json`) records the model, task type, dimension, page count, chunk count and a fingerprint of the chunk texts. The code refuses to load an index whose dimension differs from the configured model (`EXPECTED_EMBEDDING_DIMENSION = 3072`) so an outdated index can never be silently queried with mismatched embeddings.

## Vector search

The index is a FAISS `IndexFlatL2`: an exact (brute-force) nearest-neighbour search using **L2 / squared Euclidean distance**. Smaller distance means more similar. Exact search is fast enough for 858 vectors and avoids approximation error. The current implementation does not normalise embeddings or use cosine/inner-product similarity; that is a possible future experiment (see below).

## Retrieval

LangChain's FAISS retriever with plain similarity search and **Top-K = 4** by default. The Streamlit sidebar lets you change K (1-8) to see how retrieval depth affects answers. There is no re-ranking, hybrid (keyword + vector) search or query rewriting yet.

## Prompting

The prompt (see `src/rbi_nbfc_chatbot/chains/rag_chain.py`) instructs the model to:

- answer **only** from the provided context,
- include section/paragraph references when the context has them,
- use precise, professional language, and
- say clearly when the context does not contain the answer.

The LangChain `RetrievalQA` "stuff" chain places all retrieved chunks into one prompt. Sampling parameters use the Gemini model's defaults (see `chains/google_chat_compat.py`).

## Streamlit application

`streamlit_app.py` provides:

- A chat interface as the main focus, with a Reset conversation button and optional chat export.
- Sidebar: status indicators, Top-K control, a toggle for source excerpts, and sample questions.
- For each answer: expandable source excerpts with page number and file name.
- An **About / System** tab with the facts above (read from the index manifest).

API keys are never displayed. `GOOGLE_API_KEY` is read from `.env` locally or from Streamlit secrets when deployed.

## Technology stack

| Layer | Technology |
|---|---|
| LLM | Google Gemini (`GEMINI_MODEL`, default `gemini-3.5-flash-lite`) |
| Embeddings | Google `gemini-embedding-001` |
| Vector store | FAISS (`faiss-cpu`) |
| Orchestration | LangChain 0.2.16 + `langchain-google-genai` 1.0.10 |
| Frontend | Streamlit |
| API (optional) | FastAPI + Uvicorn |
| PDF processing | pypdf |
| Packaging | Docker, GitHub Actions CI |

## Project structure

```
.
├── streamlit_app.py                 # Streamlit entry point
├── requirements.txt                 # Pinned dependencies
├── Dockerfile
├── .env.example                     # Template: copy to .env (never commit .env)
├── data/
│   ├── documents/                   # RBI Master Direction PDF
│   └── vector_store/index.faiss/    # index.faiss, index.pkl, build_manifest.json
├── src/rbi_nbfc_chatbot/
│   ├── config.py                    # Settings (.env or Streamlit secrets)
│   ├── chains/
│   │   ├── rag_chain.py             # Prompt + RetrievalQA chain
│   │   ├── retriever.py             # FAISS retriever + dimension check
│   │   └── google_chat_compat.py    # Gemini request compatibility shim
│   ├── utils/                       # PDF loading, splitting, ingestion
│   ├── api/                         # FastAPI server (optional)
│   └── evals/                       # LangSmith evaluation helper
├── src/evals/build_dataset_from_rbi_faq.py   # 23 curated QA examples
├── scripts/
│   ├── rebuild_vectorstore.py       # Simple full rebuild
│   └── rebuild_vectorstore_paced.py # Quota-aware, resumable rebuild
├── tests/
├── examples/                        # CLI / API demos
└── docs/                            # Extended documentation
    ├── rag_architecture.html        # Interactive architecture page (standalone)
    └── rag_architecture_preview.png # Static preview used in this README
```

## Local installation

Requires **Python 3.10+** (developed and tested on 3.12) and a Google Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/Prudhvisunku14/Financial-Regulatory-Intelligence-Assistant-using-RAG.git
cd Financial-Regulatory-Intelligence-Assistant-using-RAG

python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # then edit .env and set GOOGLE_API_KEY
```

## Running locally

```bash
streamlit run streamlit_app.py
```

Open http://localhost:8501. The committed FAISS index is used as-is; no re-embedding is needed to run the app.

Docker alternative:

```bash
docker build -t rbi-assistant .
docker run -p 8501:8501 --env-file .env rbi-assistant
```

## Rebuilding FAISS

You only need to rebuild if you change the PDF, chunking or embedding model. Rebuilding calls the Gemini embedding API for all chunks and is subject to your quota.

```bash
# Quota-aware and resumable (recommended on free-tier keys)
python scripts/rebuild_vectorstore_paced.py

# Simple full rebuild
python scripts/rebuild_vectorstore.py
```

The paced script embeds in groups, spaces requests to respect rate limits, caches finished groups in a local SQLite file so an interrupted run resumes, validates the result (chunk count and dimension), and then publishes `index.faiss`, `index.pkl` and `build_manifest.json`. The cache, lock file and backups it creates are git-ignored. Stop Streamlit while publishing a new index.

## Deployment

### Streamlit Community Cloud

1. Push this repository to GitHub (the FAISS index under `data/vector_store/index.faiss/` is committed, ~11 MB).
2. Go to [share.streamlit.io](https://share.streamlit.io), choose **Create app**, and select this repository and branch.
3. Set **Main file path** to `streamlit_app.py`.
4. Under **Advanced settings**, choose **Python 3.12** and add the following to **Secrets**:

   ```toml
   GOOGLE_API_KEY = "your_google_api_key_here"
   ```

5. Deploy. Optional secrets: `GEMINI_MODEL`, `RETRIEVAL_K`.

Never commit `.env` or `.streamlit/secrets.toml`; both are git-ignored.

## Evaluation

**Formal quantitative RAG evaluation has not yet been run.** The following metrics have **not** been measured and no scores are reported:

- context precision
- context recall
- faithfulness
- answer correctness

What exists today: **23 curated evaluation QA examples** drawn from the RBI NBFC FAQ (`src/evals/build_dataset_from_rbi_faq.py`, loadable as a LangSmith dataset). Scoring them (for example with RAGAS or LangSmith evaluators) is pending. Latency has not been benchmarked either. The only validation so far is manual testing of the pipeline and technical checks (index shape 858 x 3072, imports, app start-up).

## Limitations

- Answers come from a single document; later RBI circulars or amendments are not included.
- Quality is unmeasured; answers can be incomplete or wrong. Always verify against the official RBI text. This is not legal or compliance advice.
- Fixed-size chunking can split a regulation across chunks, and Top-K = 4 may miss relevant passages for broad or multi-part questions.
- No re-ranking, hybrid search or conversation memory: each question is answered independently.
- Page numbers refer to the PDF page index, not necessarily the printed page numbers.
- Depends on the Gemini API (quota, availability, cost). Rebuilding the index requires API quota.

## Future improvements

- Run and publish a formal evaluation (RAGAS / LangSmith) on the 23 curated QA examples.
- Compare L2 against cosine / inner-product search with normalised embeddings.
- Hybrid search (BM25 + vectors) and a re-ranker.
- Structure-aware chunking by chapter / paragraph and richer citation metadata.
- Conversation memory with follow-up question rewriting.
- Benchmark and publish latency and cost per query.
- Support additional RBI documents with versioning.
