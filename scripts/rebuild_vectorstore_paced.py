#!/usr/bin/env python3
"""Resume a quota-aware rebuild of this repository's Gemini FAISS index.

Copy this file into the repository's scripts/ folder, then run from the root:
    python scripts/rebuild_vectorstore_paced.py

Requires the repository's 3072-dimensional gemini-embedding-001 configuration
and langchain-google-genai==1.0.10. Uses the existing PDF loader and splitter.
Successful groups are cached in SQLite; rerunning resumes the same work.
Stop Streamlit while publishing the completed index. Ctrl+C preserves the cache.
"""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import uuid

import faiss
from langchain_community.vectorstores import FAISS
import numpy as np

TASK_TYPE = "RETRIEVAL_DOCUMENT"
MODEL = "gemini-embedding-001"
DIMENSION = 3072


class BuildError(RuntimeError):
    """A user-safe message that never contains raw API exception text."""


@contextmanager
def exclusive_lock(path):
    """OS locks release automatically on exit; an empty lock file may remain."""
    handle = path.open("a+b")
    try:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise BuildError("Cannot acquire the rebuild lock. Another rebuild may be running.") from None
        yield
    finally:
        # Closing also releases the OS lock, including after Ctrl+C.
        handle.close()


class Cache:
    def __init__(self, path, model, dimension):
        self.connection = sqlite3.connect(path, timeout=10)
        self.profile = (model, TASK_TYPE, dimension)
        self.dimension = dimension
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS embeddings (
                model TEXT NOT NULL, task_type TEXT NOT NULL,
                dimension INTEGER NOT NULL, text_sha TEXT NOT NULL,
                vector BLOB NOT NULL,
                PRIMARY KEY (model, task_type, dimension, text_sha)
            );
            CREATE TABLE IF NOT EXISTS state (
                name TEXT PRIMARY KEY, value REAL NOT NULL
            );
        """)

    def get(self, text_sha):
        row = self.connection.execute(
            "SELECT vector FROM embeddings WHERE model=? AND task_type=? AND dimension=? AND text_sha=?",
            (*self.profile, text_sha),
        ).fetchone()
        if row is None:
            return None
        vector = np.frombuffer(row[0], dtype="<f4").copy()
        self.validate(vector)
        return vector

    def validate(self, vector):
        if vector.shape != (self.dimension,) or not np.isfinite(vector).all():
            raise BuildError("An embedding has an unexpected dimension or non-finite values; index unchanged.")

    def save(self, text_shas, vectors):
        if len(text_shas) != len(vectors):
            raise BuildError("Embedding response count differs from the request; index unchanged.")
        rows = []
        for text_sha, value in zip(text_shas, vectors):
            vector = np.asarray(value, dtype="<f4")
            self.validate(vector)
            rows.append((*self.profile, text_sha, vector.tobytes()))
        with self.connection:
            # Existing entries are immutable; duplicate texts reuse their vectors.
            self.connection.executemany("INSERT OR IGNORE INTO embeddings VALUES (?, ?, ?, ?, ?)", rows)

    def not_before(self):
        row = self.connection.execute("SELECT value FROM state WHERE name='not_before'").fetchone()
        return float(row[0]) if row else 0.0

    def defer_until(self, deadline):
        with self.connection:
            self.connection.execute(
                "INSERT INTO state VALUES ('not_before', ?) "
                "ON CONFLICT(name) DO UPDATE SET value=MAX(state.value, excluded.value)",
                (deadline,),
            )

    def close(self):
        self.connection.close()


def exception_chain(error):
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        yield error
        error = error.__cause__ or error.__context__


def quota_info(error):
    """Inspect provider/Google error chains without printing sensitive payloads."""
    errors = list(exception_chain(error))
    message = "\n".join(str(item) for item in errors)
    is_quota = any(type(item).__name__ in {"ResourceExhausted", "TooManyRequests"} for item in errors)
    is_quota = is_quota or bool(re.search(r"\b429\b|RESOURCE_EXHAUSTED", message))
    delay = 0.0
    for error_item in errors:
        details = getattr(error_item, "details", ())
        if isinstance(details, (tuple, list)):
            for detail in details:
                duration = getattr(detail, "retry_delay", None)
                if duration is not None:
                    delay = max(delay, duration.seconds + duration.nanos / 1e9)
    for pattern in (r"retry\s+in\s+([0-9.]+)\s*s", r'"retryDelay"\s*:\s*"([0-9.]+)s"',
                    r"retry_delay\s*\{\s*seconds:\s*([0-9]+)"):
        for match in re.finditer(pattern, message, re.IGNORECASE):
            delay = max(delay, float(match.group(1)))
    hard_reason = None
    quota_lines = "\n".join(line for line in message.splitlines()
                           if re.search(r"quota_|limit:|description:|quota exceeded", line, re.IGNORECASE))
    if is_quota and re.search(r"(?:limit|quota_value)\s*[:=]\s*0(?=[\s,}]|$)", quota_lines, re.IGNORECASE):
        hard_reason = "The reported embedding quota is zero. Check this project's model access and quota before retrying."
    elif is_quota and re.search(r"per[\s_-]*day|daily", quota_lines, re.IGNORECASE):
        hard_reason = "The reported daily embedding quota is exhausted. Resume after that quota resets."
    return is_quota, delay, hard_reason


class PacedClient:
    """Record actual RPC starts and disable hidden SDK retries.

    One cycle includes at most 50 texts, including provider-internal subbatches.
    The next cycle waits 65+ seconds after the preceding cycle's LAST RPC start.
    Thus internal splitting does not double the number of long waits.
    """
    def __init__(self, client, cache, pause_seconds):
        self.client, self.cache, self.pause = client, cache, pause_seconds
        self.remaining = 0

    def begin(self, text_count):
        wait = max(0, self.cache.not_before() - time.time())
        if wait > 0:
            print(f"Waiting {wait:.0f} seconds before the next group/request retry...", flush=True)
        while True:
            remaining = self.cache.not_before() - time.time()
            if remaining <= 0:
                break
            time.sleep(min(30, remaining))
        self.remaining = text_count

    def batch_embed_contents(self, request, **kwargs):
        count = len(request.requests)
        if count < 1 or count > self.remaining:
            raise BuildError("Provider exceeded this group's text budget; stopped without publishing.")
        self.remaining -= count
        self.cache.defer_until(time.time() + self.pause)
        # The helper owns retry timing; SDK retries would bypass its pacing.
        return self.client.batch_embed_contents(request, retry=None, timeout=60)


def embed_group(embeddings, paced_client, texts, args):
    for attempt in range(args.max_retries + 1):
        paced_client.begin(len(texts))
        try:
            return embeddings.embed_documents(
                texts, batch_size=len(texts), task_type=TASK_TYPE,
                output_dimensionality=DIMENSION,
            )
        except Exception as error:
            for cause in exception_chain(error):
                if isinstance(cause, BuildError):
                    raise cause from None
            is_quota, delay, hard_reason = quota_info(error)
            if hard_reason:
                raise BuildError(hard_reason) from None
            if not is_quota:
                names = {type(cause).__name__ for cause in exception_chain(error)}
                if names & {"Unauthenticated", "PermissionDenied", "Forbidden", "Unauthorized"}:
                    raise BuildError("Google rejected authentication or project access. Check the API key and permissions.") from None
                raise BuildError("Embedding request failed. Check model availability, network and project access. Cached groups are retained.") from None
            paced_client.cache.defer_until(time.time() + max(args.pause_seconds, delay + 1))
            if attempt == args.max_retries:
                raise BuildError(f"Quota error persisted after {args.max_retries} retries. Resume later; cached groups are retained.") from None
            print(f"Per-minute quota reached; retry {attempt + 1}/{args.max_retries} will honor the server delay.", flush=True)


def publish_store(store, output_path, expected_count, expected_dim, manifest):
    """Validate a new sibling directory, then publish with an old-index backup."""
    staging = Path(tempfile.mkdtemp(prefix=output_path.name + ".building-", dir=output_path.parent))
    backup = None
    try:
        store.save_local(str(staging))
        check = faiss.read_index(str(staging / "index.faiss"))
        if check.ntotal != expected_count or check.d != expected_dim or not (staging / "index.pkl").is_file():
            raise BuildError("New FAISS files failed validation. Existing index was not changed.")
        (staging / "build_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        try:
            if output_path.exists():
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                backup = output_path.with_name(output_path.name + f".backup-{stamp}-{uuid.uuid4().hex[:6]}")
                output_path.rename(backup)
            staging.rename(output_path)
        except BaseException:
            if backup is not None and backup.exists() and not output_path.exists():
                try:
                    backup.rename(output_path)
                except OSError:
                    raise BuildError(f"Publication failed. The previous index is preserved at {backup}; restore it before restarting the app.") from None
            raise
        return backup
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def run_build(config, load_pdf, split_documents, embeddings, args):
    model = config.GOOGLE_EMBEDDING_MODEL
    if model != "models/" + MODEL or getattr(config, "EXPECTED_EMBEDDING_DIMENSION", None) != DIMENSION:
        raise BuildError("Use models/gemini-embedding-001 and EXPECTED_EMBEDDING_DIMENSION=3072 in the project configuration first.")
    output = Path(config.VECTOR_STORE_PATH).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    original_client = embeddings.client
    with exclusive_lock(output.with_name(output.name + ".rebuild.lock")):
        cache = Cache(output.with_name(output.name + ".embeddings.sqlite3"), "models/" + MODEL, DIMENSION)
        try:
            pages = load_pdf(str(config.PDF_PATH))
            documents = split_documents(pages)
            if not documents:
                raise BuildError("No text chunks were extracted from the PDF.")
            texts = [document.page_content for document in documents]
            hashes = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts]
            unique = dict(zip(hashes, texts))
            missing = [(key, text) for key, text in unique.items() if cache.get(key) is None]
            print(f"Loaded {len(pages)} pages; {len(documents)} chunks; {len(unique)} unique texts.", flush=True)
            print(f"Cached: {len(unique) - len(missing)}; remaining: {len(missing)}. Cache: {output.name}.embeddings.sqlite3", flush=True)
            paced = PacedClient(embeddings.client, cache, args.pause_seconds)
            embeddings.client = paced
            total_groups = (len(missing) + args.batch_size - 1) // args.batch_size
            for start in range(0, len(missing), args.batch_size):
                group = missing[start:start + args.batch_size]
                print(f"Group {start // args.batch_size + 1}/{total_groups}: embedding {len(group)} texts...", flush=True)
                vectors = embed_group(embeddings, paced, [text for _, text in group], args)
                cache.save([key for key, _ in group], vectors)
                print(f"Saved: {len(unique) - len(missing) + start + len(group)}/{len(unique)} unique texts.", flush=True)
            vectors = [cache.get(key).tolist() for key in hashes]
            # This method uses supplied vectors; it does NOT embed the PDF again.
            store = FAISS.from_embeddings(zip(texts, vectors), embeddings,
                                         metadatas=[dict(document.metadata) for document in documents])
            manifest = {"model": "models/" + MODEL, "task_type": TASK_TYPE, "dimension": DIMENSION,
                        "pages": len(pages), "chunks": len(documents), "unique_texts": len(unique),
                        "text_fingerprint": hashlib.sha256("\n".join(hashes).encode()).hexdigest()}
            backup = publish_store(store, output, len(documents), DIMENSION, manifest)
            print(f"COMPLETE: {store.index.ntotal} chunks, {store.index.d} dimensions. Index: {output}", flush=True)
            if backup:
                print(f"Previous index preserved: {backup}", flush=True)
            return manifest
        finally:
            embeddings.client = original_client
            cache.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=50, help="Texts per group (1-50; default 50).")
    parser.add_argument("--pause-seconds", type=float, default=65, help="Minimum group spacing (65 or more).")
    parser.add_argument("--max-retries", type=int, default=5, help="429 retries per group (0-10; default 5).")
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 50 or not 65 <= args.pause_seconds <= 86400 or not 0 <= args.max_retries <= 10:
        parser.error("Use batch-size 1-50, pause-seconds 65-86400, and max-retries 0-10.")
    project_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project_root))
    try:
        if version("langchain-google-genai") != "1.0.10":
            raise BuildError("This helper requires langchain-google-genai==1.0.10 in the project's virtual environment.")
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        from src.rbi_nbfc_chatbot import config
        from src.rbi_nbfc_chatbot.utils.document_loader import load_pdf, split_documents
        if not config.GOOGLE_API_KEY or config.GOOGLE_API_KEY.startswith("your_"):
            raise BuildError("Set GOOGLE_API_KEY in the project's .env file first.")
        embeddings = GoogleGenerativeAIEmbeddings(model=config.GOOGLE_EMBEDDING_MODEL, google_api_key=config.GOOGLE_API_KEY)
        run_build(config, load_pdf, split_documents, embeddings, args)
        return 0
    except KeyboardInterrupt:
        print("\nStopped. Completed groups remain cached; rerun this same command to resume.", flush=True)
        return 130
    except BuildError as error:
        print(f"\nSTOPPED: {error}\nCompleted groups remain cached.", file=sys.stderr, flush=True)
        return 1
    except Exception as error:
        print(f"\nSTOPPED ({type(error).__name__}). Check the project setup, disk space and file permissions. "
              "Completed groups remain cached. No raw API details are printed.", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
