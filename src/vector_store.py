"""Thread-safe, persistent vector store (FAISS or NumPy) with local embeddings."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

import faiss_compat as faiss

from config import settings

_MODEL = None
_MODEL_LOCK = threading.Lock()


def get_embed_model():
    """Lazy-load the sentence-transformers embedding model."""
    global _MODEL
    with _MODEL_LOCK:
        if _MODEL is None:
            from sentence_transformers import SentenceTransformer

            _MODEL = SentenceTransformer(settings.EMBED_MODEL)
    return _MODEL


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed texts into L2-normalized, C-contiguous float32 vectors."""
    model = get_embed_model()
    vectors = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    faiss.normalize_L2(vectors)
    return vectors


class EmbeddingMismatchError(ValueError):
    """The saved index was built with an embedding model of a different size."""

    def __init__(self) -> None:
        super().__init__(
            "The index was built with a different embedding model. "
            "Clear the database and ingest your files again."
        )


class VectorStore:
    """
    Vector index + chunk metadata.

    * ``vectors`` is the source of truth; the FAISS index is rebuilt from it when
      chunks are removed (so re-uploading a file *replaces* its old chunks).
    * If ``persist_path`` is set, every mutation is saved atomically to
      ``<persist_path>.json`` (chunks) and ``<persist_path>.npy`` (vectors).
    """

    def __init__(self, persist_path: str | Path | None = None) -> None:
        self._lock = threading.RLock()
        self.persist_path = Path(persist_path) if persist_path else None
        self.index: faiss.IndexFlatIP | None = None
        self.documents: list[dict[str, Any]] = []
        self.vectors: np.ndarray | None = None
        self.dim: int | None = None

    # -- persistence ---------------------------------------------------------
    @staticmethod
    def _paths(base: Path) -> tuple[Path, Path]:
        return base.with_name(base.name + ".json"), base.with_name(base.name + ".npy")

    def save(self, path: str | Path | None = None) -> None:
        base = Path(path) if path else self.persist_path
        if base is None:
            return
        meta_path, vec_path = self._paths(base)
        with self._lock:
            base.parent.mkdir(parents=True, exist_ok=True)
            meta_tmp = meta_path.with_name(meta_path.name + ".tmp")
            vec_tmp = vec_path.with_name(vec_path.name + ".tmp")
            with meta_tmp.open("w", encoding="utf-8") as fh:
                json.dump(self.documents, fh)
            with vec_tmp.open("wb") as fh:
                np.save(fh, self.vectors if self.vectors is not None else np.zeros((0, 0), np.float32))
            os.replace(vec_tmp, vec_path)
            os.replace(meta_tmp, meta_path)

    def load(self, path: str | Path | None = None) -> int:
        """Load a saved index. Returns the number of chunks loaded (0 if none/invalid)."""
        base = Path(path) if path else self.persist_path
        if base is None:
            return 0
        meta_path, vec_path = self._paths(base)
        if not (meta_path.exists() and vec_path.exists()):
            return 0
        try:
            with meta_path.open("r", encoding="utf-8") as fh:
                docs = json.load(fh)
            vectors = np.load(vec_path, allow_pickle=False)
        except (OSError, ValueError, EOFError):
            print("AegisRAG: saved index unreadable - starting empty", flush=True)
            return 0
        valid_docs = isinstance(docs, list) and all(isinstance(d, dict) and "text" in d for d in docs)
        if not valid_docs or vectors.ndim != 2 or vectors.shape[0] != len(docs):
            print("AegisRAG: saved index is inconsistent - starting empty", flush=True)
            return 0
        with self._lock:
            self.documents = docs
            self.vectors = np.ascontiguousarray(vectors, dtype=np.float32) if len(docs) else None
            self._rebuild_index_locked()
        return len(docs)

    def _autosave(self) -> None:
        if self.persist_path is None:
            return
        try:
            self.save()
        except OSError as exc:
            print(f"AegisRAG: WARNING - could not save index: {exc}", flush=True)

    # -- internals -----------------------------------------------------------
    def _rebuild_index_locked(self) -> None:
        if self.vectors is None or len(self.documents) == 0:
            self.index, self.vectors, self.dim = None, None, None
            return
        self.dim = int(self.vectors.shape[1])
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(self.vectors)

    def _remove_sources_locked(self, sources: set[str]) -> int:
        keep = [d.get("source") not in sources for d in self.documents]
        removed = keep.count(False)
        if removed == 0:
            return 0
        self.documents = [d for d, k in zip(self.documents, keep) if k]
        if self.vectors is not None:
            self.vectors = np.ascontiguousarray(self.vectors[np.array(keep)])
        self._rebuild_index_locked()
        return removed

    # -- public API ----------------------------------------------------------
    def add_documents(self, docs: list[dict[str, Any]], replace_sources: bool = True) -> int:
        """Embed and add chunks. Chunks from the same source file are replaced, not duplicated."""
        if not docs:
            return 0
        vectors = embed_texts([d["text"] for d in docs])  # heavy work outside the lock
        with self._lock:
            replaced = {d.get("source") for d in docs} if replace_sources else set()
            # Check before removing anything, so a rejected upload leaves the index intact.
            keeps_chunks = any(d.get("source") not in replaced for d in self.documents)
            if keeps_chunks and vectors.shape[1] != self.dim:
                raise EmbeddingMismatchError()
            if replaced:
                self._remove_sources_locked(replaced)
            if self.vectors is None:
                self.vectors = vectors
            else:
                self.vectors = np.ascontiguousarray(np.vstack([self.vectors, vectors]))
            self.documents.extend(docs)
            self._rebuild_index_locked()
            self._autosave()
        return len(docs)

    def search(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        """Return the top-k most similar chunks for the query."""
        k = top_k or settings.TOP_K
        with self._lock:
            if self.index is None or self.index.ntotal == 0:
                return []
        q = embed_texts([query])
        with self._lock:
            if self.index is None or self.index.ntotal == 0:
                return []
            if q.shape[1] != self.dim:
                raise EmbeddingMismatchError()
            k = min(k, self.index.ntotal)
            scores, indices = self.index.search(q, k)
            results: list[dict[str, Any]] = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0:
                    continue
                doc = dict(self.documents[int(idx)])
                doc["score"] = float(score)
                results.append(doc)
            return results

    def list_sources(self) -> list[dict[str, Any]]:
        with self._lock:
            counts: dict[str, int] = {}
            for d in self.documents:
                name = str(d.get("source") or "unknown")
                counts[name] = counts.get(name, 0) + 1
        return [{"source": k, "chunks": v} for k, v in sorted(counts.items())]

    def remove_source(self, source: str) -> int:
        with self._lock:
            removed = self._remove_sources_locked({source})
            if removed:
                self._autosave()
        return removed

    def clear(self) -> None:
        """Reset the index (and delete the saved copy)."""
        with self._lock:
            self.index, self.vectors, self.dim = None, None, None
            self.documents = []
            if self.persist_path is not None:
                for p in self._paths(self.persist_path):
                    try:
                        p.unlink()
                    except FileNotFoundError:
                        pass
                    except OSError as exc:
                        print(f"AegisRAG: WARNING - could not delete {p}: {exc}", flush=True)


# Shared singleton used by the app; persisted under <data dir>/index/
store = VectorStore(persist_path=settings.data_dir / "index" / "aegis")
