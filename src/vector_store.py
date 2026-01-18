"""Thread-safe vector store (FAISS or NumPy) with local embeddings."""

from __future__ import annotations

import threading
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


class VectorStore:
    """In-memory vector index with chunk metadata."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.index: faiss.IndexFlatIP | None = None
        self.documents: list[dict[str, Any]] = []
        self.vectors: np.ndarray | None = None
        self.dim: int | None = None

    # -- internals -----------------------------------------------------------
    def _rebuild_index_locked(self) -> None:
        if self.vectors is None or len(self.documents) == 0:
            self.index, self.vectors, self.dim = None, None, None
            return
        self.dim = int(self.vectors.shape[1])
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(self.vectors)

    # -- public API ----------------------------------------------------------
    def add_documents(self, docs: list[dict[str, Any]]) -> int:
        """Embed and add chunks."""
        if not docs:
            return 0
        vectors = embed_texts([d["text"] for d in docs])  # heavy work outside the lock
        with self._lock:
            if self.vectors is None:
                self.vectors = vectors
            else:
                self.vectors = np.ascontiguousarray(np.vstack([self.vectors, vectors]))
            self.documents.extend(docs)
            self._rebuild_index_locked()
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

    def clear(self) -> None:
        """Reset the index."""
        with self._lock:
            self.index, self.vectors, self.dim = None, None, None
            self.documents = []


# Shared singleton used by the app
store = VectorStore()
