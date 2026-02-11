"""
Minimal FAISS-compatible IndexFlatIP and normalize_L2 for environments where
faiss-cpu is not installed (it is an optional dependency).

When real `faiss` is importable, this module re-exports it.
"""

from __future__ import annotations

try:
    import faiss as _faiss  # type: ignore

    IndexFlatIP = _faiss.IndexFlatIP
    normalize_L2 = _faiss.normalize_L2
except ImportError:
    import numpy as np

    def normalize_L2(x: np.ndarray) -> None:
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        x /= norms

    class IndexFlatIP:
        """Inner-product flat index (numpy backend)."""

        def __init__(self, d: int) -> None:
            self.d = d
            self._vectors: np.ndarray | None = None

        @property
        def ntotal(self) -> int:
            return 0 if self._vectors is None else int(self._vectors.shape[0])

        def add(self, x: np.ndarray) -> None:
            x = np.asarray(x, dtype=np.float32)
            if self._vectors is None:
                self._vectors = x.copy()
            else:
                self._vectors = np.vstack([self._vectors, x])

        def search(self, x: np.ndarray, k: int):
            x = np.asarray(x, dtype=np.float32)
            if self._vectors is None or self.ntotal == 0:
                scores = np.full((x.shape[0], k), -1e9, dtype=np.float32)
                indices = np.full((x.shape[0], k), -1, dtype=np.int64)
                return scores, indices
            sims = x @ self._vectors.T  # (nq, ntotal)
            k = min(k, self.ntotal)
            # argpartition for top-k
            idx = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
            row = np.arange(x.shape[0])[:, None]
            top_scores = sims[row, idx]
            order = np.argsort(-top_scores, axis=1)
            indices = idx[row, order].astype(np.int64)
            scores = top_scores[row, order].astype(np.float32)
            return scores, indices
