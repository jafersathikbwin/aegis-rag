"""Shared fixtures: isolate the audit log and provide a fast fake embedder."""

from __future__ import annotations

import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import security as security_mod  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_audit_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Never write test events into the real project audit log."""
    monkeypatch.setattr(security_mod, "AUDIT_LOG_PATH", tmp_path / "audit" / ".aegis_audit.log")
    yield


def _fake_embed(texts: list[str]) -> np.ndarray:
    """Deterministic bag-of-words embedding (no model download needed)."""
    vecs = np.zeros((len(texts), 8192), dtype=np.float32)
    for i, text in enumerate(texts):
        for word in re.findall(r"\w+", text.lower()):
            vecs[i, zlib.crc32(word.encode()) % 8192] += 1.0
    norms = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
    return (vecs / norms).astype(np.float32)


@pytest.fixture
def fake_embedder(monkeypatch: pytest.MonkeyPatch):
    import vector_store

    monkeypatch.setattr(vector_store, "embed_texts", _fake_embed)
    return _fake_embed
