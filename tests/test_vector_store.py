"""Vector store: replace-by-source, removal, persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import vector_store
from vector_store import EmbeddingMismatchError, VectorStore


def _docs(source: str, *texts: str):
    return [{"text": t, "source": source, "chunk_id": i} for i, t in enumerate(texts)]


def test_search_returns_best_match(fake_embedder):
    vs = VectorStore()
    vs.add_documents(_docs("a.txt", "the cat sat on the mat", "quantum chromodynamics lecture notes"))
    hits = vs.search("cat mat", top_k=1)
    assert hits[0]["text"].startswith("the cat")
    assert hits[0]["score"] > 0.3


def test_reingesting_a_source_replaces_instead_of_duplicating(fake_embedder):
    vs = VectorStore()
    vs.add_documents(_docs("a.txt", "one", "two"))
    vs.add_documents(_docs("b.txt", "three"))
    vs.add_documents(_docs("a.txt", "four", "five", "six"))
    assert len(vs.documents) == 4  # b.txt:1 + a.txt:3
    assert vs.index.ntotal == 4 and vs.vectors.shape[0] == 4
    assert {s["source"]: s["chunks"] for s in vs.list_sources()} == {"a.txt": 3, "b.txt": 1}


def test_remove_source_and_clear(fake_embedder):
    vs = VectorStore()
    vs.add_documents(_docs("a.txt", "alpha beta"))
    vs.add_documents(_docs("b.txt", "gamma delta"))
    assert vs.remove_source("a.txt") == 1
    assert [d["source"] for d in vs.documents] == ["b.txt"]
    assert vs.search("gamma", top_k=3)[0]["source"] == "b.txt"
    assert vs.remove_source("missing") == 0
    vs.clear()
    assert vs.documents == [] and vs.index is None and vs.search("gamma") == []


def test_persistence_roundtrip(tmp_path: Path, fake_embedder):
    base = tmp_path / "index" / "aegis"
    vs = VectorStore(persist_path=base)
    vs.add_documents(_docs("a.txt", "the cat sat on the mat", "dogs bark loudly"))

    fresh = VectorStore(persist_path=base)
    assert fresh.load() == 2
    assert [d["text"] for d in fresh.documents] == [d["text"] for d in vs.documents]
    assert fresh.search("cat", top_k=1)[0]["text"].startswith("the cat")

    fresh.remove_source("a.txt")
    again = VectorStore(persist_path=base)
    assert again.load() == 0  # removal was persisted too


def test_clear_deletes_saved_files(tmp_path: Path, fake_embedder):
    base = tmp_path / "idx"
    vs = VectorStore(persist_path=base)
    vs.add_documents(_docs("a.txt", "hello world"))
    assert list(tmp_path.glob("idx.*"))
    vs.clear()
    assert not list(tmp_path.glob("idx.*"))
    assert VectorStore(persist_path=base).load() == 0


def test_corrupt_index_is_ignored(tmp_path: Path):
    base = tmp_path / "idx"
    (tmp_path / "idx.json").write_text("[{\"text\": \"x\", \"source\": \"s\"}]", encoding="utf-8")
    (tmp_path / "idx.npy").write_bytes(b"not a numpy file")
    vs = VectorStore(persist_path=base)
    assert vs.load() == 0 and vs.documents == []


def test_empty_vector_file_is_ignored(tmp_path: Path):
    base = tmp_path / "idx"
    (tmp_path / "idx.json").write_text("[]", encoding="utf-8")
    (tmp_path / "idx.npy").write_bytes(b"")
    assert VectorStore(persist_path=base).load() == 0


def test_changed_embedding_size_is_rejected(monkeypatch: pytest.MonkeyPatch, fake_embedder):
    vs = VectorStore()
    vs.add_documents(_docs("a.txt", "hello world"))
    monkeypatch.setattr(vector_store, "embed_texts", lambda texts: np.ones((len(texts), 4), np.float32))

    with pytest.raises(EmbeddingMismatchError):
        vs.search("hello")
    with pytest.raises(EmbeddingMismatchError):
        vs.add_documents(_docs("b.txt", "other"))
    assert [d["source"] for d in vs.documents] == ["a.txt"]
