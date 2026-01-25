"""Retrieval + extractive QA."""

from __future__ import annotations

import threading
from typing import Any, Callable

from config import settings
from pii import redact_pii
from vector_store import VectorStore, store as global_store

NO_DOCS_MESSAGE = "No relevant documents found in the knowledge base."
NO_ANSWER_MESSAGE = "I couldn't find a confident answer in the indexed documents."

_QA_PIPELINE = None
_QA_LOCK = threading.Lock()


class _PipelineAdapter:
    """Wrap a transformers QA pipeline so it can answer 'no answer'."""

    def __init__(self, pipe: Callable) -> None:
        self._pipe = pipe

    def __call__(self, question: str, context: str) -> dict[str, Any]:
        res = self._pipe(question=question, context=context, handle_impossible_answer=True)
        return res if isinstance(res, dict) else res[0]


def get_qa_pipeline():
    """Lazy-load the extractive QA pipeline."""
    global _QA_PIPELINE
    with _QA_LOCK:
        if _QA_PIPELINE is not None:
            return _QA_PIPELINE
        from transformers import pipeline

        _QA_PIPELINE = _PipelineAdapter(
            pipeline("question-answering", model=settings.QA_MODEL, tokenizer=settings.QA_MODEL)
        )
    return _QA_PIPELINE


def answer_question(
    question: str,
    vector_store: VectorStore | None = None,
    top_k: int | None = None,
    qa_pipeline: Callable | None = None,
) -> dict[str, Any]:
    """
    Redact PII from the query, retrieve top-k chunks, run extractive QA per chunk,
    and return the most confident answer together with the chunk it came from.

    Below ``MIN_ANSWER_SCORE`` (or when the model finds no answer) the result is
    marked ``confident=False`` instead of presenting a weak guess as fact.
    """
    vs = vector_store if vector_store is not None else global_store
    k = top_k or settings.TOP_K

    redaction = redact_pii(question)
    clean_q = redaction.text
    hits = [h for h in vs.search(clean_q, top_k=k) if h.get("score", 1.0) >= settings.MIN_RETRIEVAL_SCORE]
    base = {"query": clean_q, "pii_redacted": redaction.count}
    if not hits:
        return {
            **base,
            "answer": NO_DOCS_MESSAGE,
            "score": 0.0,
            "confident": False,
            "sources": [],
            "context": "",
        }

    qa = qa_pipeline if qa_pipeline is not None else get_qa_pipeline()
    scored: list[tuple[dict[str, Any], str, float]] = []
    for h in hits:
        res = qa(question=clean_q, context=h["text"])
        if isinstance(res, dict):
            ans, sc = (res.get("answer") or "").strip(), float(res.get("score", 0.0) or 0.0)
        else:
            ans, sc = str(res).strip(), 0.0
        scored.append((h, ans, sc))

    answered = [t for t in scored if t[1]]
    best = max(answered, key=lambda t: t[2]) if answered else None
    confident = best is not None and best[2] >= settings.MIN_ANSWER_SCORE

    sources = [
        {
            "source": h.get("source", "unknown"),
            "chunk_id": h.get("chunk_id"),
            "score": h.get("score"),
            "answer_score": sc,
            "excerpt": h.get("text", "")[:300],
            "used": bool(confident and best is not None and h is best[0]),
        }
        for h, _ans, sc in scored
    ]
    return {
        **base,
        "answer": best[1] if confident and best else NO_ANSWER_MESSAGE,
        "score": best[2] if best else 0.0,
        "confident": confident,
        "sources": sources,
        "context": "\n\n".join(h["text"] for h in hits),
    }
