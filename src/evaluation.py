"""Retrieval + extractive QA, and the evaluation helper."""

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
_MAX_ANSWER_TOKENS = 64


class ExtractiveQAPipeline:
    """
    SQuAD2-style extractive QA used when ``transformers.pipeline('question-answering')``
    is unavailable (transformers v5+ removed the task).

    Only context tokens can be answers, spans are length-limited, and the model's
    "no answer" score (CLS token) is compared with the best span like the real pipeline.
    """

    def __init__(self, model_name: str) -> None:
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        self.model.eval()

    def __call__(self, question: str, context: str) -> dict[str, Any]:
        import torch

        empty = {"answer": "", "score": 0.0, "start": 0, "end": 0}
        if not context or not context.strip():
            return empty

        enc = self.tokenizer(
            question,
            context,
            return_tensors="pt",
            truncation="only_second",
            max_length=512,
            return_offsets_mapping=True,
        )
        offsets = enc.pop("offset_mapping")[0].tolist()
        seq_ids = enc.sequence_ids(0)
        with torch.no_grad():
            out = self.model(**enc)

        start_p = torch.softmax(out.start_logits[0], dim=-1)
        end_p = torch.softmax(out.end_logits[0], dim=-1)
        null_score = float(start_p[0] * end_p[0])

        top = min(20, start_p.shape[0])
        starts = [i for i in torch.topk(start_p, top).indices.tolist() if seq_ids[i] == 1]
        ends = [i for i in torch.topk(end_p, top).indices.tolist() if seq_ids[i] == 1]

        best_score, best_span = 0.0, None
        for s in starts:
            for e in ends:
                if e < s or e - s + 1 > _MAX_ANSWER_TOKENS:
                    continue
                score = float(start_p[s] * end_p[e])
                if score > best_score:
                    best_score, best_span = score, (s, e)

        if best_span is None or null_score >= best_score:
            return empty
        s, e = best_span
        answer = context[offsets[s][0] : offsets[e][1]].strip()
        return {"answer": answer, "score": best_score, "start": offsets[s][0], "end": offsets[e][1]}


class _PipelineAdapter:
    """Wrap a transformers QA pipeline so it can answer 'no answer'."""

    def __init__(self, pipe: Callable) -> None:
        self._pipe = pipe

    def __call__(self, question: str, context: str) -> dict[str, Any]:
        res = self._pipe(question=question, context=context, handle_impossible_answer=True)
        return res if isinstance(res, dict) else res[0]


def get_qa_pipeline():
    """Lazy-load extractive QA (transformers pipeline on v4, own implementation otherwise)."""
    global _QA_PIPELINE
    with _QA_LOCK:
        if _QA_PIPELINE is not None:
            return _QA_PIPELINE
        try:
            from transformers import pipeline

            _QA_PIPELINE = _PipelineAdapter(
                pipeline("question-answering", model=settings.QA_MODEL, tokenizer=settings.QA_MODEL)
            )
        except (KeyError, ValueError):
            _QA_PIPELINE = ExtractiveQAPipeline(settings.QA_MODEL)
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


def _normalize_keywords(raw: Any) -> list[str]:
    """Accept a list or comma-separated string of keywords."""
    if raw is None:
        return []
    if isinstance(raw, str):
        return [k.strip() for k in raw.split(",") if k.strip()]
    return [str(k).strip() for k in raw if str(k).strip()]


def run_dynamic_evaluation(
    test_cases: list[dict[str, Any]],
    vector_store: VectorStore,
    qa_pipeline: Callable,
) -> dict[str, Any]:
    """
    Run user-supplied evaluation cases against an existing index.

    Each case: ``{"question": "...", "expected_keywords": ["..."] | "a, b"}``.
    A case passes when at least one expected keyword appears in the QA answer.
    """
    if not test_cases:
        return {"results": [], "passed": 0, "total": 0, "accuracy": 0.0, "error": "No test cases provided."}

    results: list[dict[str, Any]] = []
    passed = 0
    for case in test_cases:
        question = (case.get("question") or "").strip()
        keywords = _normalize_keywords(case.get("expected_keywords"))
        if not question:
            continue

        out = answer_question(question, vector_store=vector_store, qa_pipeline=qa_pipeline)
        answer = out.get("answer") or ""
        answer_l = answer.lower()
        matched = [kw for kw in keywords if kw.lower() in answer_l]
        ok = len(matched) > 0 if keywords else False
        if ok:
            passed += 1
        results.append(
            {
                "question": question,
                "answer": answer,
                "score": out.get("score", 0.0),
                "expected_keywords": keywords,
                "matched_keywords": matched,
                "passed": ok,
                "sources": out.get("sources") or [],
            }
        )

    total = len(results)
    return {
        "results": results,
        "passed": passed,
        "total": total,
        "accuracy": (passed / total) if total else 0.0,
    }
