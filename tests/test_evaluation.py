"""Answer selection, confidence handling and the dynamic evaluation helper.

These tests use a fake embedder and fake QA so they run without model downloads.
"""

from __future__ import annotations

from evaluation import NO_ANSWER_MESSAGE, NO_DOCS_MESSAGE, answer_question, run_dynamic_evaluation
from ingestion import ingest_text
from vector_store import VectorStore


def fake_qa(question: str, context: str):
    if "needle" in context.lower():
        return {"answer": "blue", "score": 0.9}
    return {"answer": "", "score": 0.0}


def _store():
    vs = VectorStore()
    vs.add_documents(
        [
            {"text": "The needle is blue and sits in the haystack.", "source": "a.txt", "chunk_id": 0},
            {"text": "Quarterly revenue grew by twelve percent.", "source": "b.txt", "chunk_id": 0},
        ]
    )
    return vs


def test_answer_comes_from_the_best_chunk_and_names_it(fake_embedder):
    out = answer_question("What colour is the needle?", vector_store=_store(), top_k=2, qa_pipeline=fake_qa)
    assert out["answer"] == "blue"
    assert out["confident"] is True
    used = [s for s in out["sources"] if s["used"]]
    assert [s["source"] for s in used] == ["a.txt"]
    assert all("excerpt" in s for s in out["sources"])


def test_low_confidence_answers_are_not_presented_as_fact(fake_embedder):
    weak = lambda question, context: {"answer": "blue", "score": 0.001}  # noqa: E731
    out = answer_question("needle colour", vector_store=_store(), qa_pipeline=weak)
    assert out["confident"] is False
    assert out["answer"] == NO_ANSWER_MESSAGE


def test_no_answer_from_model_is_reported(fake_embedder):
    out = answer_question("revenue growth", vector_store=_store(), top_k=1, qa_pipeline=fake_qa)
    assert out["confident"] is False
    assert out["answer"] == NO_ANSWER_MESSAGE


def test_irrelevant_question_finds_no_documents(fake_embedder):
    out = answer_question("zzzz yyyy xxxx", vector_store=_store(), qa_pipeline=fake_qa)
    assert out["answer"] == NO_DOCS_MESSAGE and out["sources"] == []


def test_query_pii_is_redacted_and_counted(fake_embedder):
    out = answer_question("needle for jane@acme.com", vector_store=_store(), qa_pipeline=fake_qa)
    assert "jane@acme.com" not in out["query"]
    assert "[EMAIL_REDACTED]" in out["query"]
    assert out["pii_redacted"] == 1


def test_dynamic_evaluation_keyword_match(fake_embedder):
    corpus = (
        "AegisRAG is an offline retrieval-augmented generation system. "
        "It uses sentence-transformers for embeddings and FAISS for vector search. "
        "NetworkGuard blocks outbound network connections to keep data local."
    )
    vs = VectorStore()
    vs.add_documents(ingest_text(corpus, source="test_corpus"))

    def qa(question: str, context: str):
        return {"answer": "sentence-transformers", "score": 0.8}

    cases = [{"question": "What does AegisRAG use for embeddings and vector search?", "expected_keywords": "sentence-transformers, faiss"}]
    report = run_dynamic_evaluation(cases, vs, qa)
    assert report["total"] == 1 and report["passed"] == 1 and report["accuracy"] == 1.0
    assert report["results"][0]["matched_keywords"] == ["sentence-transformers"]


def test_dynamic_evaluation_empty_cases():
    report = run_dynamic_evaluation([], VectorStore(), fake_qa)
    assert report["total"] == 0 and report["accuracy"] == 0.0 and "error" in report
