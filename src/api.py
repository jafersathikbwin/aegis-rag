"""AegisRAG FastAPI server - chat, ingest, documents, metrics + static UI."""

from __future__ import annotations

import logging
import re
import sys
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

# Ensure `src/` is importable the same way as the other modules
_SRC = Path(__file__).resolve().parent
_ROOT = _SRC.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import settings
from evaluation import answer_question, get_qa_pipeline
from ingestion import (
    MAX_FILE_BYTES,
    SUPPORTED_EXTENSIONS,
    InjectionBlockedError,
    OCRUnavailableError,
    configure_tesseract,
    ingest_document,
    warm_multimodal_models,
)
from security import NetworkGuard, audit_log, audit_metrics, verify_ledger
from vector_store import EmbeddingMismatchError, get_embed_model, store

logger = logging.getLogger("aegisrag")

_STATIC = _ROOT / "static"
_ingest_lock = threading.Lock()  # one ingestion at a time (CPU/RAM heavy)

_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Warm local models (the only step that may touch the network) and load the saved index."""
    cmd = configure_tesseract()
    print(f"AegisRAG: Tesseract -> {cmd or 'NOT FOUND (image/video OCR disabled)'}", flush=True)
    print("AegisRAG: warming embedding model...", flush=True)
    get_embed_model()
    print("AegisRAG: warming QA pipeline...", flush=True)
    get_qa_pipeline()
    print("AegisRAG: warming faster-whisper (CPU/int8)...", flush=True)
    try:
        warm_multimodal_models()
    except Exception as exc:  # noqa: BLE001 - text/PDF still work without audio models
        print(f"AegisRAG: WARNING - multimodal warm-up failed: {exc}", flush=True)
    loaded = store.load()
    print(f"AegisRAG: restored {loaded} chunk(s) from disk", flush=True)
    print("AegisRAG: ready", flush=True)
    yield


# The interactive API docs load assets from a CDN, so they are disabled.
app = FastAPI(
    title="AegisRAG",
    version="2.1.0",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


def _hostname(value: str) -> str:
    try:
        return (urlsplit(value if "//" in value else "//" + value).hostname or "").lower()
    except ValueError:
        return ""


@app.middleware("http")
async def local_only_guard(request: Request, call_next):
    """
    Reject DNS-rebinding (unexpected Host) and cross-site writes (unexpected Origin),
    so a web page in your browser cannot drive or wipe this local server.
    """
    host = request.headers.get("host", "")
    if _hostname(host) not in settings.allowed_hosts:
        return JSONResponse({"detail": "Host not allowed"}, status_code=403)
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        # Same host *and* port: another app on localhost must not drive this one.
        if origin is not None and urlsplit(origin).netloc.lower() != host.lower():
            return JSONResponse({"detail": "Cross-origin request blocked"}, status_code=403)

    response = await call_next(request)
    response.headers["Content-Security-Policy"] = _CSP
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    return response


if _STATIC.exists():
    app.mount("/static", StaticFiles(directory=str(_STATIC)), name="static")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)


class SourceInfo(BaseModel):
    source: str
    chunk_id: int | None = None
    score: float | None = None
    answer_score: float | None = None
    excerpt: str = ""
    used: bool = False


class ChatResponse(BaseModel):
    answer: str
    confident: bool
    confidence: float
    sources: list[SourceInfo]
    pii_redacted: int
    network_guard_active: bool
    network_attempts_blocked: int


def _safe_filename(name: str | None) -> str:
    """Strip any directory part (both separators) and control characters."""
    base = re.split(r"[\\/]", name or "")[-1]
    return re.sub(r"[\x00-\x1f]", "", base).strip()


@app.get("/")
def index():
    index_path = _STATIC / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="static/index.html missing")
    return FileResponse(index_path)


@app.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest):
    message = body.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Empty message")

    if not store.documents:
        return ChatResponse(
            answer="I don't have any documents yet. Upload a file from the sidebar, then ask again.",
            confident=False,
            confidence=0.0,
            sources=[],
            pii_redacted=0,
            network_guard_active=False,
            network_attempts_blocked=0,
        )

    try:
        with NetworkGuard() as guard:
            result = answer_question(message)
    except EmbeddingMismatchError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    audit_log(
        "chat_query",
        "Processed secure chat query",
        query_len=len(message),
        confident=bool(result.get("confident")),
    )

    return ChatResponse(
        answer=result.get("answer") or "",
        confident=bool(result.get("confident")),
        confidence=float(result.get("score") or 0.0),
        sources=[SourceInfo(**s) for s in (result.get("sources") or [])],
        pii_redacted=int(result.get("pii_redacted") or 0),
        network_guard_active=True,
        network_attempts_blocked=guard.blocked,
    )


@app.post("/ingest")
def ingest(file: UploadFile = File(...)):
    filename = _safe_filename(file.filename)
    if not filename:
        raise HTTPException(status_code=400, detail="No file uploaded")

    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported type '{suffix}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    data = file.file.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail=f"File is larger than the {MAX_FILE_BYTES // (1024 * 1024)} MB limit")

    # The raw upload only ever exists in a temp dir that is deleted when we are done,
    # so unredacted content is never kept on disk.
    with tempfile.TemporaryDirectory(prefix="aegis_") as tmp:
        tmp_path = Path(tmp) / f"upload{suffix}"
        tmp_path.write_bytes(data)
        del data
        try:
            with _ingest_lock, NetworkGuard():
                docs = ingest_document(tmp_path, source_name=filename)
                if not docs:
                    hint = " (scanned PDFs need OCR, which is not applied to PDFs)" if suffix == ".pdf" else ""
                    raise HTTPException(status_code=422, detail=f"No extractable text in '{filename}'{hint}")
                n = store.add_documents(docs)
        except InjectionBlockedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except OCRUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            # Library errors can expose local paths, so keep the details server-side.
            logger.exception("Ingestion failed")
            raise HTTPException(status_code=500, detail="Ingestion failed. See the server log.") from exc

    audit_log("ingestion", f"Ingested {filename}", chunks=n, source=filename, media=suffix)
    return {
        "ok": True,
        "filename": filename,
        "chunks": n,
        "index_size": len(store.documents),
        "message": f"Ingested {filename} - {n} chunk(s)",
    }


@app.get("/documents")
def documents():
    return {"documents": store.list_sources()}


@app.delete("/documents/{name}")
def delete_document(name: str):
    removed = store.remove_source(name)
    if not removed:
        raise HTTPException(status_code=404, detail="Document not found")
    audit_log("document_removed", f"Removed {name}", source=name, chunks=removed)
    return {"ok": True, "removed_chunks": removed, "indexed_chunks": len(store.documents)}


@app.get("/metrics")
def metrics():
    m = audit_metrics()
    return {
        "total_pii_redacted": m.get("total_pii_redacted", 0),
        "total_network_blocks": m.get("total_network_blocks", 0),
        "total_injection_blocks": m.get("total_injection_blocks", 0),
        "indexed_chunks": len(store.documents),
        "indexed_documents": len(store.list_sources()),
        "ledger_valid": verify_ledger(),
    }


@app.post("/clear")
def clear_db():
    store.clear()
    audit_log("clear_database", "Knowledge base cleared")
    return {"ok": True, "indexed_chunks": 0}
