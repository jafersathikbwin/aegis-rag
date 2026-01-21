"""Document ingestion: load, chunk and redact."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from config import settings
from pii import redact_pii

SUPPORTED_EXTENSIONS = {
    ".txt",
    ".pdf",
}

MAX_FILE_BYTES = 50 * 1024 * 1024  # 50 MB

ProgressCallback = Callable[[float, str], None]


def _noop_progress(frac: float, msg: str) -> None:
    return None


def validate_file_size(path: str | Path, max_bytes: int = MAX_FILE_BYTES) -> None:
    """Raise ValueError if file exceeds the configured size limit."""
    p = Path(path)
    size = p.stat().st_size
    if size > max_bytes:
        mb = size / (1024 * 1024)
        limit_mb = max_bytes / (1024 * 1024)
        raise ValueError(
            f"File '{p.name}' is {mb:.1f} MB — exceeds the {limit_mb:.0f} MB limit."
        )


def load_text_file(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8", errors="replace")


def load_pdf_file(path: str | Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    parts: list[str] = []
    for page in reader.pages:
        parts.append(page.extract_text() or "")
    return "\n".join(parts)


def load_document(
    path: str | Path,
    progress: ProgressCallback | None = None,
) -> str:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {suffix}. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    if suffix == ".txt":
        return load_text_file(p)
    if suffix == ".pdf":
        return load_pdf_file(p)
    raise ValueError(f"Unsupported file type: {suffix}")


def chunk_text(text: str, chunk_size: int | None = None) -> list[str]:
    """Split text into overlapping chunks."""
    size = chunk_size or settings.CHUNK_SIZE
    text = text.strip()
    if not text:
        return []
    overlap = max(20, size // 10)
    step = max(1, size - overlap)
    return [text[i : i + size].strip() for i in range(0, len(text), step)]


def _chunk_and_redact(raw: str, chunk_size: int | None = None) -> list[str]:
    """Chunk raw text, then redact each chunk."""
    return [redact_pii(c).text for c in chunk_text(raw, chunk_size=chunk_size) if c]


def ingest_text(
    text: str,
    source: str = "inline",
    chunk_size: int | None = None,
) -> list[dict]:
    """Ingest raw text: chunk, then redact."""
    chunks = _chunk_and_redact(text, chunk_size=chunk_size)
    return [{"text": c, "source": source, "chunk_id": i} for i, c in enumerate(chunks)]
