"""Multimodal document ingestion: load, scan, PII-boundary chunk, redact."""

from __future__ import annotations

import bisect
import shutil
import tempfile
from pathlib import Path
from typing import Callable

from config import settings
from pii import find_pii_spans, redact_pii, scan_for_injection
from security import audit_log

SUPPORTED_EXTENSIONS = {
    ".txt",
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".mp4",
    ".avi",
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
VIDEO_EXTENSIONS = {".mp4", ".avi"}
MAX_FILE_BYTES = 50 * 1024 * 1024  # 50 MB

_WINDOWS_TESSERACT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
MAX_VIDEO_OCR_SAMPLES = 120  # cap frame-OCR work on long videos

ProgressCallback = Callable[[float, str], None]

_WHISPER_MODEL = None
_TESSERACT_CONFIGURED = False


class InjectionBlockedError(ValueError):
    """Raised when OCR/transcript content matches a prompt-injection pattern."""


class OCRUnavailableError(RuntimeError):
    """Raised when the Tesseract binary cannot be found."""


def resolve_tesseract_cmd(explicit: str | Path | None = None) -> str | None:
    """Find Tesseract: explicit arg, TESSERACT_CMD setting, PATH, then the Windows default."""
    for candidate in (explicit, settings.TESSERACT_CMD or None):
        if candidate and Path(candidate).exists():
            return str(candidate)
    found = shutil.which("tesseract")
    if found:
        return found
    if _WINDOWS_TESSERACT.exists():
        return str(_WINDOWS_TESSERACT)
    return None


def configure_tesseract(tesseract_cmd: str | Path | None = None) -> str | None:
    """Point pytesseract at the local Tesseract binary. Returns the path used (or None)."""
    global _TESSERACT_CONFIGURED
    import pytesseract

    cmd = resolve_tesseract_cmd(tesseract_cmd)
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd
    _TESSERACT_CONFIGURED = True
    return cmd


def get_whisper_model():
    """Lazy-load faster-whisper (CPU, int8). Call before NetworkGuard."""
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        from faster_whisper import WhisperModel

        _WHISPER_MODEL = WhisperModel(settings.WHISPER_MODEL, device="cpu", compute_type="int8")
    return _WHISPER_MODEL


def warm_multimodal_models() -> None:
    """Configure Tesseract + load Whisper before outbound network is blocked."""
    configure_tesseract()
    get_whisper_model()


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


def _ocr_image(image) -> str:
    import pytesseract

    if not _TESSERACT_CONFIGURED:
        configure_tesseract()
    try:
        return (pytesseract.image_to_string(image) or "").strip()
    except pytesseract.TesseractNotFoundError as exc:
        raise OCRUnavailableError(
            "Tesseract OCR is not installed or not on PATH. Install it or set TESSERACT_CMD."
        ) from exc


def load_image_file(
    path: str | Path,
    progress: ProgressCallback | None = None,
) -> str:
    from PIL import Image

    prog = progress or _noop_progress
    prog(0.2, "Running OCR on image (Tesseract)…")
    with Image.open(path) as img:
        text = _ocr_image(img.convert("RGB"))
    prog(0.9, "OCR complete")
    return text


def _extract_video_audio(path: Path, wav_path: Path) -> bool:
    try:
        from moviepy import VideoFileClip
    except ImportError:
        try:
            from moviepy.editor import VideoFileClip  # type: ignore
        except ImportError:
            return False

    clip = None
    try:
        clip = VideoFileClip(str(path))
        if clip.audio is None:
            return False
        clip.audio.write_audiofile(
            str(wav_path),
            fps=16000,
            nbytes=2,
            codec="pcm_s16le",
            logger=None,
        )
        return wav_path.exists() and wav_path.stat().st_size > 0
    except Exception:
        return False
    finally:
        if clip is not None:
            try:
                clip.close()
            except Exception:
                pass


def load_video_file(
    path: str | Path,
    progress: ProgressCallback | None = None,
    frame_interval_sec: float = 5.0,
) -> str:
    import cv2
    from PIL import Image

    prog = progress or _noop_progress
    p = Path(path)
    sections: list[str] = []

    prog(0.05, "Opening video for frame OCR…")
    if not _TESSERACT_CONFIGURED:
        configure_tesseract()

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {p.name}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = frame_count / fps if fps > 0 else 0.0
    interval_frames = max(1, int(fps * frame_interval_sec))
    if frame_count:
        interval_frames = max(interval_frames, frame_count // MAX_VIDEO_OCR_SAMPLES)

    ocr_parts: list[str] = []
    idx = 0
    sampled = 0
    est_samples = max(1, frame_count // interval_frames if frame_count else 1)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % interval_frames == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                block = _ocr_image(Image.fromarray(rgb)).strip()
                if block:
                    ts = idx / fps
                    ocr_parts.append(f"[frame @ {ts:.1f}s] {block}")
                sampled += 1
                frac = 0.05 + 0.45 * min(1.0, sampled / est_samples)
                prog(frac, f"OCR frame {sampled}/{est_samples}…")
            idx += 1
    finally:
        cap.release()
    if ocr_parts:
        sections.append("### Video Frame OCR\n" + "\n".join(ocr_parts))

    prog(0.55, "Extracting audio for Whisper…")
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "audio.wav"
        if _extract_video_audio(p, wav_path):
            prog(0.65, "Transcribing audio with faster-whisper (CPU, base/int8)…")
            model = get_whisper_model()
            segments, _info = model.transcribe(str(wav_path))
            transcript = " ".join(seg.text.strip() for seg in segments if seg.text).strip()
            if transcript:
                sections.append("### Video Audio Transcript\n" + transcript)
            prog(0.95, "Transcription complete")
        else:
            prog(0.9, "No audio track found — OCR only")

    if not sections:
        return ""
    return "\n\n".join(sections)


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
    if suffix in IMAGE_EXTENSIONS:
        return load_image_file(p, progress=progress)
    if suffix in VIDEO_EXTENSIONS:
        return load_video_file(p, progress=progress)
    raise ValueError(f"Unsupported file type: {suffix}")


def _span_covering(spans: list, offset: int, starts: list[int] | None = None):
    """Return the PII span that strictly contains ``offset`` (start < offset < end), else None."""
    if not spans:
        return None
    starts = starts if starts is not None else [s.start for s in spans]
    i = bisect.bisect_left(starts, offset) - 1  # last span starting before offset
    if i >= 0 and spans[i].start < offset < spans[i].end:
        return spans[i]
    return None


def chunk_text(text: str, chunk_size: int | None = None) -> list[str]:
    """
    Split text into overlapping chunks with PII-boundary awareness.

    A cut that would fall inside a PII entity is moved past the entity, and chunks
    never *start* inside one, so every entity appears whole in at least one chunk
    and can be redacted. Cuts prefer whitespace over mid-word. Span lookups use
    binary search, so large documents stay fast.
    """
    size = chunk_size or settings.CHUNK_SIZE
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]

    spans = find_pii_spans(text)
    starts = [s.start for s in spans]
    chunks: list[str] = []
    overlap = max(20, size // 10)
    start = 0
    n = len(text)

    while start < n:
        end = min(start + size, n)
        if end < n and not text[end].isspace():
            lo = start + int(size * 0.6)
            cut = max(text.rfind(" ", lo, end), text.rfind("\n", lo, end))
            if cut > start:
                end = cut
        covering = _span_covering(spans, end, starts)
        if covering is not None and end < n:
            end = min(covering.end, n)  # never split an entity
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        step = max(end - overlap, start + 1)
        covering_start = _span_covering(spans, step, starts)
        if covering_start is not None and covering_start.start >= start:
            # Don't start mid-entity: back up to its start, or move on if that makes no progress
            step = covering_start.start if covering_start.start > start else end
        start = step if step > start else end
    return chunks


def _guard_media_text(text: str, source: str, media: str) -> None:
    """Scan extracted text for prompt injection; raise + ledger on hit."""
    if scan_for_injection(text):
        audit_log(
            "malicious_injection_blocked",
            f"Blocked prompt injection in {media} extract from {source}",
            source=source,
            media=media,
        )
        raise InjectionBlockedError(
            f"Possible prompt injection detected in {media} content from '{source}'. "
            "Ingestion rejected."
        )


def _chunk_and_redact_counted(
    raw: str, chunk_size: int | None = None
) -> tuple[list[str], int, dict[str, int]]:
    """
    PII-boundary chunk the raw text, then redact each chunk.

    Returns (chunks, number of distinct PII entities in the source text, per-type counts).
    Counting uses the un-chunked text so overlapping chunks don't double count.
    """
    entities: dict[str, int] = {}
    spans = find_pii_spans(raw.strip())
    for span in spans:
        entities[span.name] = entities.get(span.name, 0) + 1
    raw_chunks = chunk_text(raw, chunk_size=chunk_size)
    chunks = [redact_pii(c, log=False).text for c in raw_chunks if c.strip()]
    return chunks, len(spans), entities


def _chunk_and_redact(raw: str, chunk_size: int | None = None) -> list[str]:
    """PII-boundary chunk on raw text, then redact each chunk."""
    return _chunk_and_redact_counted(raw, chunk_size)[0]


def _media_label(suffix: str) -> str:
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    return "pdf" if suffix == ".pdf" else "text"


def ingest_document(
    path: str | Path,
    chunk_size: int | None = None,
    progress: ProgressCallback | None = None,
    enforce_size_limit: bool = True,
    source_name: str | None = None,
) -> list[dict]:
    """
    Load a document, scan its text for injection, PII-boundary-chunk, redact,
    and return chunk records. ``source_name`` overrides the recorded file name
    (useful when the file on disk is a temporary copy).
    """
    prog = progress or _noop_progress
    p = Path(path)
    source = source_name or p.name
    if enforce_size_limit:
        validate_file_size(p)

    suffix = p.suffix.lower()
    prog(0.02, f"Loading {source}…")
    raw = load_document(p, progress=prog)

    prog(0.93, "Scanning for prompt injection…")
    _guard_media_text(raw, source, _media_label(suffix))

    prog(0.96, "PII-boundary chunking + redaction…")
    chunks, pii_count, entities = _chunk_and_redact_counted(raw, chunk_size=chunk_size)
    if pii_count:
        audit_log(
            "pii_redacted",
            f"Redacted {pii_count} PII entit{'y' if pii_count == 1 else 'ies'} while ingesting {source}",
            count=pii_count,
            entities=entities,
            source=source,
        )
    prog(1.0, f"Ready — {len(chunks)} chunk(s)")
    return [{"text": c, "source": source, "chunk_id": i} for i, c in enumerate(chunks)]


def ingest_text(
    text: str,
    source: str = "inline",
    chunk_size: int | None = None,
) -> list[dict]:
    """Ingest raw text with PII-boundary chunking then redaction."""
    chunks = _chunk_and_redact(text, chunk_size=chunk_size)
    return [{"text": c, "source": source, "chunk_id": i} for i, c in enumerate(chunks)]
