"""Pre-cache every model AegisRAG uses (run once, with internet, before first launch)."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from config import settings  # noqa: E402


def main() -> None:
    print(f"Downloading embeddings: {settings.EMBED_MODEL} ...", flush=True)
    from sentence_transformers import SentenceTransformer

    SentenceTransformer(settings.EMBED_MODEL)

    print(f"Downloading QA model: {settings.QA_MODEL} ...", flush=True)
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    AutoTokenizer.from_pretrained(settings.QA_MODEL)
    AutoModelForQuestionAnswering.from_pretrained(settings.QA_MODEL)

    print(f"Downloading faster-whisper: {settings.WHISPER_MODEL} ...", flush=True)
    from faster_whisper import WhisperModel

    WhisperModel(settings.WHISPER_MODEL, device="cpu", compute_type="int8")

    print("All models cached. AegisRAG can now run fully offline.", flush=True)


if __name__ == "__main__":
    main()
