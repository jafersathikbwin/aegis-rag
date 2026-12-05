<div align="center">

# AegisRAG

**A local, privacy-first document Q&A app. Upload files, ask questions, and get answers with sources, while PII is redacted before indexing and security events go to a tamper-evident audit log.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE) ![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB?style=flat-square&logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white) ![On-device answers](https://img.shields.io/badge/Answers-extracted%20on--device-2ea44f?style=flat-square) ![Tests](https://img.shields.io/badge/Tests-pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white)

[Overview](#overview) · [Features](#features) · [Architecture](#architecture) · [Getting Started](#getting-started) · [Usage](#usage) · [Limitations](#security-notes-and-limitations)

</div>

---

## Overview

AegisRAG is a Retrieval-Augmented Generation (RAG) web app for sensitive documents. Upload a file, ask a question, and receive an answer **extracted from your own files** by models that run on your machine.

It runs as a small FastAPI server on `127.0.0.1` and opens in your normal browser. The interface loads no CDN assets, and no cloud service is called to answer questions.

## Features

| Capability | Details |
|---|---|
| **Local models** | Sentence embeddings, extractive question answering, speech-to-text (faster-whisper) and OCR (Tesseract). |
| **Answers with sources** | Each retrieved chunk is queried separately and the most confident answer wins. The UI shows every source passage with its scores, and weak results are flagged as low confidence. |
| **PII redaction before indexing** | Email addresses, phone numbers (US and India), SSNs, credit cards (Luhn-checked), IPv4 addresses, Aadhaar and PAN. Chunk boundaries avoid splitting these values, and questions are redacted too. |
| **Prompt-injection screening** | Text extracted from every uploaded file is screened before it is indexed. |
| **No stored uploads** | Files are processed in a temporary folder that is then deleted. Only redacted chunks are indexed. |
| **Persistent index** | Re-uploading a file replaces its chunks, and documents can be removed one at a time. |
| **NetworkGuard** | Blocks and logs outbound connections made through Python while questions and uploads are processed. |
| **Keyed audit ledger** | HMAC-SHA256 chained JSON lines that expose edits, forged chains and truncation. |
| **Local server hardening** | Host checks, same-origin enforcement for write requests and a strict Content-Security-Policy. |
| **Supported files** | `.txt`, `.pdf` (text layer), `.png`, `.jpg`, `.jpeg` (OCR), `.mp4`, `.avi` (frame OCR and audio transcript). Upload limit: 50 MB. |

<!--
SCREENSHOTS: add your own images to docs/images/, then remove the comment markers
around this block. Suggested images (capture them from the running app):

## Screenshots

| Answer with sources | Upload, documents and security metrics |
|---|---|
| <img src="docs/images/answer-with-sources.png" alt="AegisRAG answering a question with source passages and scores"> | <img src="docs/images/sidebar-metrics.png" alt="AegisRAG sidebar showing uploaded documents and security counters"> |
-->

## Tech Stack

| Area | Tools |
|---|---|
| Server | Python, FastAPI, Uvicorn, pydantic-settings |
| Retrieval | sentence-transformers (`all-MiniLM-L6-v2`), NumPy index, optional FAISS |
| Answering | Transformers (`deepset/roberta-base-squad2`) |
| Ingestion | pypdf, Pillow, pytesseract, OpenCV, MoviePy, faster-whisper |
| Frontend | HTML, CSS, vanilla JavaScript |
| Tests | pytest |

## Architecture

```mermaid
flowchart TD
  subgraph Ingest
    A[Upload] --> B[Load text] --> C[Injection scan] --> D[PII-aware chunking] --> E[Redaction] --> F[Embeddings] --> G[(Vector index)]
  end
  subgraph Ask
    Q[Question] --> R[Redaction] --> T[Top-k retrieval] --> X[Extractive QA per chunk] --> Y[Best answer and sources]
  end
  G -.-> T
```

### Project Structure

```text
run.py                      launcher (server and browser)
src/api.py                  FastAPI app, middleware, endpoints
src/config.py               settings from environment variables or .env
src/ingestion.py            loaders (text, PDF, image, video) and chunking
src/pii.py                  PII redaction and injection scanner
src/security.py             NetworkGuard and audit ledger
src/vector_store.py         persistent vector index
src/faiss_compat.py         NumPy fallback when FAISS is not installed
src/evaluation.py           retrieval, extractive QA and evaluation helper
static/                     web UI
scripts/download_models.py  one-time model download
tests/                      pytest suite
```

## Getting Started

### Prerequisites

- Python 3.10 to 3.12 (recommended)
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) for images and video (on `PATH`, or set `TESSERACT_CMD`)
- Internet access for the first model download

### Installation

```bash
git clone https://github.com/jafersathikbwin/aegis-rag.git
cd aegis-rag
python -m venv venv
# Windows: venv\Scripts\activate     macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-optional.txt   # optional FAISS backend
python scripts/download_models.py
```

### Configuration

Copy `.env.example` to `.env` and edit it. All values are optional.

| Variable | Default | Purpose |
|---|---|---|
| `AEGIS_PORT` | `8000` | Server port |
| `CHUNK_SIZE` | `500` | Characters per chunk (50 to 5000) |
| `TOP_K` | `3` | Chunks retrieved per question (1 to 20) |
| `MIN_RETRIEVAL_SCORE` | `0.10` | Minimum similarity for a chunk to be used |
| `MIN_ANSWER_SCORE` | `0.05` | Minimum QA confidence to present an answer |
| `EMBED_MODEL` | `all-MiniLM-L6-v2` | Embedding model |
| `QA_MODEL` | `deepset/roberta-base-squad2` | Question-answering model |
| `WHISPER_MODEL` | `base` | Speech-to-text model |
| `TESSERACT_CMD` | auto-detect | Path to the Tesseract binary |
| `DATA_DIR` | `data/` in the project | Index location |
| `AUDIT_LOG` | `.aegis_audit.log` in the project | Audit log location |
| `AEGIS_AUDIT_KEY` | key file next to the log | HMAC key for the ledger |
| `ALLOWED_HOSTS` | `127.0.0.1,localhost,::1` | Accepted Host names |

> If you change `EMBED_MODEL` to a model with a different vector size, clear the database and upload your files again.

## Usage

```bash
python run.py
```

The server starts and opens `http://127.0.0.1:8000` in your browser (or the port set in `AEGIS_PORT`). Upload a file from the sidebar, then ask a question. Press `Ctrl+C` in the terminal to stop.

### API Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/chat` | Ask a question: `{"message": "..."}` |
| `POST` | `/ingest` | Upload a file (multipart field `file`) |
| `GET` | `/documents` | List indexed documents |
| `DELETE` | `/documents/{name}` | Remove one document |
| `GET` | `/metrics` | Counters and ledger status |
| `POST` | `/clear` | Delete the whole index |

## Testing

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests use a fake embedder and fake QA model, so they do not download models. API tests are skipped if FastAPI or httpx is missing.

## Security Notes and Limitations

- **NetworkGuard is a tripwire, not a sandbox.** Native extensions and subprocesses can bypass it. For real isolation, use a firewall rule or run without network access once models are cached.
- **PII detection is pattern-based.** It does not detect names, addresses or free-text identifiers, and it can miss unusual formats or report false positives.
- **File names are not redacted.** They are stored in the index and audit log as uploaded.
- **The index and audit log are not encrypted.** Use full-disk encryption for sensitive data.
- **Audit key:** by default it is stored next to the log. Set `AEGIS_AUDIT_KEY` and keep it elsewhere if others can read the project folder. The ledger assumes a single process.
- **Injection screening is heuristic** and may reject a legitimate document that quotes a blocked phrase.
- **Extractive QA** quotes your documents; it does not summarise or reason across passages.
- **Scanned PDFs** are not OCR'd. Export the pages as images instead.
- **No user accounts.** Anyone with access to your machine session can use the app.

## License

Released under the [MIT License](LICENSE).

## Author

**Jafer Sathik B** · [@jafersathikbwin](https://github.com/jafersathikbwin)
