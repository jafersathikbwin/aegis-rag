# AegisRAG

A local, privacy-first Retrieval-Augmented Generation (RAG) web app. Upload documents, ask questions, and get answers **extracted from your own files** by models that run on your machine. Sensitive data is redacted before it is indexed, and every security-relevant event is written to a tamper-evident audit log.

It runs as a small FastAPI server on `127.0.0.1` and opens in your normal browser. No desktop wrapper, no CDN assets, no cloud calls once the models are cached.

## Features

- **Local models only:** embeddings (`all-MiniLM-L6-v2`), extractive QA (`deepset/roberta-base-squad2`), speech-to-text (`faster-whisper`) and OCR (Tesseract).
- **Answers with provenance:** each question is run against the top-matching chunks separately; the answer comes from the most confident chunk, and the UI shows every source passage, its similarity and which one was used. Weak or "no answer" results are flagged **low confidence** instead of being shown as fact.
- **PII redaction before indexing:** emails, phone numbers (US/IN), SSNs, credit cards (Luhn-validated), IPv4, Aadhaar and PAN. Chunk boundaries are extended so an entity is never split across chunks. Questions are redacted too.
- **Prompt-injection screening** of every ingested file (text, PDF, image/OCR, video/transcript).
- **Raw uploads are never stored.** Files are processed in a temporary folder that is deleted immediately; only redacted chunks are indexed.
- **Persistent index** under `data/index/`; re-uploading a file replaces its old chunks; documents can be removed individually.
- **NetworkGuard:** while questions and ingestion run, outbound (non-loopback) sockets, DNS lookups, `urllib` and `requests` are refused and each attempt is logged.
- **Keyed audit ledger:** JSON-lines log where each entry is chained with HMAC-SHA256; edits, forged chains and truncation are detected.
- **Local-only server hardening:** Host/Origin checks (blocks DNS-rebinding and cross-site requests from other web pages), a strict Content-Security-Policy, and a fully self-contained UI.
- **Multimodal ingestion:** `.txt`, `.pdf` (text layer), `.png/.jpg/.jpeg` (OCR), `.mp4/.avi` (frame OCR + audio transcript).

## Requirements

- Python **3.10 – 3.12** recommended
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) for image/video OCR (on `PATH`, or set `TESSERACT_CMD`)
- FFmpeg is pulled in by `moviepy` for video audio extraction
- Internet access **once**, to download models (see step 3)

## Setup

```bash
git clone <your-repo-url> && cd AegisRAG
python -m venv venv
# Windows:  venv\Scripts\activate        macOS/Linux:  source venv/bin/activate
pip install -r requirements.txt
# optional, faster search on very large indexes:
pip install -r requirements-optional.txt
```

3. Download the models once (afterwards the app needs no network):

```bash
python scripts/download_models.py
```

4. Run:

```bash
python run.py
```

This starts the server and opens `http://127.0.0.1:8000` in your browser. Press `Ctrl+C` in the terminal to stop it. Set `AEGIS_PORT` to use a different port.

## Configuration

Copy `.env.example` to `.env` and edit. All values are optional.

| Variable | Default | Purpose |
|----------|---------|---------|
| `CHUNK_SIZE` | `500` | Characters per chunk |
| `TOP_K` | `3` | Chunks retrieved per question |
| `MIN_RETRIEVAL_SCORE` | `0.10` | Minimum similarity for a chunk to be used |
| `MIN_ANSWER_SCORE` | `0.05` | Minimum QA confidence to present an answer |
| `EMBED_MODEL` / `QA_MODEL` / `WHISPER_MODEL` | see `.env.example` | Local models |
| `TESSERACT_CMD` | auto | Path to the Tesseract binary |
| `DATA_DIR` / `AUDIT_LOG` | `./data` / `./.aegis_audit.log` | Storage locations |
| `AEGIS_AUDIT_KEY` | key file next to the log | HMAC key for the audit ledger |
| `ALLOWED_HOSTS` | `127.0.0.1,localhost,::1` | Accepted Host/Origin names |

## Testing

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests use a fake embedder and fake QA model, so they need no model downloads. API tests are skipped automatically if `fastapi`/`httpx` are missing.

## Project layout

```
run.py                  launcher (server + browser)
src/api.py              FastAPI app, middleware, endpoints
src/ingestion.py        loaders (txt/pdf/OCR/video), PII-aware chunking
src/pii.py              PII redaction + injection scanner
src/security.py         NetworkGuard + HMAC audit ledger
src/vector_store.py     persistent vector index
src/evaluation.py       retrieval + extractive QA, evaluation helper
static/                 self-contained UI (index.html, app.css, app.js)
scripts/download_models.py
tests/
```

## Security notes and limitations

Please read these before relying on AegisRAG with sensitive data.

- **NetworkGuard is a tripwire, not a sandbox.** It covers Python's socket, DNS, `urllib` and `requests` layers. Native extensions and subprocesses can bypass it. For real isolation, also run without network access (firewall rule or `docker run --network none`) after the models are cached.
- **The first run needs the network** to download models; `scripts/download_models.py` does this explicitly.
- **PII detection is pattern-based.** It catches the seven listed formats, not names, addresses, or free-text identifiers, and can miss unusual formats or produce false positives. Redaction applies to what is *indexed*; the original file is not kept, but you remain responsible for what you upload.
- **The index and audit log are stored unencrypted** on disk (`data/`, `.aegis_audit.log*`). Use full-disk encryption for sensitive deployments.
- **Audit ledger:** tampering is detected via HMAC, but the default key is stored next to the log. Set `AEGIS_AUDIT_KEY` and keep it elsewhere if an attacker could read your project folder. Single-process use only.
- **Injection screening is heuristic.** It blocks well-known phrases (and may occasionally reject a legitimate document that quotes them). Because answers are *extracted* spans rather than generated text, injection impact is limited, but not zero.
- **Extractive QA** can only quote your documents; it does not summarise or reason across passages.
- **Scanned PDFs** (image-only) are not OCR'd; export pages as images instead.
- **No user accounts.** The server binds to loopback and rejects foreign Host/Origin headers, but anyone with access to your machine session can use it.
- Uploading a file with the same name as an existing one **replaces** it.
