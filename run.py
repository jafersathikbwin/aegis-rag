"""Launch AegisRAG as a local web app (FastAPI + your default browser)."""

from __future__ import annotations

import os
import threading
import time
import urllib.request
import webbrowser

import uvicorn

HOST = "127.0.0.1"
PORT = int(os.environ.get("AEGIS_PORT", "8000"))
URL = f"http://{HOST}:{PORT}"


def _open_browser_when_ready(timeout: float = 300.0) -> None:
    """Wait for the server (models warm first), then open the default browser."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{URL}/metrics", timeout=2) as resp:
                if resp.status == 200:
                    print(f"AegisRAG: opening {URL}", flush=True)
                    webbrowser.open(URL)
                    return
        except Exception:  # noqa: BLE001 - retry until ready
            time.sleep(0.5)
    print(f"AegisRAG: server not ready after {timeout:.0f}s", flush=True)


if __name__ == "__main__":
    threading.Thread(target=_open_browser_when_ready, daemon=True).start()
    print(f"AegisRAG: starting server at {URL} (Ctrl+C to stop)", flush=True)
    # Blocks until Ctrl+C. Bound to loopback only.
    uvicorn.run("src.api:app", host=HOST, port=PORT, log_level="info", reload=False)
