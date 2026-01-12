"""HMAC-chained audit ledger for AegisRAG."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import ROOT, settings

AUDIT_LOG_PATH: Path = Path(settings.AUDIT_LOG) if settings.AUDIT_LOG else ROOT / ".aegis_audit.log"
_GENESIS_HASH = "0" * 64
# ---------------------------------------------------------------------------
# Audit ledger
#
# Every entry carries prev_hash and current_hash = HMAC-SHA256(key, entry).
# Because the chain is keyed, someone who edits the log cannot simply recompute
# it; a small ".head" file (count + last hash, also MACed) detects truncation.
# The key lives in "<log>.key" unless AEGIS_AUDIT_KEY is set. For stronger
# guarantees keep the key outside the machine/user that can write the log.
# ---------------------------------------------------------------------------

_LOCK = threading.RLock()
_STATE: dict[Path, dict[str, Any]] = {}
_KEY_CACHE: dict[Path, bytes] = {}
_VERIFY_CACHE: dict[Path, tuple[tuple[int, int, int], bool]] = {}


def _canonical_payload(record: dict[str, Any]) -> str:
    """Stable JSON for hashing (excludes current_hash)."""
    payload = {k: v for k, v in record.items() if k != "current_hash"}
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def _mac(key: bytes, text: str) -> str:
    return hmac.new(key, text.encode("utf-8"), hashlib.sha256).hexdigest()


def _key_path(log_path: Path) -> Path:
    return log_path.with_name(log_path.name + ".key")


def _head_path(log_path: Path) -> Path:
    return log_path.with_name(log_path.name + ".head")


def _load_key(log_path: Path, *, create: bool) -> bytes | None:
    if settings.AEGIS_AUDIT_KEY:
        return settings.AEGIS_AUDIT_KEY.encode("utf-8")
    cached = _KEY_CACHE.get(log_path)
    if cached:
        return cached
    kp = _key_path(log_path)
    key: bytes | None = None
    if kp.exists():
        try:
            key = bytes.fromhex(kp.read_text(encoding="utf-8").strip())
        except ValueError:
            key = None
    if key is None and create:
        key = secrets.token_bytes(32)
        kp.parent.mkdir(parents=True, exist_ok=True)
        kp.write_text(key.hex(), encoding="utf-8")
        try:
            os.chmod(kp, 0o600)
        except OSError:
            pass
    if key:
        _KEY_CACHE[log_path] = key
    return key


def _empty_metrics() -> dict[str, int]:
    return {"total_pii_redacted": 0, "total_network_blocks": 0, "total_injection_blocks": 0}


def _apply_metrics(metrics: dict[str, int], ev: dict[str, Any]) -> None:
    et = ev.get("event_type", "")
    if et == "pii_redacted":
        metrics["total_pii_redacted"] += int(ev.get("count", 0) or 0)
    elif et == "network_blocked":
        metrics["total_network_blocks"] += 1
    elif et == "malicious_injection_blocked":
        metrics["total_injection_blocks"] += 1


def _scan(log_path: Path) -> dict[str, Any]:
    last, count, metrics = _GENESIS_HASH, 0, _empty_metrics()
    size = 0
    if log_path.exists():
        size = log_path.stat().st_size
        with log_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                last = ev.get("current_hash") or last
                count += 1
                _apply_metrics(metrics, ev)
    return {"last": last, "count": count, "metrics": metrics, "size": size}


def _state(log_path: Path) -> dict[str, Any]:
    """Cached (last hash, count, metrics); rebuilt if the file changed under us."""
    size = log_path.stat().st_size if log_path.exists() else 0
    st = _STATE.get(log_path)
    if st is None or st["size"] != size:
        st = _scan(log_path)
        _STATE[log_path] = st
    return st


def audit_log(event_type: str, detail: str, **extra: Any) -> dict[str, Any]:
    """Append a keyed, hash-chained JSON event to the audit log (thread-safe)."""
    log_path = AUDIT_LOG_PATH
    with _LOCK:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        key = _load_key(log_path, create=True)
        assert key is not None
        st = _state(log_path)
        record: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            "detail": detail,
            **extra,
            "prev_hash": st["last"],
        }
        record["current_hash"] = _mac(key, _canonical_payload(record))
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")

        st["last"] = record["current_hash"]
        st["count"] += 1
        st["size"] = log_path.stat().st_size
        _apply_metrics(st["metrics"], record)

        head = {
            "count": st["count"],
            "last_hash": st["last"],
            "mac": _mac(key, f"{st['count']}:{st['last']}"),
        }
        _head_path(log_path).write_text(json.dumps(head), encoding="utf-8")
    return record


def _verify_uncached(log_path: Path) -> bool:
    key = _load_key(log_path, create=False)
    if key is None:
        return False  # log exists but the key is gone: cannot vouch for it
    expected_prev, count = _GENESIS_HASH, 0
    with log_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                return False
            prev, stored = record.get("prev_hash"), record.get("current_hash")
            if not prev or not stored or prev != expected_prev:
                return False
            if not hmac.compare_digest(_mac(key, _canonical_payload(record)), str(stored)):
                return False
            expected_prev = stored
            count += 1

    head_path = _head_path(log_path)
    if not head_path.exists():
        return count == 0
    try:
        head = json.loads(head_path.read_text(encoding="utf-8"))
        want = _mac(key, f"{head.get('count')}:{head.get('last_hash')}")
        if not hmac.compare_digest(want, str(head.get("mac", ""))):
            return False
        return head.get("count") == count and head.get("last_hash") == expected_prev
    except (OSError, ValueError):
        return False


def verify_ledger(path: Path | None = None) -> bool:
    """
    Verify the HMAC chain, detect edits and tail truncation.

    Results are cached until the log or head file changes, so polling is cheap.
    """
    log_path = path or AUDIT_LOG_PATH
    with _LOCK:
        if not log_path.exists():
            return True
        head = _head_path(log_path)
        st = log_path.stat()
        stamp = (st.st_size, st.st_mtime_ns, head.stat().st_mtime_ns if head.exists() else 0)
        cached = _VERIFY_CACHE.get(log_path)
        if cached and cached[0] == stamp:
            return cached[1]
        result = _verify_uncached(log_path)
        _VERIFY_CACHE[log_path] = (stamp, result)
        return result


def read_audit_events(limit: int | None = None) -> list[dict[str, Any]]:
    """Read audit events from the log file (oldest first)."""
    if not AUDIT_LOG_PATH.exists():
        return []
    events: list[dict[str, Any]] = []
    with _LOCK, AUDIT_LOG_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events[-limit:] if limit is not None else events


def audit_metrics() -> dict[str, int]:
    """PII / network-block / injection-block totals (incrementally cached)."""
    with _LOCK:
        return dict(_state(AUDIT_LOG_PATH)["metrics"])


# ---------------------------------------------------------------------------
# NetworkGuard
#
# A best-effort, in-process tripwire: while active it refuses non-loopback
# connections made through Python's socket / urllib / requests layers and DNS
# lookups, and records each attempt in the ledger. It is NOT a sandbox (native
# extensions or subprocesses can bypass it). For hard isolation also run the
# app with no network (firewall rule, container ``--network none``).
# ---------------------------------------------------------------------------
