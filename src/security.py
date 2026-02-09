"""NetworkGuard and the HMAC-chained audit ledger for AegisRAG."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import os
import secrets
import socket
import threading
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from config import ROOT, settings

AUDIT_LOG_PATH: Path = Path(settings.AUDIT_LOG) if settings.AUDIT_LOG else ROOT / ".aegis_audit.log"
_GENESIS_HASH = "0" * 64
_BLOCK_MSG = "Outbound network blocked by AegisRAG"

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
        # Create with owner-only permissions instead of tightening them afterwards.
        fd = os.open(kp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(key.hex())
    if key:
        _KEY_CACHE[log_path] = key
    return key


def _empty_metrics() -> dict[str, int]:
    return {"total_pii_redacted": 0, "total_network_blocks": 0, "total_injection_blocks": 0}


def _parse_record(line: str) -> dict[str, Any] | None:
    """Decode one ledger line; ``None`` if it is not a JSON object."""
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        return None
    return record if isinstance(record, dict) else None


def _apply_metrics(metrics: dict[str, int], ev: dict[str, Any]) -> None:
    et = ev.get("event_type", "")
    if et == "pii_redacted":
        try:
            metrics["total_pii_redacted"] += int(ev.get("count", 0) or 0)
        except (TypeError, ValueError):
            pass  # edited entry; verify_ledger reports it
    elif et == "network_blocked":
        metrics["total_network_blocks"] += 1
    elif et == "malicious_injection_blocked":
        metrics["total_injection_blocks"] += 1


def _scan(log_path: Path) -> dict[str, Any]:
    last, count, metrics = _GENESIS_HASH, 0, _empty_metrics()
    size = 0
    if log_path.exists():
        size = log_path.stat().st_size
        with log_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                ev = _parse_record(line.strip())
                if ev is None:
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
        head_path = _head_path(log_path)
        head_tmp = head_path.with_name(head_path.name + ".tmp")
        head_tmp.write_text(json.dumps(head), encoding="utf-8")
        os.replace(head_tmp, head_path)  # never leave a half-written head file
    return record


def _verify_uncached(log_path: Path) -> bool:
    key = _load_key(log_path, create=False)
    if key is None:
        return False  # log exists but the key is gone: cannot vouch for it
    expected_prev, count = _GENESIS_HASH, 0
    with log_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = _parse_record(line)
            if record is None:
                return False
            prev, stored = record.get("prev_hash"), record.get("current_hash")
            if not prev or not stored or prev != expected_prev:
                return False
            if not hmac.compare_digest(_mac(key, _canonical_payload(record)).encode(), str(stored).encode()):
                return False
            expected_prev = stored
            count += 1

    head_path = _head_path(log_path)
    if not head_path.exists():
        return count == 0
    try:
        head = _parse_record(head_path.read_text(encoding="utf-8"))
        if head is None:
            return False
        want = _mac(key, f"{head.get('count')}:{head.get('last_hash')}")
        if not hmac.compare_digest(want.encode(), str(head.get("mac", "")).encode()):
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

_TLS = threading.local()
_GUARD_LOCK = threading.RLock()
_GUARD_DEPTH = 0
_SAVED: dict[str, Any] = {}


def _host_is_loopback(host: Any) -> bool:
    if host is None:
        return True
    if isinstance(host, bytes):
        host = host.decode("utf-8", "ignore")
    host = str(host).strip().strip("[]").split("%")[0].lower()
    if host in ("", "localhost", "localhost.localdomain"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _address_is_loopback(address: Any) -> bool:
    if isinstance(address, (str, bytes)):  # AF_UNIX path
        return True
    try:
        return _host_is_loopback(address[0])
    except (TypeError, IndexError, KeyError):
        return False


def _url_is_loopback(url: Any) -> bool:
    url = getattr(url, "full_url", url)
    try:
        return _host_is_loopback(urlsplit(str(url)).hostname)
    except ValueError:
        return False


def _block(detail: str, **extra: Any) -> None:
    _TLS.count = getattr(_TLS, "count", 0) + 1
    audit_log("network_blocked", detail, **extra)
    raise PermissionError(_BLOCK_MSG)


def _install_patches() -> None:
    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex
    orig_sendto = socket.socket.sendto
    orig_create = socket.create_connection
    orig_getaddrinfo = socket.getaddrinfo
    orig_gethostbyname = socket.gethostbyname
    orig_urlopen = urllib.request.urlopen
    _SAVED.update(
        connect=orig_connect,
        connect_ex=orig_connect_ex,
        sendto=orig_sendto,
        create_connection=orig_create,
        getaddrinfo=orig_getaddrinfo,
        gethostbyname=orig_gethostbyname,
        urlopen=orig_urlopen,
    )

    def _connect(sock_self, address):  # noqa: ANN001
        if _address_is_loopback(address):
            return orig_connect(sock_self, address)
        _block(f"socket.connect blocked to {address}", address=str(address))

    def _connect_ex(sock_self, address):  # noqa: ANN001
        if _address_is_loopback(address):
            return orig_connect_ex(sock_self, address)
        _block(f"socket.connect_ex blocked to {address}", address=str(address))

    def _sendto(sock_self, *args):  # noqa: ANN001
        address = args[-1] if args else None
        if _address_is_loopback(address):
            return orig_sendto(sock_self, *args)
        _block(f"socket.sendto blocked to {address}", address=str(address))

    def _create_connection(address, *args, **kwargs):  # noqa: ANN001
        if _address_is_loopback(address):
            return orig_create(address, *args, **kwargs)
        _block(f"create_connection blocked to {address}", address=str(address))

    def _getaddrinfo(host, *args, **kwargs):  # noqa: ANN001
        if _host_is_loopback(host):
            return orig_getaddrinfo(host, *args, **kwargs)
        _block(f"DNS lookup blocked for {host}", host=str(host))

    def _gethostbyname(host):  # noqa: ANN001
        if _host_is_loopback(host):
            return orig_gethostbyname(host)
        _block(f"DNS lookup blocked for {host}", host=str(host))

    def _urlopen(url, *args, **kwargs):  # noqa: ANN001
        if _url_is_loopback(url):
            return orig_urlopen(url, *args, **kwargs)
        _block(f"urlopen blocked for {getattr(url, 'full_url', url)}", url=str(url))

    socket.socket.connect = _connect  # type: ignore[method-assign]
    socket.socket.connect_ex = _connect_ex  # type: ignore[method-assign]
    socket.socket.sendto = _sendto  # type: ignore[method-assign]
    socket.create_connection = _create_connection  # type: ignore[assignment]
    socket.getaddrinfo = _getaddrinfo  # type: ignore[assignment]
    socket.gethostbyname = _gethostbyname  # type: ignore[assignment]
    urllib.request.urlopen = _urlopen  # type: ignore[assignment]

    # requests wraps PermissionError (an OSError) as ConnectionError, so also
    # intercept Session.request to raise the PermissionError directly.
    try:
        import requests.sessions as req_sessions

        orig_request = req_sessions.Session.request
        _SAVED["session_request"] = orig_request

        def _session_request(session_self, method, url, *args, **kwargs):  # noqa: ANN001
            if _url_is_loopback(url):
                return orig_request(session_self, method, url, *args, **kwargs)
            _block(f"requests blocked for {method} {url}", url=str(url))

        req_sessions.Session.request = _session_request  # type: ignore[method-assign]
    except ImportError:
        _SAVED.pop("session_request", None)


def _remove_patches() -> None:
    socket.socket.connect = _SAVED["connect"]  # type: ignore[method-assign]
    socket.socket.connect_ex = _SAVED["connect_ex"]  # type: ignore[method-assign]
    socket.socket.sendto = _SAVED["sendto"]  # type: ignore[method-assign]
    socket.create_connection = _SAVED["create_connection"]  # type: ignore[assignment]
    socket.getaddrinfo = _SAVED["getaddrinfo"]  # type: ignore[assignment]
    socket.gethostbyname = _SAVED["gethostbyname"]  # type: ignore[assignment]
    urllib.request.urlopen = _SAVED["urlopen"]  # type: ignore[assignment]
    if "session_request" in _SAVED:
        import requests.sessions as req_sessions

        req_sessions.Session.request = _SAVED["session_request"]  # type: ignore[method-assign]
    _SAVED.clear()


class NetworkGuard:
    """
    Context manager that blocks non-loopback network access (see notes above).

    Re-entrant and safe with concurrent requests: patches are installed by the
    first active guard and removed when the last one exits. ``blocked`` is the
    number of attempts refused in the *current thread* since entering.
    """

    def __init__(self) -> None:
        self._start = 0

    @property
    def blocked(self) -> int:
        return getattr(_TLS, "count", 0) - self._start

    def __enter__(self) -> "NetworkGuard":
        global _GUARD_DEPTH
        with _GUARD_LOCK:
            if _GUARD_DEPTH == 0:
                _install_patches()
            _GUARD_DEPTH += 1
        self._start = getattr(_TLS, "count", 0)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # noqa: ANN001
        global _GUARD_DEPTH
        with _GUARD_LOCK:
            _GUARD_DEPTH -= 1
            if _GUARD_DEPTH == 0:
                _remove_patches()
