"""NetworkGuard + keyed audit ledger tests."""

from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest
import requests

import security as security_mod
from security import NetworkGuard, audit_log, audit_metrics, verify_ledger


def test_network_guard_blocks_requests_get():
    with NetworkGuard() as guard:
        with pytest.raises(PermissionError, match="Outbound network blocked by AegisRAG"):
            requests.get("http://google.com", timeout=2)
    assert guard.blocked == 1


def test_network_guard_blocks_raw_sockets_and_dns():
    with NetworkGuard() as guard:
        with pytest.raises(PermissionError):
            socket.create_connection(("example.com", 80), timeout=1)
        with pytest.raises(PermissionError):
            socket.getaddrinfo("example.com", 80)
        s = socket.socket()
        try:
            with pytest.raises(PermissionError):
                s.connect(("93.184.216.34", 80))
        finally:
            s.close()
    assert guard.blocked == 3


def test_network_guard_allows_loopback():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    try:
        with NetworkGuard() as guard:
            cli = socket.create_connection(("127.0.0.1", port), timeout=2)
            cli.close()
        assert guard.blocked == 0
    finally:
        srv.close()


def test_network_guard_restores_and_nests():
    original_connect = socket.socket.connect
    original_create = socket.create_connection
    with NetworkGuard():
        with NetworkGuard():
            assert socket.create_connection is not original_create
        # inner exit must not remove the patches while the outer guard is active
        assert socket.create_connection is not original_create
    assert socket.socket.connect is original_connect
    assert socket.create_connection is original_create


def test_audit_ledger_hash_chain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    log_path = tmp_path / ".aegis_audit.log"
    monkeypatch.setattr(security_mod, "AUDIT_LOG_PATH", log_path)

    r1 = audit_log("test_event", "first")
    r2 = audit_log("test_event", "second")

    assert r1["prev_hash"] == "0" * 64
    assert r1["current_hash"]
    assert r2["prev_hash"] == r1["current_hash"]
    assert verify_ledger(log_path) is True


def test_audit_ledger_detects_edit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    log_path = tmp_path / ".aegis_audit.log"
    monkeypatch.setattr(security_mod, "AUDIT_LOG_PATH", log_path)

    audit_log("test_event", "legit")
    audit_log("test_event", "also legit")
    assert verify_ledger(log_path) is True

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    first = json.loads(lines[0])
    first["detail"] = "TAMPERED"
    lines[0] = json.dumps(first)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    assert verify_ledger(log_path) is False


def test_forged_chain_without_key_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """An attacker who edits an entry and recomputes plain SHA-256 hashes is still caught."""
    import hashlib

    log_path = tmp_path / ".aegis_audit.log"
    monkeypatch.setattr(security_mod, "AUDIT_LOG_PATH", log_path)
    audit_log("test_event", "one")
    audit_log("test_event", "two")

    prev = "0" * 64
    forged = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        rec["detail"] = "forged"
        rec["prev_hash"] = prev
        payload = json.dumps(
            {k: v for k, v in rec.items() if k != "current_hash"},
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        rec["current_hash"] = hashlib.sha256(payload.encode()).hexdigest()
        prev = rec["current_hash"]
        forged.append(json.dumps(rec))
    log_path.write_text("\n".join(forged) + "\n", encoding="utf-8")

    assert verify_ledger(log_path) is False


def test_audit_ledger_detects_truncation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    log_path = tmp_path / ".aegis_audit.log"
    monkeypatch.setattr(security_mod, "AUDIT_LOG_PATH", log_path)
    for i in range(3):
        audit_log("test_event", f"event {i}")
    assert verify_ledger(log_path) is True

    lines = log_path.read_text(encoding="utf-8").splitlines()
    log_path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")  # drop last entry

    assert verify_ledger(log_path) is False


def test_metrics_are_counted_incrementally(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(security_mod, "AUDIT_LOG_PATH", tmp_path / ".aegis_audit.log")
    audit_log("pii_redacted", "x", count=3)
    audit_log("pii_redacted", "y", count=2)
    audit_log("network_blocked", "z")
    audit_log("malicious_injection_blocked", "w")
    m = audit_metrics()
    assert m == {"total_pii_redacted": 5, "total_network_blocks": 1, "total_injection_blocks": 1}


def test_concurrent_audit_writes_keep_chain_valid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import threading

    log_path = tmp_path / ".aegis_audit.log"
    monkeypatch.setattr(security_mod, "AUDIT_LOG_PATH", log_path)
    threads = [
        threading.Thread(target=lambda: [audit_log("t", "x") for _ in range(25)]) for _ in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == 200
    assert verify_ledger(log_path) is True


def test_malformed_log_lines_are_reported_not_raised(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    log_path = tmp_path / ".aegis_audit.log"
    monkeypatch.setattr(security_mod, "AUDIT_LOG_PATH", log_path)
    audit_log("pii_redacted", "x", count=2)
    with log_path.open("ab") as fh:
        fh.write(b"[1, 2]\n\xff\xfe\n")

    assert verify_ledger(log_path) is False
    assert audit_metrics()["total_pii_redacted"] == 2
