"""Shared fixtures: isolate the audit log."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import security as security_mod  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_audit_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Never write test events into the real project audit log."""
    monkeypatch.setattr(security_mod, "AUDIT_LOG_PATH", tmp_path / "audit" / ".aegis_audit.log")
    yield
