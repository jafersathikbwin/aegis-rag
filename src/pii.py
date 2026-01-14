"""PII detection and redaction."""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass
from typing import Callable

from security import audit_log


def _luhn_ok(candidate: str) -> bool:
    """Card numbers must be 13-19 digits and pass the Luhn checksum."""
    digits = [int(c) for c in re.sub(r"\D", "", candidate)]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


# (entity, regex, token, optional validator). Earlier entries win overlaps.
_PII_PATTERNS: list[tuple[str, re.Pattern[str], str, Callable[[str], bool] | None]] = [
    (
        "EMAIL",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", re.IGNORECASE),
        "[EMAIL_REDACTED]",
        None,
    ),
    (
        "SSN",
        re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"),
        "[SSN_REDACTED]",
        None,
    ),
    (
        "CREDIT_CARD",
        re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"),
        "[CREDIT_CARD_REDACTED]",
        _luhn_ok,
    ),
    (
        "AADHAAR",
        re.compile(r"(?<!\d)[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?!\d)"),
        "[AADHAAR_REDACTED]",
        None,
    ),
    (
        "PAN",
        re.compile(r"(?<![A-Za-z0-9])[A-Z]{5}\d{4}[A-Z](?![A-Za-z0-9])"),
        "[PAN_REDACTED]",
        None,
    ),
    (
        "PHONE",
        re.compile(r"(?<!\d)(?:\+91[-.\s]?)?[6-9]\d{9}(?!\d)"),
        "[PHONE_REDACTED]",
        None,
    ),
    (
        "PHONE",
        re.compile(r"(?<!\d)(?:\+1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}(?!\d)"),
        "[PHONE_REDACTED]",
        None,
    ),
    (
        "IPV4",
        re.compile(
            r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}"
            r"(?:25[0-5]|2[0-4]\d|[01]?\d\d?)(?!\d)"
        ),
        "[IPV4_REDACTED]",
        None,
    ),
]
_TOKENS = {name: token for name, _rx, token, _v in _PII_PATTERNS}


@dataclass
class RedactionResult:
    text: str
    count: int
    entities: dict[str, int]


@dataclass
class PIISpan:
    start: int
    end: int
    name: str


def find_pii_spans(text: str) -> list[PIISpan]:
    """Return non-overlapping PII spans sorted by start offset (priority = pattern order)."""
    if not text:
        return []
    candidates: list[tuple[int, int, int, int, str]] = []
    for rank, (name, pattern, _token, validator) in enumerate(_PII_PATTERNS):
        for m in pattern.finditer(text):
            if validator is not None and not validator(m.group(0)):
                continue
            candidates.append((rank, -(m.end() - m.start()), m.start(), m.end(), name))
    candidates.sort()

    starts: list[int] = []
    ends: list[int] = []
    names: list[str] = []
    for _rank, _neg_len, s, e, name in candidates:
        i = bisect.bisect_left(starts, s)
        if i > 0 and ends[i - 1] > s:
            continue
        if i < len(starts) and starts[i] < e:
            continue
        starts.insert(i, s)
        ends.insert(i, e)
        names.insert(i, name)
    return [PIISpan(s, e, n) for s, e, n in zip(starts, ends, names)]


def redact_pii(text: str, *, log: bool = True) -> RedactionResult:
    """Detect and mask the seven supported PII entity types."""
    if not text:
        return RedactionResult(text="", count=0, entities={})

    spans = find_pii_spans(text)
    if not spans:
        return RedactionResult(text=text, count=0, entities={})

    entities: dict[str, int] = {}
    parts: list[str] = []
    cursor = 0
    for span in spans:
        parts.append(text[cursor : span.start])
        parts.append(_TOKENS[span.name])
        entities[span.name] = entities.get(span.name, 0) + 1
        cursor = span.end
    parts.append(text[cursor:])
    total = len(spans)

    if log:
        audit_log(
            "pii_redacted",
            f"Redacted {total} PII entit{'y' if total == 1 else 'ies'}",
            count=total,
            entities=entities,
        )
    return RedactionResult(text="".join(parts), count=total, entities=entities)
