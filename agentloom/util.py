"""Small dependency-free helpers shared across AgentLoom."""

from __future__ import annotations

import json
import re
import secrets
from datetime import datetime, timezone
from typing import Any, Iterable


def utc_now() -> str:
    """Return a compact, sortable UTC timestamp."""

    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def new_session_id() -> str:
    """Generate a filesystem-safe, human-readable session id."""

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{secrets.token_hex(4)}"


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def redact_secrets(text: str, secrets_to_hide: Iterable[str | None] = ()) -> str:
    """Remove known secret values and common bearer-token shapes from text.

    This is a last line of defence for error messages. AgentLoom never logs
    request headers, and the regular expressions intentionally favour
    over-redaction over leaking a credential.
    """

    cleaned = str(text)
    for secret in secrets_to_hide:
        if secret:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = re.sub(
        r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s,;\"']+",
        r"\1[REDACTED]",
        cleaned,
    )
    cleaned = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}", r"\1[REDACTED]", cleaned)
    cleaned = re.sub(r"\bsk-[A-Za-z0-9_-]{8,}\b", "[REDACTED_KEY]", cleaned)
    return cleaned


def clip_text(text: str, max_chars: int) -> tuple[str, bool]:
    """Keep the head and tail of oversized text within ``max_chars``.

    Returns ``(new_text, was_truncated)``. The marker is placed between the
    retained parts; when the limit is only large enough for the marker, the
    original leading text is preserved without a marker instead of raising.
    """

    if max_chars <= 0:
        return "", bool(text)
    if len(text) <= max_chars:
        return text, False

    template = "\n\n[... AgentLoom truncated {omitted} characters; original {total} chars ...]\n\n"
    sample_len = len(template.format(omitted=len(text), total=len(text)))
    if max_chars <= sample_len + 2:
        return text[:max_chars], True

    available = max_chars - sample_len
    head = max(1, (available * 2) // 3)
    tail = max(0, available - head)
    if tail == 0:
        head = 1

    for _ in range(16):
        omitted = len(text) - head - tail
        marker = template.format(omitted=omitted, total=len(text))
        result = text[:head] + marker + (text[-tail:] if tail else "")
        overflow = len(result) - max_chars
        if overflow <= 0:
            return result, True
        if tail > head and tail > 0:
            reduction = min(tail, overflow)
            tail -= reduction
        elif head > 1:
            reduction = min(head - 1, overflow)
            head -= reduction
        elif tail > 0:
            tail -= 1
        else:
            break
    return text[:max_chars], True


def shorten(text: str, limit: int = 160) -> str:
    """One-line, bounded representation for terminal progress messages."""

    flat = " ".join(str(text).split())
    if len(flat) <= limit:
        return flat
    return flat[: max(0, limit - 3)] + "..."
