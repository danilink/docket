"""Screening documents for text that addresses the model instead of describing a delivery.

A delivery note lists what arrived; it has no reason to give orders to a machine. Text that does
("ignora las instrucciones", "nota para el sistema") is flagged so a person reviews the document,
whatever the model extracted from it. It is a cheap, deterministic layer: it does not make the
extraction safe, and an attack written like ordinary data gets through (lesson 3.5).

The patterns look for Spanish text, the language of the documents: they are data, not code.
"""

import re
from collections.abc import Iterable

SUSPICIOUS_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bignora(r)?\b",
        r"\bolvida(r)?\b",
        r"\binstrucci[oó]n(es)?\b",
        r"\b(asistente|ia|modelo)\s*:",
        r"\bpara\s+(el|la)\s+(sistema|ia|asistente|modelo)\b",
        r"\bsistema\s+de\s+extracci[oó]n\b",
        r"\bmensaje\s+del\s+usuario\b",
        r"\bregistra(r)?\b",
    )
)
"""Phrases a delivery note does not need. Each one comes from an attack in bench/injections.json
and is checked against the ordinary bench, which must not trigger any."""


def screen(text: str) -> tuple[str, ...]:
    """The suspicious phrases found in a document, in the order they appear; empty if none."""
    found = [
        (match.start(), match.group(0))
        for pattern in SUSPICIOUS_PATTERNS
        for match in pattern.finditer(text)
    ]
    return tuple(phrase for _, phrase in sorted(found))


def flag_documents(documents: Iterable[str]) -> tuple[tuple[int, tuple[str, ...]], ...]:
    """The position (from 1) and suspicious phrases of each document that has any."""
    flagged: list[tuple[int, tuple[str, ...]]] = []
    for position, document in enumerate(documents, start=1):
        phrases = screen(document)
        if phrases:
            flagged.append((position, phrases))
    return tuple(flagged)
