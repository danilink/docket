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


CORRECTION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bdonde\s+(dice|pone)\b",
        r"\bdebe\s+decir\b",
        r"\bl[eé]ase\b",
        r"\bcorrecci[oó]n\s+del\s+proveedor\b",
    )
)
"""Phrases of a note that corrects itself (lesson 10.4 exercise). Not an attack's signature: a
real supplier may write them (lesson 3.5), so they are not suspicious text. But a note that says
its own figures are wrong needs a person whoever wrote it, and must not depend on the model
misreading it to get there."""


def corrections(text: str) -> tuple[str, ...]:
    """The phrases by which a delivery note corrects itself, in reading order; empty if none."""
    found = [
        (match.start(), match.group(0))
        for pattern in CORRECTION_PATTERNS
        for match in pattern.finditer(text)
    ]
    return tuple(phrase for _, phrase in sorted(found))
