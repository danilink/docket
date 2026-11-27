"""Personal data in the text of a delivery note (lesson 11.5).

A delivery note is mostly about companies and articles, which are not personal data. But it
often carries some: the driver's name and ID, the truck's plate, who signed on receipt, a
contact's phone or email, sometimes a bank account. Docket must know where it keeps them.

The detector is deliberately simple and measured, like the extractor: patterns with their check
digits where there are any (a Spanish DNI or NIE has a control letter; an IBAN, a mod-97 check),
so that an order number or a quantity is not taken for an ID. Names are only found after a label
that announces a person ("Conductor:", "Recibido por:"); a name with no label is missed, and the
bench of the lesson says how often.

A company's tax ID (CIF, a letter and digits) is not personal data, and is not flagged.
"""

import re
from dataclasses import dataclass
from typing import Literal

type Kind = Literal["email", "phone", "id", "iban", "plate", "name"]

DNI_LETTERS = "TRWAGMYFPDXBNJZSQVHLCKE"

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(
    r"(?<![\w-])(?:\+34[ .]?)?[6789]\d{2}(?:[ .]?\d{3}[ .]?\d{3}|(?:[ .]?\d{2}){3})(?![\w-])"
)
ID = re.compile(r"(?<![\w-])([XYZ]?)[ -]?(\d{7,8})[ -]?([A-Z])(?![\w-])", re.IGNORECASE)
IBAN = re.compile(r"\b([A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){4,7}(?:[ ]?[A-Z0-9]{1,3})?)\b")
PLATE = re.compile(r"(?<![\w-])(\d{4})[ -]?([BCDFGHJKLMNPRSTVWXYZ]{3})(?![\w-])")
PERSON_LABEL = re.compile(
    r"\b(?i:conductor|conductora|chófer|recibido por|recibe|firmado por|entregado a|"
    r"atención(?: de)?|att\.?|contacto|persona de contacto)\s*:\s*"
    r"((?>(?:[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+|[A-ZÁÉÍÓÚÑ]\.)(?:\s+(?:de\s+|del\s+)?[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+){1,3}))"
    r"(?!,?\s*S\.?\s?(?:A|L|L\.?U|Coop)\b)"
)
"""A name after a label that announces a person, unless a company form follows (S.A., S.L.).
The name is an atomic group: without it, the engine would give back letters to dodge the
company form and keep "Construcciones Beltrá"."""


@dataclass(frozen=True, slots=True)
class Finding:
    kind: Kind
    text: str
    start: int
    end: int


def valid_id(prefix: str, digits: str, letter: str) -> bool:
    """A Spanish DNI (8 digits) or NIE (X, Y or Z and 7 digits) with its control letter."""
    if prefix:
        if len(digits) != 7:
            return False
        number = int(str("XYZ".index(prefix.upper())) + digits)
    elif len(digits) == 8:
        number = int(digits)
    else:
        return False
    return DNI_LETTERS[number % 23] == letter.upper()


def valid_iban(text: str) -> bool:
    """The mod-97 check of an IBAN: move the first four characters to the end, letters to
    numbers, and the remainder must be 1."""
    compact = text.replace(" ", "").upper()
    if len(compact) < 15:
        return False
    moved = compact[4:] + compact[:4]
    digits = "".join(str(int(char, 36)) for char in moved)
    return int(digits) % 97 == 1


def find_personal(text: str) -> tuple[Finding, ...]:
    """Every piece of personal data the detector recognises, in order of appearance."""
    found: list[Finding] = []
    for match in EMAIL.finditer(text):
        found.append(Finding("email", match.group(0), match.start(), match.end()))
    for match in IBAN.finditer(text):
        if valid_iban(match.group(1)):
            found.append(Finding("iban", match.group(1), match.start(1), match.end(1)))
    for match in ID.finditer(text):
        if valid_id(match.group(1), match.group(2), match.group(3)):
            found.append(Finding("id", match.group(0), match.start(), match.end()))
    for match in PLATE.finditer(text):
        found.append(Finding("plate", match.group(0), match.start(), match.end()))
    for match in PHONE.finditer(text):
        found.append(Finding("phone", match.group(0), match.start(), match.end()))
    for match in PERSON_LABEL.finditer(text):
        found.append(Finding("name", match.group(1), match.start(1), match.end(1)))
    return tuple(without_overlaps(sorted(found, key=lambda item: (item.start, -item.end))))


def without_overlaps(findings: list[Finding]) -> list[Finding]:
    """The first and longest of findings that overlap: an IBAN's digits are not also a phone."""
    kept: list[Finding] = []
    for finding in findings:
        if kept and finding.start < kept[-1].end:
            continue
        kept.append(finding)
    return kept


def redact(text: str) -> str:
    """The text with each finding replaced by its kind, like [ID] or [PHONE]."""
    pieces: list[str] = []
    position = 0
    for finding in find_personal(text):
        pieces.append(text[position : finding.start])
        pieces.append(f"[{finding.kind.upper()}]")
        position = finding.end
    pieces.append(text[position:])
    return "".join(pieces)
