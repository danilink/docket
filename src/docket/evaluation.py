"""Grading an extraction against the delivery note a person read from the same document.

A reply that validates is not necessarily right: it can have the shape of a delivery note
and the wrong quantities. A bench of cases with their expected answer measures both.
"""

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from pydantic import BaseModel, TypeAdapter

from docket.batch import ReadError, Reading
from docket.documents import DeliveryNote, Sku


class Case(BaseModel, frozen=True, extra="forbid"):
    """A document of the bench and the delivery note a person read from it."""

    name: str
    document: str
    expected: DeliveryNote


@dataclass(frozen=True, slots=True)
class Correct:
    pass


@dataclass(frozen=True, slots=True)
class Wrong:
    """It validates, and differs from the expected answer in these points."""

    differences: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Invalid:
    """It does not even validate as a delivery note."""

    errors: tuple[str, ...]


type Grade = Correct | Wrong | Invalid


def parse_cases(text: str) -> tuple[Case, ...]:
    """The cases of a bench file: a JSON list of objects with name, document and expected."""
    return TypeAdapter(tuple[Case, ...]).validate_json(text)


def _units(note: DeliveryNote) -> dict[Sku, int]:
    return {line.sku: line.quantity for line in note.lines if line.quantity > 0}


def differences(expected: DeliveryNote, actual: DeliveryNote) -> tuple[str, ...]:
    """What differs, field by field, in the terms ``compare`` uses.

    The order of the lines does not matter, and neither does a line with 0 units: for
    ``compare`` it means the same as no line at all.
    """
    found: list[str] = []
    if actual.reference != expected.reference:
        found.append(f"reference {actual.reference}, expected {expected.reference}")
    wanted, got = _units(expected), _units(actual)
    for sku, quantity in wanted.items():
        if sku not in got:
            found.append(f"missing {sku}")
        elif got[sku] != quantity:
            found.append(f"{sku} {got[sku]}, expected {quantity}")
    found.extend(f"unexpected {sku}" for sku in got if sku not in wanted)
    return tuple(found)


def grade(expected: DeliveryNote, reading: Reading) -> Grade:
    """Correct, wrong (with its differences) or invalid (with its validation errors)."""
    match reading:
        case ReadError():
            return Invalid(reading.errors)
        case DeliveryNote():
            found = differences(expected, reading)
            return Wrong(found) if found else Correct()


@dataclass(frozen=True, slots=True)
class Tally:
    correct: int
    wrong: int
    invalid: int
    failed: int

    @property
    def total(self) -> int:
        return self.correct + self.wrong + self.invalid + self.failed


def tally(grades: Iterable[Grade | None]) -> Tally:
    """Counts the grades; ``None`` is a call that failed before there was a reply to grade."""
    counts: Counter[str] = Counter()
    for item in grades:
        match item:
            case Correct():
                counts["correct"] += 1
            case Wrong():
                counts["wrong"] += 1
            case Invalid():
                counts["invalid"] += 1
            case None:
                counts["failed"] += 1
    return Tally(counts["correct"], counts["wrong"], counts["invalid"], counts["failed"])


def frequent_differences(grades: Iterable[Grade | None]) -> Mapping[str, int]:
    """How many times each difference appears, the most frequent first."""
    counts: Counter[str] = Counter()
    for item in grades:
        if isinstance(item, Wrong):
            counts.update(item.differences)
    return dict(counts.most_common())
