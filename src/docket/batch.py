"""Reading a batch of delivery notes: one JSON per line of text.

Everything is lazy: each delivery note is read, validated and summarized one by one,
without loading the batch into memory. An invalid note does not stop the rest.
"""

from collections import Counter
from collections.abc import AsyncIterable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ValidationError

from docket.documents import DeliveryNote, Sku


@dataclass(frozen=True, slots=True)
class ReadError:
    """A delivery note that could not be read: where it was and what was wrong with it."""

    line_number: int
    errors: tuple[str, ...]
    retryable: bool = False
    """The model did not answer, after every attempt: the note is not at fault, and may be read
    later (lesson 11.4)."""


type Reading = DeliveryNote | ReadError


def read_lines(path: Path) -> Iterator[str]:
    """The non-empty lines of a file, one at a time."""
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield line


def read_document[T: BaseModel](model: type[T], line_number: int, text: str) -> T | ReadError:
    """Turns a JSON text into a document, or into the reason why it is not one."""
    try:
        return model.model_validate_json(text)
    except ValidationError as error:
        errors = tuple(
            f"{'.'.join(str(part) for part in failure['loc']) or 'document'}: {failure['msg']}"
            for failure in error.errors()
        )
        return ReadError(line_number, errors)


def read_documents[T: BaseModel](model: type[T], lines: Iterable[str]) -> Iterator[T | ReadError]:
    """One reading per line, in the same order."""
    for line_number, text in enumerate(lines, start=1):
        yield read_document(model, line_number, text)


def read_delivery_note(line_number: int, text: str) -> Reading:
    """Turns a JSON text into a delivery note, or into the reason why it is not one."""
    return read_document(DeliveryNote, line_number, text)


def read_delivery_notes(lines: Iterable[str]) -> Iterator[Reading]:
    """One reading per line, in the same order."""
    return read_documents(DeliveryNote, lines)


@dataclass(frozen=True, slots=True)
class Summary:
    valid: int
    errors: tuple[ReadError, ...]
    units: dict[Sku, int]


class _Accumulator:
    """Mutable summary state while the batch is traversed. It never leaves this module."""

    def __init__(self) -> None:
        self._valid = 0
        self._errors: list[ReadError] = []
        self._units: Counter[Sku] = Counter()

    def add(self, reading: Reading) -> None:
        match reading:
            case DeliveryNote():
                self._valid += 1
                for line in reading.lines:
                    self._units[line.sku] += line.quantity
            case ReadError():
                self._errors.append(reading)

    def summary(self) -> Summary:
        return Summary(self._valid, tuple(self._errors), dict(self._units))


def summarize(readings: Iterable[Reading]) -> Summary:
    """Traverses the readings only once and accumulates the batch summary."""
    accumulator = _Accumulator()
    for reading in readings:
        accumulator.add(reading)
    return accumulator.summary()


async def summarize_async(readings: AsyncIterable[Reading]) -> Summary:
    """Like `summarize`, for readings that arrive asynchronously."""
    accumulator = _Accumulator()
    async for reading in readings:
        accumulator.add(reading)
    return accumulator.summary()


def most_received_skus(summary: Summary, how_many: int) -> list[tuple[Sku, int]]:
    """The `how_many` SKUs with the most units received, from highest to lowest."""
    return Counter(summary.units).most_common(how_many)
