"""The domain documents: purchase order and delivery note."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import NewType, Protocol

Sku = NewType("Sku", str)


@dataclass(frozen=True, slots=True)
class Line:
    sku: Sku
    quantity: int


@dataclass(frozen=True, slots=True)
class PurchaseOrder:
    reference: str
    lines: tuple[Line, ...]


@dataclass(frozen=True, slots=True)
class DeliveryNote:
    reference: str
    lines: tuple[Line, ...]


class HasLines(Protocol):
    """Any document that has lines: a purchase order, a delivery note, an invoice."""

    @property
    def lines(self) -> tuple[Line, ...]: ...


def total_units(document: HasLines) -> int:
    return sum(line.quantity for line in document.lines)


def first[T](items: Iterable[T], predicate: Callable[[T], bool]) -> T | None:
    """First item that satisfies the predicate, or None if there is none."""
    for item in items:
        if predicate(item):
            return item
    return None
