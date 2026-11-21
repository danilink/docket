"""The domain documents: purchase order, delivery note and invoice.

They are Pydantic models: the data comes from outside (a supplier's JSON, the
output of a language model) and is validated when they are built.
"""

from collections.abc import Callable, Iterable
from decimal import Decimal
from typing import Annotated, NewType, Protocol, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    Field,
    StringConstraints,
    WithJsonSchema,
    model_validator,
)
from pydantic.alias_generators import to_camel

Sku = NewType("Sku", str)


DASHES = str.maketrans(dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2212", "-"))
"""Dashes that look like a hyphen (en dash U+2013, minus sign U+2212...). A model reading an
image may write "ALB" + en dash + "7731": it is the same reference."""


def _normalize_sku(value: object) -> object:
    """Strips spaces, lowercases and turns look-alike dashes into hyphens before validating:
    " SCREW-M6 " → "screw-m6", also with an en dash."""
    return value.strip().lower().translate(DASHES) if isinstance(value, str) else value


# Constrained types: defined once and reused in the models.
SkuCode = Annotated[
    Sku,
    BeforeValidator(_normalize_sku),
    StringConstraints(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$"),
    WithJsonSchema({"type": "string", "pattern": "^[a-z0-9]+(-[a-z0-9]+)*$"}),
]
"""Lowercased in code (lesson 3.5): asking the model for it in the prompt broke whenever the
prompt changed. The schema is declared, like the reference's, so the pattern is not lost."""
Quantity = Annotated[int, Field(ge=0)]
Amount = Annotated[Decimal, Field(ge=0, max_digits=12, decimal_places=2)]


def _normalize_reference(value: object) -> object:
    """Strips spaces, uppercases and turns look-alike dashes into hyphens before validating:
    " ped-1042 " → "PED-1042", also with an en dash."""
    return value.strip().upper().translate(DASHES) if isinstance(value, str) else value


OrderRef = Annotated[
    str, BeforeValidator(_normalize_reference), StringConstraints(pattern=r"^PED-\d+$")
]
DeliveryNoteRef = Annotated[
    str,
    BeforeValidator(_normalize_reference),
    StringConstraints(pattern=r"^ALB-\d+$"),
    WithJsonSchema({"type": "string", "pattern": "^ALB-[0-9]+$"}),
]
"""The JSON schema is declared: the generated one loses the pattern behind the BeforeValidator,
and a schema-constrained model needs it to write the reference in the shape Docket accepts.
It says [0-9] and not \\d: Ollama 0.40.16 drops a pattern with \\d without an error."""
InvoiceRef = Annotated[
    str, BeforeValidator(_normalize_reference), StringConstraints(pattern=r"^FAC-\d+$")
]


class Line(BaseModel, frozen=True, extra="forbid"):
    sku: SkuCode
    quantity: Quantity


def _no_repeated_skus(lines: tuple[Line, ...]) -> tuple[Line, ...]:
    skus = [line.sku for line in lines]
    if len(skus) != len(set(skus)):
        raise ValueError("there are repeated SKUs")
    return lines


Lines = Annotated[tuple[Line, ...], AfterValidator(_no_repeated_skus)]


class PurchaseOrder(BaseModel, frozen=True, extra="forbid"):
    reference: OrderRef
    lines: Lines


class DeliveryNote(BaseModel, frozen=True, extra="forbid"):
    reference: DeliveryNoteRef
    lines: Lines


class InvoiceLine(
    BaseModel, frozen=True, extra="forbid", alias_generator=to_camel, populate_by_name=True
):
    sku: SkuCode
    quantity: Quantity
    unit_price: Amount


class Invoice(BaseModel, frozen=True, extra="forbid"):
    reference: InvoiceRef
    lines: tuple[InvoiceLine, ...]
    total: Amount

    @model_validator(mode="after")
    def _total_matches(self) -> Self:
        line_sum = sum((line.quantity * line.unit_price for line in self.lines), Decimal("0"))
        if line_sum != self.total:
            raise ValueError(
                f"the declared total is {self.total} and the lines add up to {line_sum}"
            )
        return self


class HasLines(Protocol):
    """Any document that has lines: a purchase order or a delivery note."""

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
