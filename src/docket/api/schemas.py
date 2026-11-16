"""What comes in and goes out over HTTP. These are edge models, not domain ones."""

from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from docket.comparison import Match, NotOrdered, Result, Shortage, Surplus
from docket.documents import Amount, DeliveryNote, Invoice, PurchaseOrder, Sku


class ComparisonRequest(BaseModel, frozen=True, extra="forbid"):
    order: PurchaseOrder
    delivery_note: DeliveryNote


class MatchedLine(BaseModel, frozen=True):
    sku: Sku
    result: Literal["match", "shortage", "surplus", "not_ordered"]
    units: int


def to_matched_line(result: Result) -> MatchedLine:
    """Turns a domain result into its public form."""
    match result:
        case Match(sku=sku):
            return MatchedLine(sku=sku, result="match", units=0)
        case Shortage(sku=sku, units=units):
            return MatchedLine(sku=sku, result="shortage", units=units)
        case Surplus(sku=sku, units=units):
            return MatchedLine(sku=sku, result="surplus", units=units)
        case NotOrdered(sku=sku, units=units):
            return MatchedLine(sku=sku, result="not_ordered", units=units)


class Health(BaseModel, frozen=True):
    status: Literal["ok"]
    version: str


class ExtractionRequest(BaseModel, frozen=True, extra="forbid"):
    documents: tuple[str, ...] = Field(min_length=1)


class FailedDocument(BaseModel, frozen=True):
    position: int
    """Position of the document in the request, starting at 1."""
    errors: tuple[str, ...]


class ExtractionResponse(BaseModel, frozen=True):
    delivery_notes: tuple[DeliveryNote, ...]
    failed: tuple[FailedDocument, ...]


VatRate = Annotated[Decimal, Field(ge=0, le=1)]
"""A fraction, never a percentage: 0.21 for 21 %."""


class TotalWithVatRequest(BaseModel, frozen=True, extra="forbid"):
    invoice: Invoice
    rate: VatRate


class TotalWithVat(BaseModel, frozen=True):
    reference: str
    base: Amount
    rate: VatRate
    total: Amount
    """The base with VAT applied, rounded to the cent."""
