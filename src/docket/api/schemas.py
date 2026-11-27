"""What comes in and goes out over HTTP. These are edge models, not domain ones."""

from decimal import Decimal
from typing import Annotated, Literal

from pydantic import AfterValidator, Base64Bytes, BaseModel, Field

from docket.amounts import CENT
from docket.comparison import Match, NotDelivered, NotOrdered, Result, Shortage, Surplus
from docket.documents import Amount, DeliveryNote, Invoice, PurchaseOrder, Sku
from docket.intake import Accepted, DocumentType, Outcome, Refused, ToReview


def _to_cents(amount: Decimal) -> Decimal:
    """Money leaves with two decimals: Decimal("0") goes out as "0.00", not as "0"."""
    return amount.quantize(CENT)


Cents = Annotated[Amount, AfterValidator(_to_cents)]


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


class FlaggedDocument(BaseModel, frozen=True):
    position: int
    """Position of the document in the request, starting at 1."""
    phrases: tuple[str, ...]
    """Text that addresses the model instead of describing a delivery: review it by hand."""


class ExtractionResponse(BaseModel, frozen=True):
    delivery_notes: tuple[DeliveryNote, ...]
    failed: tuple[FailedDocument, ...]
    flagged: tuple[FlaggedDocument, ...] = ()
    """Documents extracted or not, whose text looks like instructions (lesson 3.5)."""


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


class CreditNoteRequest(BaseModel, frozen=True, extra="forbid"):
    invoice: Invoice
    delivery_note: DeliveryNote


class NotDeliveredLine(BaseModel, frozen=True):
    sku: Sku
    units: int
    amount: Cents


def to_not_delivered_line(line: NotDelivered) -> NotDeliveredLine:
    """Turns a domain line into its public form."""
    return NotDeliveredLine(sku=line.sku, units=line.units, amount=line.amount)


class CreditNoteResponse(BaseModel, frozen=True):
    invoice_reference: str
    delivery_note_reference: str
    lines: tuple[NotDeliveredLine, ...]
    """Only what is claimed: an invoiced SKU that arrived has no line here."""
    total: Cents
    """What to claim back, without VAT."""


class ClaimResponse(BaseModel, frozen=True):
    invoice_reference: str
    text: str
    """The claim as it is sent to the supplier. In a field, so the reply can grow."""


class ReconciliationRequest(BaseModel, frozen=True, extra="forbid"):
    order: PurchaseOrder
    delivery_note: DeliveryNote
    invoice: Invoice


class CreditSummary(BaseModel, frozen=True):
    lines: tuple[NotDeliveredLine, ...]
    """Only what is claimed: an invoiced SKU that arrived has no line here."""
    total: Cents
    """What to claim back, without VAT."""


class ReconciliationResponse(BaseModel, frozen=True):
    clean: bool
    """True when the delivery note matches the order whole and everything invoiced arrived."""
    delivery: tuple[MatchedLine, ...]
    credit: CreditSummary


class CheckRequest(BaseModel, frozen=True, extra="forbid"):
    document: str = Field(min_length=1)
    """The text of the delivery note, as it arrived."""
    order: PurchaseOrder


MAX_DOCUMENT_BYTES = 10 * 1024 * 1024
"""The largest file accepted, once decoded: a delivery note photo or PDF fits well within it."""


def _within_limit(content: bytes) -> bytes:
    if len(content) > MAX_DOCUMENT_BYTES:
        raise ValueError(f"the document is larger than {MAX_DOCUMENT_BYTES // (1024 * 1024)} MiB")
    return content


class CheckDocumentRequest(BaseModel, frozen=True, extra="forbid"):
    content: Annotated[Base64Bytes, AfterValidator(_within_limit)]
    """The file, in base64: a PDF, a PNG or a JPEG."""
    media_type: DocumentType
    order: PurchaseOrder


class CheckResponse(BaseModel, frozen=True):
    decision: Literal["accepted", "to_review", "refused", "queued"]
    """`queued`: the model did not answer, and the note waits to be read (lesson 11.4)."""
    delivery_note: DeliveryNote | None
    comparison: tuple[MatchedLine, ...]
    reasons: tuple[str, ...]
    """Why a person must look at it: suspicious text, a repair, a SKU nobody ordered."""
    errors: tuple[str, ...]
    """Why no delivery note came out of it."""
    pending_id: str | None = None
    """Where a queued note waits; ask for its decision later with this id."""


def to_check_response(outcome: Outcome) -> CheckResponse:
    """Turns the decision of the complete extractor into its public form."""
    match outcome:
        case Accepted(delivery_note=note, comparison=comparison):
            return CheckResponse(
                decision="accepted",
                delivery_note=note,
                comparison=tuple(to_matched_line(result) for result in comparison),
                reasons=(),
                errors=(),
            )
        case ToReview(delivery_note=note, comparison=comparison, reasons=reasons):
            return CheckResponse(
                decision="to_review",
                delivery_note=note,
                comparison=tuple(to_matched_line(result) for result in comparison),
                reasons=reasons,
                errors=(),
            )
        case Refused(errors=errors):
            return CheckResponse(
                decision="refused", delivery_note=None, comparison=(), reasons=(), errors=errors
            )


class HistoryQuestionRequest(BaseModel, frozen=True, extra="forbid"):
    question: str = Field(min_length=1, max_length=500)


class HistoryQuestionResponse(BaseModel, frozen=True):
    route: Literal["incidents", "figures"] | None
    """The way the question took; None if the assistant could not route it."""
    answer: str
    sources: tuple[str, ...]
    """The incidents the answer comes from, for the person to check."""


def queued_response(errors: tuple[str, ...], pending_id: str) -> CheckResponse:
    """A note the model did not read, kept to be read later."""
    return CheckResponse(
        decision="queued",
        delivery_note=None,
        comparison=(),
        reasons=(),
        errors=errors,
        pending_id=pending_id,
    )


class CheckItem(BaseModel, frozen=True):
    name: str
    ok: bool
    detail: str
    required: bool


class ReadyResponse(BaseModel, frozen=True):
    """Whether this installation can take delivery notes, and each check behind it."""

    ready: bool
    checks: tuple[CheckItem, ...]
