"""Comparison of a purchase order with its delivery note, and of an invoice with its own."""

from dataclasses import dataclass
from decimal import Decimal

from docket.documents import DeliveryNote, Invoice, PurchaseOrder, Sku


@dataclass(frozen=True, slots=True)
class Match:
    sku: Sku


@dataclass(frozen=True, slots=True)
class Shortage:
    sku: Sku
    units: int


@dataclass(frozen=True, slots=True)
class Surplus:
    sku: Sku
    units: int


@dataclass(frozen=True, slots=True)
class NotOrdered:
    """A SKU arrived that was not in the order."""

    sku: Sku
    units: int


type Result = Match | Shortage | Surplus | NotOrdered


def compare_line(sku: Sku, ordered: int, received: int) -> Result:
    """Compares the units ordered of a SKU with the units received."""
    if received < ordered:
        return Shortage(sku, ordered - received)
    if received > ordered:
        return Surplus(sku, received - ordered)
    return Match(sku)


def describe(result: Result) -> str:
    match result:
        case Match(sku=sku):
            return f"{sku}: matches"
        case Shortage(sku=sku, units=units):
            return f"{sku}: {units} short"
        case Surplus(sku=sku, units=units):
            return f"{sku}: {units} over"
        case NotOrdered(sku=sku, units=units):
            return f"{sku}: {units} not ordered"


def pending_skus(order: PurchaseOrder, delivery_note: DeliveryNote) -> list[Sku]:
    """SKUs of which less was received than ordered."""
    received = {line.sku: line.quantity for line in delivery_note.lines}
    return [line.sku for line in order.lines if received.get(line.sku, 0) < line.quantity]


def compare(order: PurchaseOrder, delivery_note: DeliveryNote) -> list[Result]:
    """One result per SKU: first those in the order, then those nobody ordered.

    A line with quantity 0 of a SKU nobody ordered does not count: nothing arrived.
    """
    received = {line.sku: line.quantity for line in delivery_note.lines}
    ordered_skus = {line.sku for line in order.lines}

    from_order = [
        compare_line(line.sku, line.quantity, received.get(line.sku, 0)) for line in order.lines
    ]
    not_ordered = [
        NotOrdered(line.sku, line.quantity)
        for line in delivery_note.lines
        if line.sku not in ordered_skus and line.quantity > 0
    ]
    return [*from_order, *not_ordered]


def fully_matches(order: PurchaseOrder, delivery_note: DeliveryNote) -> bool:
    """True if every SKU ordered arrives in its exact quantity and nothing else arrives."""
    return all(isinstance(result, Match) for result in compare(order, delivery_note))


@dataclass(frozen=True, slots=True)
class Delivered:
    """Everything invoiced for this SKU arrived. Nothing to claim."""

    sku: Sku


@dataclass(frozen=True, slots=True)
class NotDelivered:
    """Invoiced more than arrived: the units never delivered and what they were billed at."""

    sku: Sku
    units: int
    amount: Decimal


type BillingResult = Delivered | NotDelivered


def check_line(sku: Sku, billed: int, delivered: int, unit_price: Decimal) -> BillingResult:
    """Compares the units invoiced of a SKU with the units received.

    Receiving as much as invoiced, or more, leaves nothing to claim.
    """
    if delivered >= billed:
        return Delivered(sku)
    units = billed - delivered
    return NotDelivered(sku, units, units * unit_price)


def check_invoice(invoice: Invoice, delivery_note: DeliveryNote) -> list[BillingResult]:
    """One result per invoiced SKU, in the invoice's order.

    A SKU that arrived and was not invoiced gets no result: there is nothing to claim
    for it and the invoice puts no price on it.
    """
    delivered = {line.sku: line.quantity for line in delivery_note.lines}
    return [
        check_line(line.sku, line.quantity, delivered.get(line.sku, 0), line.unit_price)
        for line in invoice.lines
    ]


@dataclass(frozen=True, slots=True)
class CreditNote:
    """What to claim back: the lines invoiced and not delivered, and their total."""

    lines: tuple[NotDelivered, ...]
    total: Decimal


def credit_note(invoice: Invoice, delivery_note: DeliveryNote) -> CreditNote:
    """The amount to claim for the invoice, without VAT."""
    claimed = tuple(
        result
        for result in check_invoice(invoice, delivery_note)
        if isinstance(result, NotDelivered)
    )
    return CreditNote(claimed, sum((line.amount for line in claimed), Decimal("0")))


def describe_credit_note(note: CreditNote) -> str:
    """The text of the claim sent to the supplier: one line per SKU, then the total."""
    if not note.lines:
        return "Nothing to claim."
    claims = [
        f"{line.sku}: {line.units} {'unit' if line.units == 1 else 'units'} not delivered, "
        f"{line.amount:.2f} €"
        for line in note.lines
    ]
    return "\n".join([*claims, f"Total to claim: {note.total:.2f} €"])


def fully_delivered(invoice: Invoice, delivery_note: DeliveryNote) -> bool:
    """True if every invoiced SKU arrived in at least its invoiced quantity."""
    return all(isinstance(result, Delivered) for result in check_invoice(invoice, delivery_note))


@dataclass(frozen=True, slots=True)
class Reconciliation:
    """The two comparisons of a delivery note in one answer: against the order and the invoice."""

    delivery: tuple[Result, ...]
    credit: CreditNote
    clean: bool


def reconcile(
    order: PurchaseOrder, delivery_note: DeliveryNote, invoice: Invoice
) -> Reconciliation:
    """Compares the delivery note with the order and with the invoice.

    It is clean when the delivery note matches the order whole and everything invoiced arrived.
    """
    return Reconciliation(
        delivery=tuple(compare(order, delivery_note)),
        credit=credit_note(invoice, delivery_note),
        clean=fully_matches(order, delivery_note) and fully_delivered(invoice, delivery_note),
    )
