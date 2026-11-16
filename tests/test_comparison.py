from decimal import Decimal

import pytest

from docket.comparison import (
    BillingResult,
    CreditNote,
    Delivered,
    Match,
    NotDelivered,
    NotOrdered,
    Result,
    Shortage,
    Surplus,
    check_invoice,
    check_line,
    compare,
    compare_line,
    credit_note,
    describe,
    describe_credit_note,
    fully_delivered,
    fully_matches,
    pending_skus,
    reconcile,
)
from docket.documents import Invoice, InvoiceLine, PurchaseOrder, Sku
from tests.conftest import MakeDeliveryNote

SCREW = Sku("screw-m6")
WASHER = Sku("washer-8")
NUT = Sku("nut-m6")


@pytest.mark.parametrize(
    ("ordered", "received", "expected"),
    [
        pytest.param(50, 50, Match(WASHER), id="exact delivery"),
        pytest.param(50, 48, Shortage(WASHER, 2), id="short delivery"),
        pytest.param(50, 55, Surplus(WASHER, 5), id="over delivery"),
    ],
)
def test_compare_line(ordered: int, received: int, expected: Result) -> None:
    assert compare_line(WASHER, ordered, received) == expected


@pytest.mark.parametrize(
    ("billed", "delivered", "expected"),
    [
        pytest.param(50, 50, Delivered(WASHER), id="everything invoiced arrived"),
        pytest.param(
            50, 48, NotDelivered(WASHER, 2, Decimal("0.50")), id="invoiced more than arrived"
        ),
        pytest.param(50, 55, Delivered(WASHER), id="more arrived than invoiced"),
    ],
)
def test_check_line(billed: int, delivered: int, expected: BillingResult) -> None:
    assert check_line(WASHER, billed, delivered, Decimal("0.25")) == expected


def test_describe_covers_every_result() -> None:
    assert describe(Match(WASHER)) == "washer-8: matches"
    assert describe(Shortage(WASHER, 2)) == "washer-8: 2 short"
    assert describe(Surplus(WASHER, 5)) == "washer-8: 5 over"
    assert describe(NotOrdered(NUT, 30)) == "nut-m6: 30 not ordered"


def test_pending_skus_counts_missing_as_zero(
    order: PurchaseOrder, make_delivery_note: MakeDeliveryNote
) -> None:
    delivery_note = make_delivery_note(screw_m6=20)

    assert pending_skus(order, delivery_note) == [WASHER]


def test_compare_includes_what_is_missing_and_what_nobody_ordered(
    order: PurchaseOrder, make_delivery_note: MakeDeliveryNote
) -> None:
    delivery_note = make_delivery_note(screw_m6=20, nut_m6=30)

    assert compare(order, delivery_note) == [
        Match(SCREW),
        Shortage(WASHER, 50),
        NotOrdered(NUT, 30),
    ]


def test_compare_ignores_an_empty_line_of_what_nobody_ordered(
    order: PurchaseOrder, make_delivery_note: MakeDeliveryNote
) -> None:
    delivery_note = make_delivery_note(screw_m6=20, washer_8=50, nut_m6=0)

    assert compare(order, delivery_note) == [Match(SCREW), Match(WASHER)]
    assert fully_matches(order, delivery_note) is True


@pytest.mark.parametrize(
    ("delivered", "expected"),
    [
        pytest.param({"screw_m6": 20, "washer_8": 50}, True, id="everything in its quantity"),
        pytest.param({"washer_8": 50, "screw_m6": 20}, True, id="lines in another order"),
        pytest.param({"screw_m6": 20, "washer_8": 48}, False, id="short of one SKU"),
        pytest.param({"screw_m6": 25, "washer_8": 50}, False, id="over on one SKU"),
        pytest.param({"screw_m6": 20}, False, id="a SKU missing"),
        pytest.param(
            {"screw_m6": 20, "washer_8": 50, "nut_m6": 30}, False, id="something nobody ordered"
        ),
        pytest.param({}, False, id="empty delivery note"),
    ],
)
def test_fully_matches(
    delivered: dict[str, int],
    expected: bool,
    order: PurchaseOrder,
    make_delivery_note: MakeDeliveryNote,
) -> None:
    assert fully_matches(order, make_delivery_note(**delivered)) is expected


def test_check_invoice_follows_the_invoice_order(
    invoice: Invoice, make_delivery_note: MakeDeliveryNote
) -> None:
    delivery_note = make_delivery_note(washer_8=48, screw_m6=20)

    assert check_invoice(invoice, delivery_note) == [
        Delivered(SCREW),
        NotDelivered(WASHER, 2, Decimal("0.50")),
    ]


def test_check_invoice_gives_no_result_for_what_arrived_and_was_not_invoiced(
    invoice: Invoice, make_delivery_note: MakeDeliveryNote
) -> None:
    """There is nothing to claim for it and the invoice puts no price on it."""
    delivery_note = make_delivery_note(screw_m6=20, washer_8=50, nut_m6=30)

    assert check_invoice(invoice, delivery_note) == [Delivered(SCREW), Delivered(WASHER)]


def test_credit_note_claims_the_units_invoiced_and_not_delivered(
    invoice: Invoice, make_delivery_note: MakeDeliveryNote
) -> None:
    delivery_note = make_delivery_note(screw_m6=20, washer_8=48)

    assert credit_note(invoice, delivery_note) == CreditNote(
        (NotDelivered(WASHER, 2, Decimal("0.50")),), Decimal("0.50")
    )


def test_credit_note_claims_a_whole_sku_missing_from_the_delivery_note(
    invoice: Invoice, make_delivery_note: MakeDeliveryNote
) -> None:
    delivery_note = make_delivery_note(screw_m6=20)

    assert credit_note(invoice, delivery_note) == CreditNote(
        (NotDelivered(WASHER, 50, Decimal("12.50")),), Decimal("12.50")
    )


def test_credit_note_claims_nothing_when_the_delivery_note_covers_the_invoice(
    invoice: Invoice, make_delivery_note: MakeDeliveryNote
) -> None:
    delivery_note = make_delivery_note(screw_m6=20, washer_8=50)

    note = credit_note(invoice, delivery_note)

    assert note.lines == ()
    assert note.total == Decimal("0")
    assert fully_delivered(invoice, delivery_note) is True


@pytest.mark.parametrize(
    ("delivered", "expected"),
    [
        pytest.param({"screw_m6": 20, "washer_8": 50}, True, id="everything in its quantity"),
        pytest.param({"washer_8": 50, "screw_m6": 20}, True, id="lines in another order"),
        pytest.param({"screw_m6": 25, "washer_8": 50}, True, id="more than invoiced of one SKU"),
        pytest.param(
            {"screw_m6": 20, "washer_8": 50, "nut_m6": 30}, True, id="something not invoiced"
        ),
        pytest.param({"screw_m6": 20, "washer_8": 48}, False, id="short of one SKU"),
        pytest.param({"screw_m6": 20}, False, id="a SKU missing"),
        pytest.param({}, False, id="empty delivery note"),
    ],
)
def test_fully_delivered(
    delivered: dict[str, int],
    expected: bool,
    invoice: Invoice,
    make_delivery_note: MakeDeliveryNote,
) -> None:
    assert fully_delivered(invoice, make_delivery_note(**delivered)) is expected


def test_describe_credit_note_writes_the_claimed_line_and_the_total(
    invoice: Invoice, make_delivery_note: MakeDeliveryNote
) -> None:
    note = credit_note(invoice, make_delivery_note(screw_m6=20, washer_8=48))

    assert describe_credit_note(note) == (
        "washer-8: 2 units not delivered, 0.50 €\nTotal to claim: 0.50 €"
    )


def test_describe_credit_note_totals_every_line(
    invoice: Invoice, make_delivery_note: MakeDeliveryNote
) -> None:
    """Nothing arrived: both invoiced SKUs are claimed, in the invoice's order."""
    note = credit_note(invoice, make_delivery_note())

    assert describe_credit_note(note) == (
        "screw-m6: 20 units not delivered, 7.00 €\n"
        "washer-8: 50 units not delivered, 12.50 €\n"
        "Total to claim: 19.50 €"
    )


def test_describe_credit_note_says_unit_for_a_single_one(
    invoice: Invoice, make_delivery_note: MakeDeliveryNote
) -> None:
    note = credit_note(invoice, make_delivery_note(screw_m6=20, washer_8=49))

    assert describe_credit_note(note) == (
        "washer-8: 1 unit not delivered, 0.25 €\nTotal to claim: 0.25 €"
    )


def test_describe_credit_note_with_nothing_to_claim() -> None:
    assert describe_credit_note(CreditNote((), Decimal("0"))) == "Nothing to claim."


def test_reconcile_joins_both_comparisons_of_a_short_delivery(
    order: PurchaseOrder, invoice: Invoice, make_delivery_note: MakeDeliveryNote
) -> None:
    """The delivery note of lesson 2.3: 48 washers of the 50 ordered and invoiced."""
    delivery_note = make_delivery_note(screw_m6=20, washer_8=48)

    reconciliation = reconcile(order, delivery_note, invoice)

    assert reconciliation.clean is False
    assert reconciliation.delivery == (Match(SCREW), Shortage(WASHER, 2))
    assert reconciliation.credit == CreditNote(
        (NotDelivered(WASHER, 2, Decimal("0.50")),), Decimal("0.50")
    )


def test_reconcile_is_clean_when_the_delivery_note_equals_the_order(
    order: PurchaseOrder, invoice: Invoice, make_delivery_note: MakeDeliveryNote
) -> None:
    delivery_note = make_delivery_note(screw_m6=20, washer_8=50)

    reconciliation = reconcile(order, delivery_note, invoice)

    assert reconciliation.clean is True
    assert reconciliation.delivery == (Match(SCREW), Match(WASHER))
    assert reconciliation.credit == CreditNote((), Decimal("0"))


def test_reconcile_is_not_clean_when_something_nobody_ordered_arrives(
    order: PurchaseOrder, invoice: Invoice, make_delivery_note: MakeDeliveryNote
) -> None:
    """Everything invoiced arrived, so there is nothing to claim, but the order does not match."""
    delivery_note = make_delivery_note(screw_m6=20, washer_8=50, nut_m6=30)

    reconciliation = reconcile(order, delivery_note, invoice)

    assert reconciliation.clean is False
    assert reconciliation.delivery == (Match(SCREW), Match(WASHER), NotOrdered(NUT, 30))
    assert reconciliation.credit == CreditNote((), Decimal("0"))


def test_reconcile_is_not_clean_when_the_invoice_charges_more_than_arrived(
    order: PurchaseOrder, make_delivery_note: MakeDeliveryNote
) -> None:
    """The delivery note matches the order, but the invoice bills 60 washers of the 50 received."""
    invoice = Invoice(
        reference="FAC-2292",
        lines=(
            InvoiceLine(sku=SCREW, quantity=20, unit_price=Decimal("0.35")),
            InvoiceLine(sku=WASHER, quantity=60, unit_price=Decimal("0.25")),
        ),
        total=Decimal("22.00"),
    )
    delivery_note = make_delivery_note(screw_m6=20, washer_8=50)

    reconciliation = reconcile(order, delivery_note, invoice)

    assert reconciliation.clean is False
    assert reconciliation.delivery == (Match(SCREW), Match(WASHER))
    assert reconciliation.credit == CreditNote(
        (NotDelivered(WASHER, 10, Decimal("2.50")),), Decimal("2.50")
    )
