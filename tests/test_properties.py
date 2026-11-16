"""Property-based tests: claims that must hold for any data."""

from decimal import Decimal

from hypothesis import given
from hypothesis import strategies as st

from docket.amounts import with_vat
from docket.batch import read_delivery_notes, summarize
from docket.comparison import Match, compare, credit_note, fully_delivered
from docket.documents import DeliveryNote, Invoice, InvoiceLine, Line, PurchaseOrder, Sku

amounts = st.decimals(min_value=0, max_value=1_000_000, places=2)
rates = st.sampled_from([Decimal("0"), Decimal("0.04"), Decimal("0.10"), Decimal("0.21")])

SKUS = ["screw-m6", "washer-8", "nut-m6", "bolt-m8", "rivet-4"]
quantities_by_sku = st.dictionaries(
    keys=st.sampled_from(SKUS), values=st.integers(min_value=0, max_value=1000)
)

# Prices above zero: a free unit would be claimed without adding any money to the total.
prices = st.decimals(min_value=Decimal("0.01"), max_value=Decimal("100"), places=2)
priced_quantities_by_sku = st.dictionaries(
    keys=st.sampled_from(SKUS),
    values=st.tuples(st.integers(min_value=0, max_value=1000), prices),
)


def lines(quantities: dict[str, int]) -> tuple[Line, ...]:
    return tuple(Line(sku=Sku(sku), quantity=quantity) for sku, quantity in quantities.items())


def invoice_of(priced: dict[str, tuple[int, Decimal]]) -> Invoice:
    """An invoice whose declared total adds up, which is what its validator demands."""
    invoice_lines = tuple(
        InvoiceLine(sku=Sku(sku), quantity=quantity, unit_price=price)
        for sku, (quantity, price) in priced.items()
    )
    total = sum((line.quantity * line.unit_price for line in invoice_lines), Decimal("0"))
    return Invoice(reference="FAC-1", lines=invoice_lines, total=total)


invoices = priced_quantities_by_sku.map(invoice_of)


@given(base=amounts)
def test_with_vat_at_zero_does_not_change_the_amount(base: Decimal) -> None:
    assert with_vat(base, Decimal("0")) == base


@given(base=amounts, rate=rates)
def test_with_vat_never_lowers_the_amount_and_has_two_decimals(
    base: Decimal, rate: Decimal
) -> None:
    result = with_vat(base, rate)

    assert result >= base
    assert result == result.quantize(Decimal("0.01"))


@given(quantities=quantities_by_sku)
def test_a_delivery_note_identical_to_the_order_fully_matches(quantities: dict[str, int]) -> None:
    order = PurchaseOrder(reference="PED-1", lines=lines(quantities))
    delivery_note = DeliveryNote(reference="ALB-1", lines=lines(quantities))

    assert compare(order, delivery_note) == [Match(line.sku) for line in order.lines]


@given(ordered=quantities_by_sku, received=quantities_by_sku)
def test_compare_gives_one_result_per_sku_ordered_or_arrived(
    ordered: dict[str, int], received: dict[str, int]
) -> None:
    """A SKU nobody ordered and of which nothing arrives gets no result."""
    order = PurchaseOrder(reference="PED-1", lines=lines(ordered))
    delivery_note = DeliveryNote(reference="ALB-1", lines=lines(received))

    results = compare(order, delivery_note)

    arrived = {sku for sku, quantity in received.items() if quantity > 0}
    assert sorted(result.sku for result in results) == sorted(set(ordered) | arrived)


@given(invoice=invoices, delivered=quantities_by_sku)
def test_the_credit_note_total_is_the_sum_of_its_lines(
    invoice: Invoice, delivered: dict[str, int]
) -> None:
    note = credit_note(invoice, DeliveryNote(reference="ALB-1", lines=lines(delivered)))

    assert note.total == sum((line.amount for line in note.lines), Decimal("0"))


@given(invoice=invoices, delivered=quantities_by_sku)
def test_a_credit_note_never_claims_more_than_the_invoice(
    invoice: Invoice, delivered: dict[str, int]
) -> None:
    note = credit_note(invoice, DeliveryNote(reference="ALB-1", lines=lines(delivered)))

    assert note.total <= invoice.total


@given(invoice=invoices, delivered=quantities_by_sku)
def test_there_is_nothing_to_claim_exactly_when_everything_invoiced_arrived(
    invoice: Invoice, delivered: dict[str, int]
) -> None:
    delivery_note = DeliveryNote(reference="ALB-1", lines=lines(delivered))

    total = credit_note(invoice, delivery_note).total

    assert (total == Decimal("0")) is fully_delivered(invoice, delivery_note)


VALID = '{"reference": "alb-1", "lines": [{"sku": "screw-m6", "quantity": 20}]}'
texts = st.lists(st.one_of(st.just(VALID), st.text(max_size=30)))


@given(batch=texts)
def test_summarize_neither_loses_nor_invents_readings(batch: list[str]) -> None:
    summary = summarize(read_delivery_notes(batch))

    assert summary.valid + len(summary.errors) == len(batch)
