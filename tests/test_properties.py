"""Property-based tests: claims that must hold for any data."""

from decimal import Decimal

from hypothesis import given
from hypothesis import strategies as st

from docket.amounts import with_vat
from docket.batch import read_delivery_notes, summarize
from docket.comparison import Match, compare
from docket.documents import DeliveryNote, Line, PurchaseOrder, Sku

amounts = st.decimals(min_value=0, max_value=1_000_000, places=2)
rates = st.sampled_from([Decimal("0"), Decimal("0.04"), Decimal("0.10"), Decimal("0.21")])

SKUS = ["screw-m6", "washer-8", "nut-m6", "bolt-m8", "rivet-4"]
quantities_by_sku = st.dictionaries(
    keys=st.sampled_from(SKUS), values=st.integers(min_value=0, max_value=1000)
)


def lines(quantities: dict[str, int]) -> tuple[Line, ...]:
    return tuple(Line(sku=Sku(sku), quantity=quantity) for sku, quantity in quantities.items())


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


VALID = '{"reference": "alb-1", "lines": [{"sku": "screw-m6", "quantity": 20}]}'
texts = st.lists(st.one_of(st.just(VALID), st.text(max_size=30)))


@given(batch=texts)
def test_summarize_neither_loses_nor_invents_readings(batch: list[str]) -> None:
    summary = summarize(read_delivery_notes(batch))

    assert summary.valid + len(summary.errors) == len(batch)
