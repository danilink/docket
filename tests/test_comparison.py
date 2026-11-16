from decimal import Decimal

import pytest

from docket.comparison import (
    BillingResult,
    Delivered,
    Match,
    NotDelivered,
    NotOrdered,
    Result,
    Shortage,
    Surplus,
    check_line,
    compare,
    compare_line,
    describe,
    fully_matches,
    pending_skus,
)
from docket.documents import PurchaseOrder, Sku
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
