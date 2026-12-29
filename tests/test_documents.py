from dataclasses import FrozenInstanceError, replace

import pytest

from docket.documents import DeliveryNote, Line, PurchaseOrder, Sku, first, total_units

SCREW = Line(Sku("screw-m6"), 20)
WASHER = Line(Sku("washer-8"), 50)


def test_two_lines_with_the_same_data_are_equal() -> None:
    assert Line(Sku("screw-m6"), 20) == SCREW


def test_a_line_cannot_be_modified() -> None:
    with pytest.raises(FrozenInstanceError):
        SCREW.quantity = 0  # pyright: ignore[reportAttributeAccessIssue]


def test_replace_returns_a_new_line() -> None:
    partial = replace(WASHER, quantity=48)

    assert partial == Line(Sku("washer-8"), 48)
    assert WASHER.quantity == 50


def test_total_units_works_for_orders_and_delivery_notes() -> None:
    assert total_units(PurchaseOrder("PED-1042", (SCREW, WASHER))) == 70
    assert total_units(DeliveryNote("ALB-7731", (SCREW,))) == 20


def test_first_returns_none_if_nothing_matches() -> None:
    lines = (SCREW, WASHER)

    assert first(lines, lambda line: line.quantity > 30) == WASHER
    assert first(lines, lambda line: line.quantity > 99) is None
