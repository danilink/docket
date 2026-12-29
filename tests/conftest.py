"""Shared fixtures. pytest discovers them just by being in conftest.py."""

from collections.abc import Callable

import pytest

from docket.documents import DeliveryNote, Line, PurchaseOrder, Sku

type MakeDeliveryNote = Callable[..., DeliveryNote]


def lines(quantities: dict[str, int]) -> tuple[Line, ...]:
    return tuple(Line(sku=Sku(sku), quantity=quantity) for sku, quantity in quantities.items())


@pytest.fixture
def order() -> PurchaseOrder:
    """The reference order: 20 screws and 50 washers."""
    return PurchaseOrder(reference="PED-1042", lines=lines({"screw-m6": 20, "washer-8": 50}))


@pytest.fixture
def make_delivery_note() -> MakeDeliveryNote:
    """Delivery note factory: `make_delivery_note(screw_m6=20)` → a note with that line."""

    def make(**quantities: int) -> DeliveryNote:
        by_sku = {name.replace("_", "-"): n for name, n in quantities.items()}
        return DeliveryNote(reference="ALB-7731", lines=lines(by_sku))

    return make
