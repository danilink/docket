"""Operations on the quantities of an order and a delivery note."""

from collections.abc import Mapping, Sequence


def register_delivery(pending: Mapping[str, int], sku: str, quantity: int) -> dict[str, int]:
    """Returns what is still pending after receiving `quantity` units of `sku`."""
    return {**pending, sku: pending[sku] - quantity}


def record_discrepancy(sku: str, discrepancies: Sequence[str] = ()) -> list[str]:
    """Returns the discrepancies with `sku` added at the end."""
    return [*discrepancies, sku]


def received_quantity(delivery_note: Mapping[str, int], sku: str) -> int | None:
    """Units of `sku` listed in the delivery note, or None if it is not listed."""
    return delivery_note.get(sku)


def delivery_status(delivery_note: Mapping[str, int], sku: str) -> str:
    received = received_quantity(delivery_note, sku)
    if received is None:
        return "not in the delivery note"
    return f"received {received} units"


def merge_delivery_notes(first: Mapping[str, int], second: Mapping[str, int]) -> dict[str, int]:
    """Adds up the quantities of two partial deliveries of the same order."""
    total = dict(first)
    for sku, quantity in second.items():
        total[sku] = total.get(sku, 0) + quantity
    return total


def pending_skus(order: Mapping[str, int], delivery_note: Mapping[str, int]) -> list[str]:
    """SKUs of which less than ordered has been received."""
    return [sku for sku, ordered in order.items() if delivery_note.get(sku, 0) < ordered]
