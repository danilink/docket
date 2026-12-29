"""Operations on the quantities of an order and a delivery note."""


def register_delivery(pending: dict[str, int], sku: str, quantity: int) -> dict[str, int]:
    """Returns what is still pending after receiving `quantity` units of `sku`."""
    return {**pending, sku: pending[sku] - quantity}


def record_discrepancy(sku: str, discrepancies: list[str] | None = None) -> list[str]:
    """Returns the discrepancies with `sku` added at the end."""
    if discrepancies is None:
        discrepancies = []
    return [*discrepancies, sku]


def received_quantity(delivery_note: dict[str, int], sku: str) -> int | None:
    """Units of `sku` listed in the delivery note, or None if it is not listed."""
    return delivery_note.get(sku)


def delivery_status(delivery_note: dict[str, int], sku: str) -> str:
    received = received_quantity(delivery_note, sku)
    if received is None:
        return "not in the delivery note"
    return f"received {received} units"


def merge_delivery_notes(first: dict[str, int], second: dict[str, int]) -> dict[str, int]:
    """Adds up the quantities of two partial deliveries of the same order."""
    total = dict(first)
    for sku, quantity in second.items():
        total[sku] = total.get(sku, 0) + quantity
    return total


def pending_skus(order: dict[str, int], delivery_note: dict[str, int]) -> list[str]:
    """SKUs of which less than ordered has been received."""
    return [sku for sku, ordered in order.items() if delivery_note.get(sku, 0) < ordered]
