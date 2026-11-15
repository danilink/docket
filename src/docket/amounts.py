"""Calculations with amounts. Amounts are Decimal, never float."""

from decimal import ROUND_HALF_UP, Decimal

CENT = Decimal("0.01")


def with_vat(base: Decimal, rate: Decimal) -> Decimal:
    """Amount with VAT, rounded to the cent. `rate` is a fraction: 0.21 for 21 %."""
    return (base * (1 + rate)).quantize(CENT, rounding=ROUND_HALF_UP)
