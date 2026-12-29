"""Calculations with amounts."""


def with_vat(base: float, rate: float) -> float:
    """Amount with VAT. `rate` is a fraction: 0.21 for 21 %."""
    return base * (1 + rate)
