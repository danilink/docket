from decimal import Decimal

from docket.amounts import with_vat


def test_with_vat_applies_the_rate() -> None:
    assert with_vat(Decimal("100"), Decimal("0.21")) == Decimal("121.00")


def test_with_vat_at_zero_percent_does_not_change_the_amount() -> None:
    assert with_vat(Decimal("19.99"), Decimal("0")) == Decimal("19.99")


def test_with_vat_rounds_half_up_to_the_cent() -> None:
    assert with_vat(Decimal("19.99"), Decimal("0.21")) == Decimal("24.19")
    assert with_vat(Decimal("0.125"), Decimal("0")) == Decimal("0.13")


def test_decimal_amounts_add_up_exactly() -> None:
    zero = Decimal("0")
    assert with_vat(Decimal("0.1"), zero) + with_vat(Decimal("0.2"), zero) == Decimal("0.3")
