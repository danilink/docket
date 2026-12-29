import pytest

from docket.amounts import with_vat


def test_with_vat_applies_the_rate() -> None:
    assert with_vat(100.0, 0.21) == pytest.approx(121.0)


def test_with_vat_at_zero_percent_does_not_change_the_amount() -> None:
    assert with_vat(19.99, 0.0) == 19.99


def test_with_vat_at_the_reduced_rate() -> None:
    assert with_vat(50.0, 0.10) == pytest.approx(55.0)
