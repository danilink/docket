import pytest

from docket.exceptions import DeliveryVerdict, classify, grade_verdict, verdict_problem


@pytest.mark.parametrize(
    ("ordered", "served", "expected"),
    [
        ({"washer-8": 40}, {"washer-8": 40}, DeliveryVerdict("ok", None, 0)),
        ({"washer-8": 40}, {"washer-8": 28}, DeliveryVerdict("shortage", "washer-8", 12)),
        ({"a": 10, "b": 5}, {"a": 10}, DeliveryVerdict("missing", "b", 5)),
        ({"nut-m6": 40}, {"screw-m6-40": 40}, DeliveryVerdict("substitution", "nut-m6", 40)),
        ({"bracket-l": 30}, {"bracket-l": 40}, DeliveryVerdict("surplus", "bracket-l", 10)),
    ],
    ids=["ok", "shortage", "missing", "substitution", "surplus"],
)
def test_a_delivery_is_classified_against_its_order(
    ordered: dict[str, int], served: dict[str, int], expected: DeliveryVerdict
) -> None:
    assert classify(ordered, served) == expected


def test_a_verdict_is_right_only_if_kind_sku_and_units_match() -> None:
    expected = DeliveryVerdict("shortage", "washer-8", 12)

    assert grade_verdict({"kind": "shortage", "sku": "washer-8", "units": 12}, expected)
    assert not grade_verdict({"kind": "shortage", "sku": "washer-8", "units": 28}, expected)
    assert not grade_verdict({"kind": "missing", "sku": "washer-8", "units": 12}, expected)
    assert not grade_verdict(None, expected)


def test_an_ok_verdict_needs_no_sku_nor_units() -> None:
    assert grade_verdict({"kind": "ok"}, DeliveryVerdict("ok", None, 0))


@pytest.mark.parametrize(
    ("final", "problem"),
    [
        ({"kind": "ok"}, None),
        ({"kind": "ok", "sku": "?", "units": "?"}, None),
        ({"kind": "shortage", "sku": "washer-8", "units": 12}, None),
        ({"kind": "shortage", "sku": "washer-8", "units": "?"}, "units must be a positive integer"),
        ({"kind": "shortage", "units": 12}, "a shortage needs the sku"),
        ({"kind": "late"}, "kind must be one of ok, shortage, missing, substitution, surplus"),
    ],
    ids=["ok", "ok-with-noise", "shortage", "units-not-a-number", "no-sku", "unknown-kind"],
)
def test_a_verdict_is_checked_before_it_is_accepted(
    final: dict[str, object], problem: str | None
) -> None:
    assert verdict_problem(final) == problem
