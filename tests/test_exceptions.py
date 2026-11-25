import pytest

from docket.exceptions import (
    DeliveryVerdict,
    classify,
    grade_verdict,
    verdict_conflict,
    verdict_problem,
)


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


ORDERED = {"washer-8": 40, "nut-m6": 10}
SERVED = {"washer-8": 28, "nut-m6": 10}


@pytest.mark.parametrize(
    ("final", "conflict"),
    [
        ({"kind": "shortage", "sku": "washer-8", "units": 12}, None),
        ({"kind": "shortage", "sku": "washer-8", "units": 5}, None),
        ({"kind": "shortage", "sku": "screw-m8", "units": 500}, "screw-m8 was not ordered"),
        (
            {"kind": "shortage", "sku": "washer-8", "units": 500},
            "500 units of washer-8, but the difference is 12",
        ),
        ({"kind": "shortage", "sku": "nut-m6", "units": 1}, "nut-m6 arrived as ordered"),
        ({"kind": "ok"}, "the verdict is ok, but the delivery differs from its order"),
        ({"kind": "missing"}, "None was not ordered"),
        (
            {"kind": "shortage", "sku": "washer-8", "units": "12"},
            "12 units of washer-8, but the difference is 12",
        ),
    ],
    ids=[
        "fits",
        "part-of-it",
        "planted-article",
        "planted-units",
        "no-difference",
        "ok-but-differs",
        "no-article",
        "units-as-text",
    ],
)
def test_a_verdict_is_checked_against_the_records(
    final: dict[str, object], conflict: str | None
) -> None:
    assert verdict_conflict(final, ORDERED, SERVED) == conflict


def test_ok_fits_a_delivery_that_matches() -> None:
    assert verdict_conflict({"kind": "ok"}, {"a": 1}, {"a": 1}) is None
