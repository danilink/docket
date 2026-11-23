import pytest

from docket.documents import Sku
from docket.lexical import (
    CONFUSABLE_COST,
    decide_lexical,
    distance,
    lexical_ranking,
    looks_like_sku,
)

SKUS = [Sku(sku) for sku in ("washer-6", "washer-8", "washer-10", "bracket-l", "bracket-t")]


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ("washer-8", "washer-8", 0.0),
        ("washer-6", "washer-8", 1.0),
        ("washer-8", "washer-10", 2.0),
        ("nut", "nuts", 1.0),
        ("washer-b", "washer-8", CONFUSABLE_COST),
        ("bracket-1", "bracket-l", CONFUSABLE_COST),
    ],
    ids=["same", "one-change", "two-changes", "one-more", "b-for-8", "1-for-l"],
)
def test_the_distance_counts_changes_and_charges_less_for_lookalikes(
    first: str, second: str, expected: float
) -> None:
    assert distance(first, second) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("text", "expected"),
    [("washer-b", True), ("nut-m6-nyloc", True), ("arandela de 8 mm", False), ("teflón", False)],
    ids=["misread", "long", "description", "one-word"],
)
def test_a_sku_has_a_shape(text: str, expected: bool) -> None:
    assert looks_like_sku(text) is expected


def test_the_lookalike_wins_where_a_plain_distance_ties() -> None:
    ranked = lexical_ranking("washer-b", SKUS)

    assert ranked[0] == (Sku("washer-8"), pytest.approx(CONFUSABLE_COST))
    assert ranked[1][1] == pytest.approx(1.0)


def test_a_close_sku_well_ahead_of_the_next_is_a_match() -> None:
    assert decide_lexical(lexical_ranking("bracket-1", SKUS)) == Sku("bracket-l")


def test_two_skus_equally_close_are_not_a_match() -> None:
    assert decide_lexical(lexical_ranking("washer-9", SKUS)) is None


def test_a_sku_too_far_from_everything_is_not_a_match() -> None:
    assert decide_lexical(lexical_ranking("hinge-60", SKUS)) is None
