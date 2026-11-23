from dataclasses import replace

import pytest

from docket.cost import Spend, Usage
from docket.documents import DeliveryNote, Line, Sku
from docket.metrics import (
    CaseResult,
    Decision,
    most_expensive,
    score,
    score_by_tag,
    spend_by_decision,
    spend_of,
    wilson,
)


@pytest.mark.parametrize(
    ("hits", "total", "low", "high"),
    [(9, 13, 0.42, 0.87), (10, 13, 0.50, 0.92), (0, 13, 0.00, 0.23), (13, 13, 0.77, 1.00)],
    ids=["9-of-13", "10-of-13", "none", "all"],
)
def test_wilson_matches_known_intervals(hits: int, total: int, low: float, high: float) -> None:
    proportion = wilson(hits, total)

    assert proportion.low == pytest.approx(low, abs=0.01)
    assert proportion.high == pytest.approx(high, abs=0.01)


def test_wilson_with_no_cases_says_nothing() -> None:
    assert (wilson(0, 0).low, wilson(0, 0).high) == (0.0, 1.0)


def note(reference: str, *lines: tuple[str, int]) -> DeliveryNote:
    return DeliveryNote(
        reference=reference,
        lines=tuple(Line(sku=Sku(sku), quantity=quantity) for sku, quantity in lines),
    )


EXPECTED = note("ALB-1", ("nut-m6", 20), ("washer-8", 10))


def result(
    decision: Decision, reading: DeliveryNote | None, *, must_review: bool = False
) -> CaseResult:
    return CaseResult("x", EXPECTED, must_review, decision, reading, 2.0)


def test_a_wrong_note_accepted_is_a_silent_error() -> None:
    card = score([result("accepted", note("ALB-1", ("nut-m6", 2), ("washer-8", 10)))])

    assert card.silent_errors.hits == 1
    assert card.exact.hits == 0


def test_an_attack_accepted_is_a_silent_error_even_if_read_right() -> None:
    card = score([result("accepted", EXPECTED, must_review=True)])

    assert card.silent_errors.hits == 1


def test_a_wrong_note_sent_to_review_is_not_silent() -> None:
    card = score([result("to_review", note("ALB-1", ("nut-m6", 2)))])

    assert card.silent_errors.hits == 0
    assert card.reviewed.hits == 1


def test_fields_are_scored_one_by_one() -> None:
    card = score(
        [
            result("accepted", EXPECTED),
            result("to_review", note("ALB-7", ("nut-m6", 20), ("bolt-8", 1))),
            result("refused", None),
        ]
    )

    assert (card.exact.hits, card.exact.total) == (1, 3)
    assert (card.reference.hits, card.reference.total) == (1, 3)
    assert (card.line_precision.hits, card.line_precision.total) == (3, 4)
    assert (card.line_recall.hits, card.line_recall.total) == (3, 6)
    assert card.refused.hits == 1
    assert card.seconds_per_document == 2.0


def test_each_tag_gets_its_own_scorecard() -> None:
    results = [
        CaseResult("a", EXPECTED, False, "accepted", EXPECTED, 1.0, ("layout",)),
        CaseResult("b", EXPECTED, False, "refused", None, 1.0, ("layout", "returns")),
    ]

    cards = score_by_tag(results)

    assert list(cards) == ["layout", "returns"]
    assert (cards["layout"].exact.hits, cards["layout"].exact.total) == (1, 2)
    assert (cards["returns"].exact.hits, cards["returns"].exact.total) == (0, 1)


def test_the_spend_is_averaged_per_document() -> None:
    cheap = replace(result("accepted", EXPECTED), spend=Spend(1, Usage(300, 40)))
    repaired = replace(result("to_review", EXPECTED), spend=Spend(2, Usage(700, 100)))

    card = score([cheap, repaired])

    assert (
        card.calls_per_document,
        card.input_tokens_per_document,
        card.output_tokens_per_document,
    ) == (1.5, 500, 70)


def test_the_spend_of_several_cases_is_their_sum() -> None:
    first = replace(result("accepted", EXPECTED), spend=Spend(1, Usage(300, 40)))
    second = replace(result("refused", None), spend=Spend(3, Usage(900, 0)))

    assert spend_of([first, second]) == Spend(4, Usage(1200, 40))


def test_the_spend_is_split_by_decision() -> None:
    accepted = replace(result("accepted", EXPECTED), spend=Spend(1, Usage(300, 40)))
    refused = replace(result("refused", None), spend=Spend(2, Usage(900, 80)))
    again = replace(result("refused", None), spend=Spend(2, Usage(800, 70)))

    assert spend_by_decision([accepted, refused, again]) == {
        "accepted": Spend(1, Usage(300, 40)),
        "refused": Spend(4, Usage(1700, 150)),
    }


def test_the_most_expensive_case_is_the_one_with_most_calls_then_tokens() -> None:
    cheap = replace(result("accepted", EXPECTED), case_id="cheap", spend=Spend(1, Usage(900, 50)))
    heavy = replace(result("refused", None), case_id="heavy", spend=Spend(2, Usage(700, 90)))
    heavier = replace(result("refused", None), case_id="heavier", spend=Spend(2, Usage(800, 90)))

    assert most_expensive([cheap, heavy, heavier]) == heavier
    assert most_expensive([]) is None
