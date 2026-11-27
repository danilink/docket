from pathlib import Path

import pytest

from docket.metrics import Scorecard, wilson
from docket.options import (
    DECISIONS,
    DecisionRecord,
    Option,
    decision_problems,
    reference_of,
    shortfalls,
)

CANDIDATES = Path(__file__).parent.parent / "evals" / "candidates"


def card(exact: int, silent: int, seconds: float, calls: float = 1.0) -> Scorecard:
    return Scorecard(
        silent_errors=wilson(silent, 19),
        exact=wilson(exact, 19),
        reference=wilson(19, 19),
        line_precision=wilson(30, 30),
        line_recall=wilson(30, 30),
        reviewed=wilson(5, 19),
        refused=wilson(0, 19),
        seconds_per_document=seconds,
        calls_per_document=calls,
    )


def option(name: str, verdict: str, scorecard: Scorecard) -> Option:
    record = DecisionRecord.model_validate(
        {"option": name, "run": f"{name}.json", "verdict": verdict, "reason": "r", "lesson": "x"}
    )
    return Option(record, scorecard)


LFM3 = option("lfm3", "adopted", card(15, 0, 5.9))
SMALL = option("small", "rejected", card(14, 2, 1.0))


def test_the_adopted_option_is_the_reference_and_lacks_nothing() -> None:
    assert reference_of([LFM3, SMALL]) is LFM3
    assert shortfalls(LFM3, LFM3) == ()


def test_a_rejected_option_lacks_what_the_bar_asks() -> None:
    assert shortfalls(SMALL, LFM3) == (
        "silent errors: 2, at most 0 allowed",
        "exact: 14/19, at least 15 needed",
    )


def test_there_must_be_exactly_one_reference() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        reference_of([SMALL])


def test_every_decision_in_the_repository_has_its_run() -> None:
    records = DECISIONS.validate_json((CANDIDATES / "decisions.json").read_text())

    assert all((CANDIDATES / record.run).exists() for record in records)


def test_a_rejected_option_that_clears_the_bar_needs_a_reason_outside_it() -> None:
    good = option("good", "rejected", card(16, 0, 1.0))
    licensed = Option(
        good.record.model_copy(update={"outside_the_bar": "its licence forbids commercial use"}),
        good.card,
    )

    assert decision_problems([LFM3, SMALL]) == ()
    assert len(decision_problems([LFM3, good])) == 1
    assert decision_problems([LFM3, licensed]) == ()
    assert decision_problems([SMALL]) == ("exactly one option must be adopted, not 0",)
