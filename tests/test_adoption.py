from dataclasses import replace

import pytest

from docket.adoption import BAR_10_1, AdoptionBar, adoption_problems
from docket.metrics import Proportion, Scorecard


def proportion(hits: int, total: int = 19) -> Proportion:
    return Proportion(hits, total, 0.0, 1.0)


REFERENCE = Scorecard(
    silent_errors=proportion(0),
    exact=proportion(15),
    reference=proportion(17),
    line_precision=proportion(33, 36),
    line_recall=proportion(33, 38),
    reviewed=proportion(7),
    refused=proportion(1),
    seconds_per_document=5.9,
)
GOOD = replace(REFERENCE, exact=proportion(16), seconds_per_document=1.0, calls_per_document=1.0)


def test_a_candidate_that_clears_every_line_of_the_bar_has_no_problems() -> None:
    assert adoption_problems(GOOD, REFERENCE) == ()


@pytest.mark.parametrize(
    ("candidate", "problem"),
    [
        (replace(GOOD, silent_errors=proportion(1)), "silent errors: 1, at most 0 allowed"),
        (replace(GOOD, exact=proportion(14)), "exact: 14/19, at least 15 needed"),
        (
            replace(GOOD, seconds_per_document=5.9),
            "seconds per note: 5.9, not below the reference's 5.9",
        ),
        (
            replace(GOOD, seconds_per_document=0.0, calls_per_document=0.0),
            "seconds per note: not measured, the run made no model calls",
        ),
    ],
    ids=["silent", "exact", "slower", "replayed"],
)
def test_each_line_of_the_bar_is_a_problem_of_its_own(candidate: Scorecard, problem: str) -> None:
    assert adoption_problems(candidate, REFERENCE) == (problem,)


def test_the_bar_of_lesson_10_1_is_the_one_written_before_training() -> None:
    assert AdoptionBar(max_silent=0, min_exact=15, faster=True) == BAR_10_1


def test_speed_counts_only_if_the_bar_asks_for_it() -> None:
    slow = replace(GOOD, seconds_per_document=9.0)

    assert adoption_problems(slow, REFERENCE, replace(BAR_10_1, faster=False)) == ()
