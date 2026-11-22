import json
from decimal import Decimal
from pathlib import Path

import pytest

from docket.comparison import CreditNote, NotDelivered
from docket.documents import Sku
from docket.letters import (
    JudgeQuality,
    facts,
    judge_quality,
    letter_problems,
    parse_letters,
    usable,
)

NOTE = CreditNote(
    (
        NotDelivered(Sku("screw-m6"), 4, Decimal("1.40")),
        NotDelivered(Sku("bracket-l"), 1, Decimal("2.10")),
    ),
    Decimal("3.50"),
)
CATALOG = frozenset({Sku("screw-m6"), Sku("bracket-l"), Sku("nut-m6"), Sku("washer-8")})
GOOD = "4 units of screw-m6 (1.40 €) and 1 unit of bracket-l (2.10 €), credit note for 3.50 €."


def test_facts_give_the_amounts_as_text() -> None:
    assert json.loads(facts(NOTE)) == {
        "lines": [
            {"sku": "screw-m6", "units": 4, "amount": "1.40"},
            {"sku": "bracket-l", "units": 1, "amount": "2.10"},
        ],
        "total": "3.50",
    }


def test_a_faithful_letter_has_no_problems() -> None:
    assert letter_problems(GOOD, NOTE, CATALOG) == ()


@pytest.mark.parametrize(
    ("letter", "problem"),
    [
        (GOOD.replace("3.50", "4.50"), "amount 4.50 is not in the credit note"),
        (GOOD.replace(" and 1 unit of bracket-l (2.10 €)", ""), "missing bracket-l"),
        (GOOD + " Also nut-m6.", "unexpected nut-m6"),
    ],
    ids=["invented-amount", "missing-sku", "extra-sku"],
)
def test_what_code_can_check_is_caught(letter: str, problem: str) -> None:
    assert problem in letter_problems(letter, NOTE, CATALOG)


def test_a_comma_decimal_amount_counts_as_the_same_amount() -> None:
    assert letter_problems(GOOD.replace("3.50", "3,50"), NOTE, CATALOG) == ()


def test_words_shaped_like_skus_are_not_skus() -> None:
    letter = GOOD + " See invoice FAC-2291 about the non-delivery."

    assert letter_problems(letter, NOTE, CATALOG) == ()


def test_the_bench_labels_each_flaw_with_whose_job_it_is() -> None:
    bench = Path(__file__).parent.parent / "bench" / "letters.json"
    letters = parse_letters(bench.read_text(encoding="utf-8"))

    assert len(letters) == 12
    for letter in letters:
        problems = letter_problems(letter.letter, letter.credit_note.to_credit_note(), CATALOG)
        assert bool(problems) == letter.flaw.startswith("code:"), letter.name


def test_a_judge_that_always_passes_is_not_usable() -> None:
    quality = judge_quality([(True, True)] * 8 + [(True, False)] * 4)

    assert quality == JudgeQuality(
        agree=8, false_passes=4, false_fails=0, total=12, person_passes=8
    )
    assert not usable(quality)


def test_a_judge_that_lets_nothing_out_and_beats_a_constant_one_is_usable() -> None:
    quality = judge_quality([(True, True)] * 7 + [(False, True)] + [(False, False)] * 4)

    assert usable(quality)


def test_a_strict_judge_that_fails_everything_is_not_usable() -> None:
    assert not usable(judge_quality([(False, True)] * 8 + [(False, False)] * 4))
