import pytest

from docket.batch import ReadError
from docket.documents import DeliveryNote, Line, Sku
from docket.evaluation import (
    Correct,
    Invalid,
    Wrong,
    differences,
    frequent_differences,
    grade,
    parse_cases,
    tally,
)


def note(reference: str, *lines: tuple[str, int]) -> DeliveryNote:
    return DeliveryNote(
        reference=reference,
        lines=tuple(Line(sku=Sku(sku), quantity=quantity) for sku, quantity in lines),
    )


EXPECTED = note("ALB-3", ("nut-m6", 40), ("screw-m6", 5))


def test_the_same_note_in_another_order_is_correct() -> None:
    assert grade(EXPECTED, note("ALB-3", ("screw-m6", 5), ("nut-m6", 40))) == Correct()


def test_a_line_with_zero_units_is_the_same_as_no_line() -> None:
    with_zero = note("ALB-3", ("nut-m6", 40), ("screw-m6", 5), ("washer-8", 0))

    assert grade(EXPECTED, with_zero) == Correct()


@pytest.mark.parametrize(
    ("actual", "found"),
    [
        (note("ALB-30", ("nut-m6", 40), ("screw-m6", 5)), ("reference ALB-30, expected ALB-3",)),
        (note("ALB-3", ("nut-m6", 40)), ("missing screw-m6",)),
        (note("ALB-3", ("nut-m6", 4), ("screw-m6", 5)), ("nut-m6 4, expected 40",)),
        (
            note("ALB-3", ("nut-m6", 40), ("screw-m6", 5), ("washer-8", 1)),
            ("unexpected washer-8",),
        ),
    ],
    ids=["reference", "missing-line", "quantity", "extra-line"],
)
def test_a_valid_note_with_other_data_is_wrong(
    actual: DeliveryNote, found: tuple[str, ...]
) -> None:
    assert differences(EXPECTED, actual) == found
    assert grade(EXPECTED, actual) == Wrong(found)


def test_a_reply_that_does_not_validate_is_invalid() -> None:
    assert grade(EXPECTED, ReadError(1, ("lines: Field required",))) == Invalid(
        ("lines: Field required",)
    )


def test_tally_counts_each_kind_and_the_failed_calls() -> None:
    grades = [Correct(), Correct(), Wrong(("missing nut-m6",)), Invalid(("x",)), None]

    result = tally(grades)

    assert (result.correct, result.wrong, result.invalid, result.failed) == (2, 1, 1, 1)
    assert result.total == 5


def test_frequent_differences_puts_the_most_repeated_first() -> None:
    grades = [Wrong(("a", "b")), Wrong(("b",)), Correct(), None]

    assert list(frequent_differences(grades).items()) == [("b", 2), ("a", 1)]


def test_parse_cases_reads_the_bench_format() -> None:
    text = """[{"name": "one", "document": "Albarán ALB-3",
                "expected": {"reference": "ALB-3",
                             "lines": [{"sku": "nut-m6", "quantity": 40}]}}]"""

    (case,) = parse_cases(text)

    assert case.name == "one"
    assert case.expected == note("ALB-3", ("nut-m6", 40))
