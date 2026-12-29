from collections.abc import Iterator
from itertools import islice
from pathlib import Path

import pytest

from docket.batch import (
    ReadError,
    Summary,
    most_received_skus,
    read_delivery_note,
    read_delivery_notes,
    read_documents,
    read_lines,
    summarize,
)
from docket.documents import DeliveryNote, Line, PurchaseOrder, Sku

SCREW = Sku("screw-m6")
WASHER = Sku("washer-8")

VALID = '{"reference": "alb-1", "lines": [{"sku": "screw-m6", "quantity": 20}]}'
INVALID = '{"reference": "alb-2", "lines": [{"sku": "screw-m6", "quantity": "muchas"}]}'
TRUNCATED = '{"reference": "alb-3", "lines": ['


def test_read_delivery_note_returns_the_delivery_note() -> None:
    assert read_delivery_note(1, VALID) == DeliveryNote(
        reference="ALB-1", lines=(Line(sku=SCREW, quantity=20),)
    )


def test_read_delivery_note_returns_the_error_as_a_value() -> None:
    reading = read_delivery_note(7, INVALID)

    assert isinstance(reading, ReadError)
    assert reading.line_number == 7
    assert reading.errors[0].startswith("lines.0.quantity: ")


def test_a_truncated_json_is_also_a_value_and_not_an_exception() -> None:
    reading = read_delivery_note(3, TRUNCATED)

    assert isinstance(reading, ReadError)
    assert reading.errors[0].startswith("document: Invalid JSON")


def test_read_lines_skips_empty_ones(tmp_path: Path) -> None:
    path = tmp_path / "batch.jsonl"
    path.write_text(f"{VALID}\n\n{INVALID}\n", encoding="utf-8")

    assert [line.strip() for line in read_lines(path)] == [VALID, INVALID]


def test_read_delivery_notes_only_reads_what_is_asked() -> None:
    def exploding_lines() -> Iterator[str]:
        yield VALID
        yield INVALID
        raise AssertionError("one line too many was read")

    first_two = list(islice(read_delivery_notes(exploding_lines()), 2))

    assert isinstance(first_two[0], DeliveryNote)
    assert isinstance(first_two[1], ReadError)
    assert first_two[1].line_number == 2


def test_summarize_counts_valid_errors_and_units() -> None:
    other = (
        '{"reference": "alb-4", "lines": ['
        '{"sku": "screw-m6", "quantity": 5}, {"sku": "washer-8", "quantity": 48}]}'
    )

    summary = summarize(read_delivery_notes([VALID, INVALID, TRUNCATED, other]))

    assert summary.valid == 2
    assert [error.line_number for error in summary.errors] == [2, 3]
    assert summary.units == {SCREW: 25, WASHER: 48}


def test_read_documents_works_for_any_model() -> None:
    order = '{"reference": "ped-1042", "lines": []}'

    readings = list(read_documents(PurchaseOrder, [order, VALID]))

    assert readings[0] == PurchaseOrder(reference="PED-1042", lines=())
    assert isinstance(readings[1], ReadError)


def test_most_received_skus_sorts_from_highest_to_lowest() -> None:
    summary = Summary(valid=2, errors=(), units={SCREW: 25, WASHER: 48})

    assert most_received_skus(summary, 1) == [(WASHER, 48)]
    assert most_received_skus(summary, 5) == [(WASHER, 48), (SCREW, 25)]


@pytest.mark.slow
def test_a_large_batch_is_processed_entirely(tmp_path: Path) -> None:
    path = tmp_path / "batch.jsonl"
    each = {0: INVALID, 1: TRUNCATED}
    path.write_text(
        "\n".join(each.get(number % 1000, VALID) for number in range(200_000)), encoding="utf-8"
    )

    summary = summarize(read_delivery_notes(read_lines(path)))

    assert summary.valid == 199_600
    assert len(summary.errors) == 400
