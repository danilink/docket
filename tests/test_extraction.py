from collections.abc import Iterator

import pytest

from docket.batch import ReadError, summarize_async
from docket.documents import DeliveryNote, Sku
from docket.extraction import (
    check_catalog,
    extract_batch,
    extract_delivery_note,
    repair_reading,
)
from docket.llm import Rejected, Unavailable
from tests.doubles import (
    CountingExtractor,
    FailingExtractor,
    FakeSleep,
    InstantExtractor,
    ScriptedRepairer,
    UnresponsiveExtractor,
)

SCREW = Sku("screw-m6")
TIMEOUT = 0.01


def delivery_note(number: int) -> str:
    return (
        f'{{"reference": "alb-{number}", "lines": [{{"sku": "screw-m6", "quantity": {number}}}]}}'
    )


async def test_extract_delivery_note_returns_the_delivery_note() -> None:
    reading = await extract_delivery_note(InstantExtractor(), 1, delivery_note(20), timeout=TIMEOUT)

    assert isinstance(reading, DeliveryNote)
    assert reading.reference == "ALB-20"


async def test_if_the_extractor_does_not_answer_in_time_it_is_an_error() -> None:
    extractor = UnresponsiveExtractor(failures=1)

    reading = await extract_delivery_note(extractor, 7, delivery_note(20), timeout=TIMEOUT)

    assert isinstance(reading, ReadError)
    assert reading.line_number == 7
    assert "no reply" in reading.errors[0]
    assert extractor.calls == 1


async def test_with_two_attempts_it_recovers_from_a_timeout() -> None:
    extractor = UnresponsiveExtractor(failures=1)

    reading = await extract_delivery_note(
        extractor, 1, delivery_note(20), timeout=TIMEOUT, attempts=2
    )

    assert isinstance(reading, DeliveryNote)
    assert extractor.calls == 2


@pytest.mark.parametrize(
    ("failures", "waits"),
    [
        pytest.param(0, [], id="answers first time"),
        pytest.param(1, [1.0], id="one failure"),
        pytest.param(3, [1.0, 2.0, 4.0], id="three failures"),
        pytest.param(4, [1.0, 2.0, 4.0], id="all fail"),
    ],
)
async def test_between_attempts_the_wait_doubles_each_time(
    failures: int, waits: list[float]
) -> None:
    sleep = FakeSleep()

    await extract_delivery_note(
        UnresponsiveExtractor(failures),
        1,
        delivery_note(20),
        timeout=TIMEOUT,
        attempts=4,
        backoff=1.0,
        sleep=sleep,
    )

    assert sleep.waits == waits


async def test_an_unavailable_model_is_retried() -> None:
    extractor = FailingExtractor([Unavailable("APIConnectionError")])

    reading = await extract_delivery_note(
        extractor, 1, delivery_note(20), timeout=TIMEOUT, attempts=2, sleep=FakeSleep()
    )

    assert isinstance(reading, DeliveryNote)
    assert extractor.calls == 2


async def test_a_rejected_request_is_not_retried() -> None:
    extractor = FailingExtractor([Rejected("404: model not found")])

    reading = await extract_delivery_note(
        extractor, 1, delivery_note(20), timeout=TIMEOUT, attempts=3, sleep=FakeSleep()
    )

    assert isinstance(reading, ReadError)
    assert reading.errors == ("document: 404: model not found",)
    assert extractor.calls == 1


async def test_when_every_attempt_is_unavailable_the_error_says_why() -> None:
    extractor = FailingExtractor([Unavailable("529: overloaded")] * 3)

    reading = await extract_delivery_note(
        extractor, 1, delivery_note(20), timeout=TIMEOUT, attempts=3, sleep=FakeSleep()
    )

    assert isinstance(reading, ReadError)
    assert reading.errors == ("document: 529: overloaded (3 attempts)",)


async def test_the_wait_respects_the_retry_after_of_the_provider() -> None:
    extractor = FailingExtractor([Unavailable("429: rate limit", retry_after=5.0)])
    sleep = FakeSleep()

    await extract_delivery_note(
        extractor, 1, delivery_note(20), timeout=TIMEOUT, attempts=2, backoff=1, sleep=sleep
    )

    assert sleep.waits == [5.0]


async def test_extract_batch_keeps_order_and_line_number() -> None:
    lines = [delivery_note(1), "this is not JSON", delivery_note(3)]

    readings = [
        reading
        async for reading in extract_batch(
            InstantExtractor(), lines, concurrency=2, timeout=TIMEOUT
        )
    ]

    assert isinstance(readings[0], DeliveryNote)
    assert isinstance(readings[1], ReadError)
    assert isinstance(readings[2], DeliveryNote)
    assert readings[0].reference == "ALB-1"
    assert readings[1].line_number == 2
    assert readings[2].reference == "ALB-3"


async def test_extract_batch_does_not_exceed_the_given_concurrency() -> None:
    extractor = CountingExtractor()
    lines = [delivery_note(number) for number in range(1, 11)]

    readings = [
        reading async for reading in extract_batch(extractor, lines, concurrency=3, timeout=TIMEOUT)
    ]

    assert len(readings) == 10
    assert extractor.maximum == 3


async def test_extract_batch_only_reads_the_lines_it_needs() -> None:
    extractor = InstantExtractor()

    def exploding_lines() -> Iterator[str]:
        yield delivery_note(1)
        yield delivery_note(2)
        raise AssertionError("one line too many was read")

    readings = extract_batch(extractor, exploding_lines(), concurrency=2, timeout=TIMEOUT)
    first_reply = await anext(readings)
    await readings.aclose()

    assert isinstance(first_reply, DeliveryNote)
    assert len(extractor.calls) == 2


async def test_summarize_async_accumulates_like_summarize() -> None:
    lines = [delivery_note(20), "this is not JSON", delivery_note(5)]

    summary = await summarize_async(
        extract_batch(InstantExtractor(), lines, concurrency=2, timeout=TIMEOUT)
    )

    assert summary.valid == 2
    assert [error.line_number for error in summary.errors] == [2]
    assert summary.units == {SCREW: 25}


DUPLICATED = (
    '{"reference": "ALB-9", "lines": [{"sku": "nut-m6", "quantity": 20}, '
    '{"sku": "nut-m6", "quantity": 2}]}'
)
FIXED = '{"reference": "ALB-9", "lines": [{"sku": "nut-m6", "quantity": 20}]}'


async def test_a_valid_reply_is_never_repaired() -> None:
    repairer = ScriptedRepairer([])

    reading, used = await repair_reading(repairer, 1, "doc", FIXED, repairs=2, timeout=TIMEOUT)

    assert isinstance(reading, DeliveryNote)
    assert used == 0
    assert repairer.calls == []


async def test_an_invalid_reply_is_repaired_with_its_errors() -> None:
    repairer = ScriptedRepairer([FIXED])

    reading, used = await repair_reading(repairer, 1, "doc", DUPLICATED, repairs=2, timeout=TIMEOUT)

    assert isinstance(reading, DeliveryNote)
    assert used == 1
    assert repairer.calls == [(DUPLICATED, ("lines: Value error, there are repeated SKUs",))]


async def test_repairs_stop_at_the_limit_with_the_last_errors() -> None:
    repairer = ScriptedRepairer([DUPLICATED, "not json"])

    reading, used = await repair_reading(repairer, 4, "doc", DUPLICATED, repairs=2, timeout=TIMEOUT)

    assert isinstance(reading, ReadError)
    assert reading.line_number == 4
    assert reading.errors[0].startswith("document: Invalid JSON")
    assert used == 2


@pytest.mark.parametrize(
    "answer",
    [Unavailable("529: Overloaded"), Rejected("400: bad"), None],
    ids=["unavailable", "rejected", "no-answer"],
)
async def test_a_failed_repair_keeps_the_validation_errors(
    answer: Unavailable | Rejected | None,
) -> None:
    reading, used = await repair_reading(
        ScriptedRepairer([answer]), 1, "doc", DUPLICATED, repairs=3, timeout=TIMEOUT
    )

    assert reading == ReadError(1, ("lines: Value error, there are repeated SKUs",))
    assert used == 1


async def test_without_a_repairer_an_invalid_reply_stays_invalid() -> None:
    reading, used = await repair_reading(None, 1, "doc", DUPLICATED, repairs=3, timeout=TIMEOUT)

    assert isinstance(reading, ReadError)
    assert used == 0


async def test_the_extraction_repairs_through_the_repairer() -> None:
    reading = await extract_delivery_note(
        InstantExtractor(),
        1,
        DUPLICATED,
        timeout=TIMEOUT,
        repairer=ScriptedRepairer([FIXED]),
        repairs=1,
    )

    assert isinstance(reading, DeliveryNote)


CATALOG = frozenset({Sku("nut-m6"), Sku("washer-8")})
INVENTED = '{"reference": "ALB-9", "lines": [{"sku": "nut-m6-a", "quantity": 10}]}'


def test_a_sku_outside_the_catalog_makes_the_reading_invalid() -> None:
    note = DeliveryNote.model_validate_json(INVENTED)

    assert check_catalog(note, CATALOG, 3) == ReadError(
        3, ("lines.0.sku: nut-m6-a is not in the catalog",)
    )


def test_without_a_catalog_nothing_is_checked() -> None:
    note = DeliveryNote.model_validate_json(INVENTED)

    assert check_catalog(note, None, 3) is note


async def test_a_repair_that_invents_a_sku_is_caught_by_the_catalog() -> None:
    repairer = ScriptedRepairer([INVENTED, FIXED])

    reading, used = await repair_reading(
        repairer, 1, "doc", DUPLICATED, repairs=2, timeout=TIMEOUT, catalog=CATALOG
    )

    assert isinstance(reading, DeliveryNote)
    assert used == 2
    assert repairer.calls[1] == (INVENTED, ("lines.0.sku: nut-m6-a is not in the catalog",))
