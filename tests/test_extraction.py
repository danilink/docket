import asyncio
from collections.abc import Iterator
from dataclasses import dataclass, field

from docket.batch import ReadError, summarize_async
from docket.documents import DeliveryNote, Sku
from docket.extraction import SimulatedExtractor, extract_batch, extract_delivery_note

SCREW = Sku("screw-m6")


def delivery_note(number: int) -> str:
    return (
        f'{{"reference": "alb-{number}", "lines": [{{"sku": "screw-m6", "quantity": {number}}}]}}'
    )


FAST = SimulatedExtractor(latency=0.01)


@dataclass
class CountingExtractor:
    """Test double: records how many calls it has had in flight at once."""

    in_flight: int = 0
    maximum: int = 0
    calls: list[str] = field(default_factory=list[str])

    async def __call__(self, text: str) -> str:
        self.calls.append(text)
        self.in_flight += 1
        self.maximum = max(self.maximum, self.in_flight)
        await asyncio.sleep(0.01)
        self.in_flight -= 1
        return text


@dataclass
class SlowTheFirstTimeExtractor:
    """Test double: the first call does not answer in time; the following ones do."""

    calls: int = 0

    async def __call__(self, text: str) -> str:
        self.calls += 1
        await asyncio.sleep(1 if self.calls == 1 else 0.001)
        return text


async def test_extract_delivery_note_returns_the_delivery_note() -> None:
    reading = await extract_delivery_note(FAST, 1, delivery_note(20), timeout=1)

    assert isinstance(reading, DeliveryNote)
    assert reading.reference == "ALB-20"


async def test_if_the_extractor_takes_longer_than_the_timeout_it_is_an_error() -> None:
    slow = SimulatedExtractor(latency=1)

    reading = await extract_delivery_note(slow, 7, delivery_note(20), timeout=0.01)

    assert isinstance(reading, ReadError)
    assert reading.line_number == 7
    assert "no reply" in reading.errors[0]


async def test_extract_batch_keeps_order_and_line_number() -> None:
    lines = [delivery_note(1), "this is not JSON", delivery_note(3)]

    readings = [reading async for reading in extract_batch(FAST, lines, concurrency=2, timeout=1)]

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
        reading async for reading in extract_batch(extractor, lines, concurrency=3, timeout=1)
    ]

    assert len(readings) == 10
    assert extractor.maximum == 3


async def test_extract_batch_only_reads_the_lines_it_needs() -> None:
    extractor = CountingExtractor()

    def exploding_lines() -> Iterator[str]:
        yield delivery_note(1)
        yield delivery_note(2)
        raise AssertionError("one line too many was read")

    readings = extract_batch(extractor, exploding_lines(), concurrency=2, timeout=1)
    first_reply = await anext(readings)
    await readings.aclose()

    assert isinstance(first_reply, DeliveryNote)
    assert len(extractor.calls) == 2


async def test_summarize_async_accumulates_like_summarize() -> None:
    lines = [delivery_note(20), "this is not JSON", delivery_note(5)]

    summary = await summarize_async(extract_batch(FAST, lines, concurrency=2, timeout=1))

    assert summary.valid == 2
    assert [error.line_number for error in summary.errors] == [2]
    assert summary.units == {SCREW: 25}


async def test_with_a_single_attempt_a_timeout_is_an_error() -> None:
    extractor = SlowTheFirstTimeExtractor()

    reading = await extract_delivery_note(extractor, 1, delivery_note(20), timeout=0.05)

    assert isinstance(reading, ReadError)
    assert extractor.calls == 1


async def test_with_two_attempts_it_recovers_from_a_timeout() -> None:
    extractor = SlowTheFirstTimeExtractor()

    reading = await extract_delivery_note(extractor, 1, delivery_note(20), timeout=0.05, attempts=2)

    assert isinstance(reading, DeliveryNote)
    assert extractor.calls == 2
