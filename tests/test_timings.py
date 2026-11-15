from collections.abc import AsyncIterator, Iterator

import pytest
from anthropic.lib.streaming import TextEvent
from anthropic.types import RawContentBlockDeltaEvent, TextDelta, ThinkingDelta

from docket.cost import Usage
from docket.llm import (
    Stopwatch,
    StreamEvent,
    Timings,
    consume,
    converse_streaming,
    create_client,
    output_speed,
    text_of,
)
from docket.settings import Settings


def fake_clock(*instants: float) -> Iterator[float]:
    """A clock that returns the given instants, one per call."""
    return iter(instants)


def test_the_stopwatch_measures_first_token_first_text_and_total() -> None:
    instants = fake_clock(10.0, 10.4, 12.0)
    stopwatch = Stopwatch(lambda: next(instants))

    stopwatch.chunk_received(is_text=True)
    timings = stopwatch.stop()

    assert timings.first_token == pytest.approx(0.4)
    assert timings.first_text == pytest.approx(0.4)
    assert timings.total == pytest.approx(2.0)


def test_when_thinking_the_first_text_arrives_after_the_first_token() -> None:
    instants = fake_clock(0.0, 0.3, 4.7, 5.0)
    stopwatch = Stopwatch(lambda: next(instants))

    stopwatch.chunk_received(is_text=False)
    stopwatch.chunk_received(is_text=False)
    stopwatch.chunk_received(is_text=True)
    stopwatch.chunk_received(is_text=True)
    timings = stopwatch.stop()

    assert timings.first_token == pytest.approx(0.3)
    assert timings.first_text == pytest.approx(4.7)
    assert timings.total == pytest.approx(5.0)


def test_without_chunks_there_is_no_first_token_or_text() -> None:
    instants = fake_clock(0.0, 3.0)
    stopwatch = Stopwatch(lambda: next(instants))

    timings = stopwatch.stop()

    assert timings.first_token is None
    assert timings.first_text is None


async def fake_stream(*events: StreamEvent) -> AsyncIterator[StreamEvent]:
    """A stream that delivers the given events instantly."""
    for event in events:
        yield event


def text(chunk: str) -> RawContentBlockDeltaEvent:
    return RawContentBlockDeltaEvent(
        type="content_block_delta", index=1, delta=TextDelta(type="text_delta", text=chunk)
    )


def thinking(chunk: str) -> RawContentBlockDeltaEvent:
    return RawContentBlockDeltaEvent(
        type="content_block_delta",
        index=0,
        delta=ThinkingDelta(type="thinking_delta", thinking=chunk),
    )


async def test_consume_delivers_the_text_and_records_the_timings() -> None:
    instants = fake_clock(0.0, 0.3, 4.7, 5.0)
    stopwatch = Stopwatch(lambda: next(instants))
    chunks: list[str] = []

    await consume(
        fake_stream(
            thinking("Restar"),
            thinking(" 48 de 50."),
            text("Shortage"),
            TextEvent(type="text", text="Shortage", snapshot="Shortage"),
            text(" 2."),
            TextEvent(type="text", text=" 2.", snapshot="Faltan 2."),
        ),
        stopwatch,
        chunks.append,
    )
    timings = stopwatch.stop()

    assert chunks == ["Shortage", " 2."]
    assert timings.first_token == pytest.approx(0.3)
    assert timings.first_text == pytest.approx(4.7)


@pytest.mark.parametrize(
    ("timings", "expected"),
    [
        pytest.param(Timings(0.5, 0.5, 4.5), 30.0, id="normal generation"),
        pytest.param(Timings(0.5, 4.0, 4.5), 30.0, id="thinking"),
        pytest.param(Timings(None, None, 3.0), None, id="no chunks"),
        pytest.param(Timings(2.0, 2.0, 2.0), None, id="all at once"),
    ],
)
def test_output_speed(timings: Timings, expected: float | None) -> None:
    assert output_speed(Usage(input=50, output=120), timings) == expected


@pytest.mark.llm
async def test_the_chunks_make_up_the_whole_reply(settings: Settings) -> None:
    client = create_client(settings.model_url, settings.model_key.get_secret_value(), timeout=60)
    chunks: list[str] = []

    message, timings = await converse_streaming(
        client,
        settings.model,
        [{"role": "user", "content": "Explica qué es un albarán en dos frases."}],
        max_tokens=100,
        on_text=chunks.append,
    )

    assert len(chunks) > 1
    assert "".join(chunks) == text_of(message)
    assert timings.first_token is not None
    assert timings.first_text is not None
    assert timings.first_token <= timings.first_text < timings.total


@pytest.mark.llm
async def test_when_streaming_the_timeout_counts_between_chunks(settings: Settings) -> None:
    client = create_client(settings.model_url, settings.model_key.get_secret_value(), timeout=2)

    message, timings = await converse_streaming(
        client,
        settings.model,
        [{"role": "user", "content": "Explica en unas 150 palabras qué es un almacén."}],
        max_tokens=300,
    )

    assert timings.total > 2
    assert text_of(message) != ""
