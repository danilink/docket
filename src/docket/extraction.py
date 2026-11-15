"""Concurrent extraction of delivery notes.

Reading a real delivery note will need a call to a language model: slow, and
almost all waiting. Here is the machinery to serve many at once with a limit,
a timeout per call, and without losing the order or the line number.
"""

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable
from dataclasses import dataclass
from itertools import batched
from typing import Protocol

from docket.batch import ReadError, Reading, read_delivery_note

type Sleep = Callable[[float], Awaitable[None]]
"""A function that waits the given seconds. In production, `asyncio.sleep`."""


class Extractor(Protocol):
    """Something that turns a document into a delivery note JSON, taking as long as it takes."""

    async def __call__(self, text: str) -> str: ...


@dataclass(frozen=True, slots=True)
class SimulatedExtractor:
    """Stand-in for the language model: waits `latency` seconds and returns the text."""

    latency: float

    async def __call__(self, text: str) -> str:
        await asyncio.sleep(self.latency)
        return text


async def extract_delivery_note(
    extractor: Extractor,
    line_number: int,
    text: str,
    *,
    timeout: float,
    attempts: int = 1,
    backoff: float = 0.0,
    sleep: Sleep = asyncio.sleep,
) -> Reading:
    """Extracts and validates a delivery note.

    Each attempt has `timeout` seconds. Between one attempt and the next it waits
    `backoff` seconds the first time and twice as long each time. If none answers
    in time, it is an error.
    """
    for attempt in range(attempts):
        try:
            async with asyncio.timeout(timeout):
                reply = await extractor(text)
        except TimeoutError:
            if attempt < attempts - 1:
                await sleep(backoff * 2**attempt)
            continue
        return read_delivery_note(line_number, reply)

    reason = f"document: no reply in {timeout:g} s ({attempts} attempts)"
    return ReadError(line_number, (reason,))


async def extract_batch(
    extractor: Extractor,
    lines: Iterable[str],
    *,
    concurrency: int,
    timeout: float,
    attempts: int = 1,
    backoff: float = 0.0,
) -> AsyncGenerator[Reading]:
    """One reading per line, in the same order, with `concurrency` calls at a time."""
    numbered = enumerate(lines, start=1)
    for chunk_of_lines in batched(numbered, concurrency, strict=False):
        async with asyncio.TaskGroup() as group:
            tasks = [
                group.create_task(
                    extract_delivery_note(
                        extractor, number, text, timeout=timeout, attempts=attempts, backoff=backoff
                    )
                )
                for number, text in chunk_of_lines
            ]
        for task in tasks:
            yield task.result()
