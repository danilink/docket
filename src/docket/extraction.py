"""Concurrent extraction of delivery notes.

Reading a real delivery note will need a call to a language model: slow, and
almost all waiting. Here is the machinery to serve many at once with a limit,
a timeout per call, and without losing the order or the line number.
"""

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable, Sequence, Set
from dataclasses import dataclass
from itertools import batched
from typing import Protocol, runtime_checkable

from docket.batch import ReadError, Reading, read_delivery_note
from docket.documents import DeliveryNote, Sku
from docket.llm import CallFailure, Rejected, Unavailable

type Sleep = Callable[[float], Awaitable[None]]
"""A function that waits the given seconds. In production, `asyncio.sleep`."""


class Extractor(Protocol):
    """Something that turns a document into a delivery note JSON, taking as long as it takes.

    A failure it can foresee comes back as a value: `Unavailable` if trying again may
    work, `Rejected` if it will not.
    """

    async def __call__(self, text: str) -> str | CallFailure: ...


@runtime_checkable
class Repairer(Protocol):
    """Something that can fix a reply that did not validate, given the validation errors."""

    async def repair(self, text: str, reply: str, errors: Sequence[str]) -> str | CallFailure: ...


def check_catalog(reading: Reading, catalog: Set[Sku] | None, line_number: int) -> Reading:
    """A delivery note whose SKUs are all in `catalog`, or the SKUs that are not. No catalog, no
    check. A SKU the model invents is well formed: only a list of the real ones can catch it."""
    if catalog is None or not isinstance(reading, DeliveryNote):
        return reading
    unknown = tuple(
        f"lines.{position}.sku: {line.sku} is not in the catalog"
        for position, line in enumerate(reading.lines)
        if line.sku not in catalog
    )
    return reading if not unknown else ReadError(line_number, unknown)


async def repair_reading(
    repairer: Repairer | None,
    line_number: int,
    text: str,
    reply: str,
    *,
    repairs: int,
    timeout: float,
    catalog: Set[Sku] | None = None,
) -> tuple[Reading, int]:
    """Validates a reply and, while it is invalid, asks for a repair, at most `repairs` times.

    It returns the last reading and how many repairs it used. A repair that fails or times out
    ends the loop: the document keeps the validation errors of its last reply. Valid replies
    are never repaired: a wrong but valid reply goes through, which is why it is measured.
    """
    reading = check_catalog(read_delivery_note(line_number, reply), catalog, line_number)
    used = 0
    while isinstance(reading, ReadError) and repairer is not None and used < repairs:
        used += 1
        try:
            async with asyncio.timeout(timeout):
                fixed = await repairer.repair(text, reply, reading.errors)
        except TimeoutError:
            break
        if not isinstance(fixed, str):
            break
        reply = fixed
        reading = check_catalog(read_delivery_note(line_number, reply), catalog, line_number)
    return reading, used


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
    repairer: Repairer | None = None,
    repairs: int = 0,
) -> Reading:
    """Extracts and validates a delivery note; `extract_and_repair` without the repair count."""
    reading, _ = await extract_and_repair(
        extractor,
        line_number,
        text,
        timeout=timeout,
        attempts=attempts,
        backoff=backoff,
        sleep=sleep,
        repairer=repairer,
        repairs=repairs,
    )
    return reading


async def extract_and_repair(
    extractor: Extractor,
    line_number: int,
    text: str,
    *,
    timeout: float,
    attempts: int = 1,
    backoff: float = 0.0,
    sleep: Sleep = asyncio.sleep,
    repairer: Repairer | None = None,
    repairs: int = 0,
) -> tuple[Reading, int]:
    """Extracts and validates a delivery note, and says how many repairs it took.

    Each attempt has `timeout` seconds. Only what may work later is retried: a
    timeout or an `Unavailable`. A `Rejected` fails at once. Between one attempt and
    the next it waits `backoff` seconds the first time and twice as long each time,
    or longer if the provider asks for it with `retry-after`.

    A reply that arrives and does not validate is not retried: it goes to `repairer`, at most
    `repairs` times. Retrying is for a model that did not answer; repairing, for a wrong answer.
    """
    reason = "no attempts"
    for attempt in range(attempts):
        wait = backoff * 2**attempt
        try:
            async with asyncio.timeout(timeout):
                reply = await extractor(text)
        except TimeoutError:
            reason = f"no reply in {timeout:g} s"
        else:
            match reply:
                case str():
                    return await repair_reading(
                        repairer, line_number, text, reply, repairs=repairs, timeout=timeout
                    )
                case Rejected(reason=rejected):
                    return ReadError(line_number, (f"document: {rejected}",)), 0
                case Unavailable(reason=unavailable, retry_now=False):
                    errors = (f"document: {unavailable}",)
                    return ReadError(line_number, errors, retryable=True), 0
                case Unavailable(reason=unavailable, retry_after=asked):
                    reason = unavailable
                    if asked is not None:
                        wait = max(wait, asked)
        if attempt < attempts - 1:
            await sleep(wait)

    errors = (f"document: {reason} ({attempts} attempts)",)
    return ReadError(line_number, errors, retryable=True), 0


async def extract_batch(
    extractor: Extractor,
    lines: Iterable[str],
    *,
    concurrency: int,
    timeout: float,
    attempts: int = 1,
    backoff: float = 0.0,
    repairer: Repairer | None = None,
    repairs: int = 0,
) -> AsyncGenerator[Reading]:
    """One reading per line, in the same order, with `concurrency` calls at a time."""
    numbered = enumerate(lines, start=1)
    for chunk_of_lines in batched(numbered, concurrency, strict=False):
        async with asyncio.TaskGroup() as group:
            tasks = [
                group.create_task(
                    extract_delivery_note(
                        extractor,
                        number,
                        text,
                        timeout=timeout,
                        attempts=attempts,
                        backoff=backoff,
                        repairer=repairer,
                        repairs=repairs,
                    )
                )
                for number, text in chunk_of_lines
            ]
        for task in tasks:
            yield task.result()
