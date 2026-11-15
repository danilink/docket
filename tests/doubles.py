"""Test doubles for the extractor. None really waits: they answer now or never."""

import asyncio
from dataclasses import dataclass, field


async def never() -> None:
    """A wait that never ends. It only leaves here if it is cancelled."""
    await asyncio.Event().wait()


@dataclass
class InstantExtractor:
    """Returns the text as is, yielding control once."""

    calls: list[str] = field(default_factory=list[str])

    async def __call__(self, text: str) -> str:
        self.calls.append(text)
        await asyncio.sleep(0)
        return text


@dataclass
class UnresponsiveExtractor:
    """The first `failures` calls never answer; the following ones, instantly."""

    failures: int
    calls: int = 0

    async def __call__(self, text: str) -> str:
        self.calls += 1
        if self.calls <= self.failures:
            await never()
        return text


@dataclass
class CountingExtractor:
    """Records how many calls it has had in flight at once."""

    in_flight: int = 0
    maximum: int = 0

    async def __call__(self, text: str) -> str:
        self.in_flight += 1
        self.maximum = max(self.maximum, self.in_flight)
        await asyncio.sleep(0)
        self.in_flight -= 1
        return text


@dataclass
class FakeSleep:
    """Replaces `asyncio.sleep`: records how long it is asked to wait, and does not wait."""

    waits: list[float] = field(default_factory=list[float])

    async def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)
