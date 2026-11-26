"""Where the API keeps a record of every delivery note it checks (lesson 11.2).

One JSON line per note, appended, never rewritten: the raw material for comparing one week of
traffic with another. Writing a line waits on the disk, so it runs in a thread.
"""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol

from docket.intake import Outcome
from docket.monitoring import CheckRecord, record_of


class CheckLog(Protocol):
    async def append(self, record: CheckRecord) -> None: ...


@dataclass(frozen=True, slots=True)
class JsonlCheckLog:
    path: Path

    async def append(self, record: CheckRecord) -> None:
        await asyncio.to_thread(self._write, record.model_dump_json() + "\n")

    def _write(self, line: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as log:
            log.write(line)


@dataclass(frozen=True, slots=True)
class Watch:
    """What the API uses to record each note it checks; with no log, it records nothing."""

    log: CheckLog | None
    clock: Callable[[], float]
    now: Callable[[], datetime]

    def start(self) -> float:
        return self.clock()

    async def note(self, outcome: Outcome, *, model: str, started: float) -> None:
        if self.log is None:
            return
        seconds = self.clock() - started
        await self.log.append(record_of(outcome, model=model, at=self.now(), seconds=seconds))
