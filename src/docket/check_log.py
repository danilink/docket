"""Where the API keeps a record of every delivery note it checks (lesson 11.2), and how it reads
each one again in the shadow of a candidate extractor (lesson 11.3).

One JSON line per note, appended, never rewritten: the raw material for comparing one week of
traffic with another, or the live extractor with a candidate. Writing a line waits on the disk,
so it runs in a thread.
"""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from docket.documents import PurchaseOrder
from docket.extraction import Extractor
from docket.intake import Outcome, check_delivery_note
from docket.monitoring import CheckRecord, record_of
from docket.shadow import ShadowRecord, shadow_record
from docket.versions import ExtractorVersion


class CheckLog(Protocol):
    async def append(self, record: CheckRecord) -> None: ...


class ShadowLog(Protocol):
    async def append(self, record: ShadowRecord) -> None: ...


@dataclass(frozen=True, slots=True)
class JsonLinesLog:
    """A file of records, one JSON line each; it meets `CheckLog` and `ShadowLog`."""

    path: Path

    async def append(self, record: BaseModel) -> None:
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
    text_version: ExtractorVersion
    vision_version: ExtractorVersion

    def start(self) -> float:
        return self.clock()

    async def note(self, outcome: Outcome, *, version: ExtractorVersion, started: float) -> None:
        if self.log is None:
            return
        seconds = self.clock() - started
        record = record_of(
            outcome, model=version.model, version=version.id, at=self.now(), seconds=seconds
        )
        await self.log.append(record)


@dataclass(frozen=True, slots=True)
class ShadowRunner:
    """Reads a delivery note again with the candidate extractor, through the same checks, and
    writes down how its decision compares with the live one. It runs after the reply has left:
    the candidate never changes what the API answers, nor how long it takes to answer."""

    extractor: Extractor
    version: ExtractorVersion
    live_version: ExtractorVersion
    log: ShadowLog
    clock: Callable[[], float]
    now: Callable[[], datetime]
    timeout: float
    attempts: int = 1

    async def check(self, document: str, order: PurchaseOrder, live: Outcome) -> None:
        started = self.clock()
        shadow = await check_delivery_note(
            self.extractor, document, order, timeout=self.timeout, attempts=self.attempts
        )
        record = shadow_record(
            live,
            shadow,
            live_version=self.live_version.id,
            shadow_version=self.version.id,
            at=self.now(),
            seconds=self.clock() - started,
        )
        await self.log.append(record)
