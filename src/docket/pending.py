"""Delivery notes waiting for the model to come back (lesson 11.4).

When the model does not answer, refusing the note puts the problem on whoever sent it: they
must notice and send it again, or it is lost. Docket keeps it instead, answers that it is
queued, and reads it later. One JSON Lines file, appended, never rewritten: a line when a note
is queued and another when it is resolved, so the file is also the record of what waited and
for how long.

Unlike the check log, the queue holds the documents: it must, to read them later. That makes it
data with an owner and a lifetime, not a log: once a note is resolved, its document is no longer
needed, and `purge_documents` drops it after a while, keeping the line that says what happened
(lesson 11.5).
"""

import asyncio
import hashlib
import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, TypeAdapter

from docket.documents import PurchaseOrder
from docket.metrics import Decision


class Queued(BaseModel, frozen=True, extra="forbid"):
    kind: Literal["queued"] = "queued"
    id: str
    at: datetime
    document: str
    order: PurchaseOrder


class Resolved(BaseModel, frozen=True, extra="forbid"):
    kind: Literal["resolved"] = "resolved"
    id: str
    at: datetime
    decision: Decision


type Entry = Queued | Resolved

ENTRY: TypeAdapter[Entry] = TypeAdapter(Entry)


def pending_id(document: str, order: PurchaseOrder) -> str:
    """The same note with the same order, the same id: a client that sends a note again because
    it got no answer finds it already waiting (lesson 11.4 exercise)."""
    content = f"{order.model_dump_json()}\n{document}"
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]


def waiting(entries: list[Entry]) -> list[Queued]:
    """The notes queued and not resolved yet, oldest first. The file is read in order: a note
    resolved and queued again later is waiting again."""
    open_notes: dict[str, Queued] = {}
    for entry in entries:
        match entry:
            case Queued():
                open_notes.setdefault(entry.id, entry)
            case Resolved():
                open_notes.pop(entry.id, None)
    return list(open_notes.values())


def purge_documents(entries: list[Entry], now: datetime, keep: timedelta) -> list[Entry]:
    """The entries without the documents of notes resolved more than `keep` ago. Their resolved
    line stays: the record of what was decided and when, with no document in it. A note still
    waiting keeps its document, whatever its age: it has not been read yet.

    A queued line goes only if a resolution of its own note comes after it, and that one is old
    enough. The same note can be queued again after it was resolved (the same document with the
    same order has the same id), and that second time it is waiting again (audit DCK-07)."""
    kept: list[Entry] = []
    resolved_after: dict[str, datetime] = {}
    for entry in reversed(entries):
        match entry:
            case Resolved():
                resolved_after[entry.id] = entry.at
                kept.append(entry)
            case Queued():
                resolution = resolved_after.get(entry.id)
                if resolution is None or now - resolution <= keep:
                    kept.append(entry)
    return kept[::-1]


@dataclass(frozen=True, slots=True)
class PendingQueue:
    path: Path

    async def add(self, document: str, order: PurchaseOrder, at: datetime) -> str:
        """Queues a note, or answers the id it already waits under: never twice."""
        note = pending_id(document, order)
        if any(entry.id == note for entry in await self.waiting()):
            return note
        entry = Queued(id=note, at=at, document=document, order=order)
        await asyncio.to_thread(self._append, entry)
        return entry.id

    async def resolve(self, note: str, decision: Decision, at: datetime) -> None:
        await asyncio.to_thread(self._append, Resolved(id=note, at=at, decision=decision))

    async def waiting(self) -> list[Queued]:
        return waiting(await asyncio.to_thread(self._entries))

    def _append(self, entry: Entry) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(entry.model_dump_json() + "\n")

    def _entries(self) -> list[Entry]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [ENTRY.validate_json(line) for line in lines if line.strip()]

    async def purge(self, now: datetime, keep: timedelta) -> int:
        """Drops the documents `purge_documents` says, rewriting the file at once: a new file
        replaces the old one, so a crash halfway leaves one or the other, never half. Returns
        how many documents went."""
        entries = await asyncio.to_thread(self._entries)
        kept = purge_documents(entries, now, keep)
        await asyncio.to_thread(self._rewrite, kept)
        return len(entries) - len(kept)

    def _rewrite(self, entries: list[Entry]) -> None:
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as file:
            for entry in entries:
                file.write(entry.model_dump_json() + "\n")
        os.replace(temporary, self.path)
