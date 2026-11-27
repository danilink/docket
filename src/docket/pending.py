"""Delivery notes waiting for the model to come back (lesson 11.4).

When the model does not answer, refusing the note puts the problem on whoever sent it: they
must notice and send it again, or it is lost. Docket keeps it instead, answers that it is
queued, and reads it later. One JSON Lines file, appended, never rewritten: a line when a note
is queued and another when it is resolved, so the file is also the record of what waited and
for how long.

Unlike the check log, the queue holds the documents: it must, to read them later. That makes it
data with an owner and a lifetime, not a log (lesson 11.5).
"""

import asyncio
import hashlib
from dataclasses import dataclass
from datetime import datetime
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


def pending_id(document: str, at: datetime) -> str:
    return hashlib.sha256(f"{at.isoformat()}\n{document}".encode()).hexdigest()[:12]


def waiting(entries: list[Entry]) -> list[Queued]:
    """The notes queued and not resolved yet, oldest first."""
    resolved = {entry.id for entry in entries if isinstance(entry, Resolved)}
    return [entry for entry in entries if isinstance(entry, Queued) and entry.id not in resolved]


@dataclass(frozen=True, slots=True)
class PendingQueue:
    path: Path

    async def add(self, document: str, order: PurchaseOrder, at: datetime) -> str:
        entry = Queued(id=pending_id(document, at), at=at, document=document, order=order)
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
