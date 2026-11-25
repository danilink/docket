"""Where proposals wait for a person, and where approved claims go (lesson 9.2).

Two JSON Lines files in a folder: the proposals the agent made and the approvals people gave.
Approving appends a line; nothing is rewritten, so the files are also the record of who approved
what and when. The outbox is a folder with one letter per claim sent: in a real deployment, an
email or a supplier portal behind the same protocol.
"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, TypeAdapter

from docket.actions import Approval, Proposal

PROPOSALS = "proposals.jsonl"
APPROVALS = "approvals.jsonl"


@dataclass(frozen=True, slots=True)
class ClaimQueue:
    folder: Path

    def proposals(self) -> tuple[Proposal, ...]:
        return _read(self.folder / PROPOSALS, Proposal)

    def approvals(self) -> tuple[Approval, ...]:
        return _read(self.folder / APPROVALS, Approval)

    def add(self, proposal: Proposal) -> bool:
        """Queues a proposal; False if it was already there."""
        if any(queued.id == proposal.id for queued in self.proposals()):
            return False
        _append(self.folder / PROPOSALS, proposal)
        return True

    def approve(self, proposal_id: str, by: str, at: datetime) -> Approval | None:
        """Records a person's approval; None if there is no such proposal."""
        if not any(queued.id == proposal_id for queued in self.proposals()):
            return None
        approval = Approval(proposal=proposal_id, by=by, at=at)
        _append(self.folder / APPROVALS, approval)
        return approval


@dataclass(frozen=True, slots=True)
class FolderOutbox:
    folder: Path

    def deliver(self, proposal: Proposal) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / f"{proposal.id}.txt").write_text(proposal.letter + "\n", encoding="utf-8")

    def sent(self) -> frozenset[str]:
        if not self.folder.exists():
            return frozenset()
        return frozenset(path.stem for path in self.folder.glob("*.txt"))


def _read[T: BaseModel](path: Path, kind: type[T]) -> tuple[T, ...]:
    if not path.exists():
        return ()
    adapter = TypeAdapter(kind)
    lines = path.read_text(encoding="utf-8").splitlines()
    return tuple(adapter.validate_json(line) for line in lines if line.strip())


def _append(path: Path, record: BaseModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(record.model_dump_json() + "\n")
