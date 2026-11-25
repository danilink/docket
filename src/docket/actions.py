"""Actions with consequences: an agent prepares them, a person approves them, code carries them
out (lesson 9.2).

A claim sent to a supplier cannot be unsent. So the agent never sends anything. It has a tool to
propose a claim, code checks the proposal against the difference it computes from the records,
and the proposal waits until a person approves it. Only then does code send it. What stops the
agent from sending on its own is not a sentence in its prompt: no tool it can call sends.

The agent only says which delivery, which article and how many units. The supplier and the
order come from the records, and the letter is written by code: no text the agent writes, or
reads, goes out.
"""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from pydantic import BaseModel

from docket.documents import Sku
from docket.exceptions import DeliveryVerdict

CLAIMABLE = ("shortage", "missing", "substitution")


class ClaimInput(BaseModel, frozen=True, extra="forbid"):
    """What the agent says when it proposes a claim, and nothing else."""

    delivery_id: str
    sku: str
    units: int


class Claim(BaseModel, frozen=True, extra="forbid"):
    """What to claim from a supplier: units of an ordered article that did not arrive."""

    delivery: str
    order: str
    supplier: str
    sku: Sku
    units: int


class Proposal(BaseModel, frozen=True, extra="forbid"):
    """A claim waiting for a person, with the letter that would be sent. Its id comes from its
    content, so the same claim proposed twice is one proposal."""

    id: str
    claim: Claim
    letter: str


class Approval(BaseModel, frozen=True, extra="forbid"):
    """A person's yes to a proposal."""

    proposal: str
    by: str
    at: datetime


def claim_problem(
    proposed: ClaimInput,
    verdict: DeliveryVerdict,
    on_the_way: Mapping[str, int] | None = None,
) -> str | None:
    """What is wrong with a proposed claim against the difference computed by code, or None: a
    claim is for units that did not arrive, of the article that did not arrive, and no more.
    Units the supplier has already sent on their way are not claimed (lesson 9.3)."""
    if verdict.kind not in CLAIMABLE:
        return f"there is nothing to claim for {proposed.delivery_id}: it is {verdict.kind}"
    if proposed.sku != verdict.sku:
        return f"{proposed.sku} is not the article that did not arrive"
    coming = 0 if on_the_way is None else on_the_way.get(proposed.sku, 0)
    due = verdict.units - coming
    if due <= 0:
        return f"the {coming} units of {proposed.sku} are already on their way"
    if not 0 < proposed.units <= due:
        return f"units must be between 1 and {due}"
    return None


def claim_letter(claim: Claim) -> str:
    """The letter sent to the supplier, written by code from the checked claim. In English, like
    `describe_credit_note` (lesson 2.7)."""
    units = "unit" if claim.units == 1 else "units"
    return (
        f"To {claim.supplier}: delivery note {claim.delivery} (order {claim.order}) is short of "
        f"{claim.units} {units} of {claim.sku}. Please send them or issue a credit note."
    )


def propose(claim: Claim) -> Proposal:
    """A proposal for a claim, named after its content."""
    digest = hashlib.sha256(claim.model_dump_json().encode()).hexdigest()[:10]
    return Proposal(id=f"CLM-{digest}", claim=claim, letter=claim_letter(claim))


def pending(proposals: Sequence[Proposal], approvals: Sequence[Approval]) -> list[Proposal]:
    """The proposals nobody has approved yet."""
    approved = {approval.proposal for approval in approvals}
    return [proposal for proposal in proposals if proposal.id not in approved]


class Outbox(Protocol):
    """Where an approved claim goes: an email, a supplier portal. In the course, a folder."""

    def deliver(self, proposal: Proposal) -> None: ...

    def sent(self) -> frozenset[str]:
        """The ids of the proposals it already delivered (lesson 9.2 exercise)."""
        ...


@dataclass(frozen=True, slots=True)
class Sent:
    proposal: str


@dataclass(frozen=True, slots=True)
class NotApproved:
    proposal: str


@dataclass(frozen=True, slots=True)
class Tampered:
    """The proposal no longer says what was proposed: its content does not match its id."""

    proposal: str


@dataclass(frozen=True, slots=True)
class AlreadySent:
    proposal: str


type Sending = Sent | NotApproved | Tampered | AlreadySent


def intact(proposal: Proposal) -> bool:
    """Whether a proposal is the one its id names, letter included (lesson 9.2 exercise). An
    approval is for what the person read: a claim edited in the queue afterwards is another
    claim, with another id, and nobody approved it."""
    return propose(proposal.claim) == proposal


def send(proposal: Proposal, approvals: Sequence[Approval], outbox: Outbox) -> Sending:
    """Sends a proposal if a person approved it, it is intact and it has not gone out yet. The
    agent cannot call this: it is not a tool."""
    if not intact(proposal):
        return Tampered(proposal.id)
    if not any(approval.proposal == proposal.id for approval in approvals):
        return NotApproved(proposal.id)
    if proposal.id in outbox.sent():
        return AlreadySent(proposal.id)
    outbox.deliver(proposal)
    return Sent(proposal.id)
