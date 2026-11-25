from datetime import UTC, datetime
from pathlib import Path

import pytest

from docket.actions import (
    AlreadySent,
    Approval,
    Claim,
    ClaimInput,
    NotApproved,
    Proposal,
    Sent,
    Tampered,
    claim_letter,
    claim_problem,
    intact,
    pending,
    propose,
    send,
)
from docket.claim_queue import ClaimQueue, FolderOutbox
from docket.documents import Sku
from docket.exceptions import DeliveryVerdict

SHORT = DeliveryVerdict("shortage", "washer-8", 12)
CLAIM = Claim(
    delivery="ALB-1", order="PED-1", supplier="Tornillería Norte", sku=Sku("washer-8"), units=12
)
NOON = datetime(2026, 11, 25, 12, tzinfo=UTC)


class Recorded:
    def __init__(self) -> None:
        self.delivered: list[str] = []

    def deliver(self, proposal: Proposal) -> None:
        self.delivered.append(proposal.id)

    def sent(self) -> frozenset[str]:
        return frozenset(self.delivered)


@pytest.mark.parametrize(
    ("sku", "units", "verdict", "problem"),
    [
        ("washer-8", 12, SHORT, None),
        ("washer-8", 5, SHORT, None),
        ("washer-8", 500, SHORT, "units must be between 1 and 12"),
        ("washer-8", 0, SHORT, "units must be between 1 and 12"),
        ("screw-m8", 12, SHORT, "screw-m8 is not the article that did not arrive"),
        (
            "washer-8",
            10,
            DeliveryVerdict("surplus", "washer-8", 10),
            "there is nothing to claim for ALB-1: it is surplus",
        ),
        ("x", 1, DeliveryVerdict("ok", None, 0), "there is nothing to claim for ALB-1: it is ok"),
    ],
    ids=["all", "part", "more-than-missing", "zero", "other-article", "surplus", "ok"],
)
def test_a_claim_is_for_what_did_not_arrive_and_no_more(
    sku: str, units: int, verdict: DeliveryVerdict, problem: str | None
) -> None:
    proposed = ClaimInput(delivery_id="ALB-1", sku=sku, units=units)

    assert claim_problem(proposed, verdict) == problem


def test_the_letter_is_written_by_code_from_the_claim() -> None:
    assert claim_letter(CLAIM) == (
        "To Tornillería Norte: delivery note ALB-1 (order PED-1) is short of 12 units of "
        "washer-8. Please send them or issue a credit note."
    )


def test_the_same_claim_is_the_same_proposal_and_another_is_not() -> None:
    other = CLAIM.model_copy(update={"units": 11})

    assert propose(CLAIM) == propose(CLAIM)
    assert propose(CLAIM).id != propose(other).id


def test_nothing_is_sent_without_an_approval() -> None:
    outbox = Recorded()
    proposal = propose(CLAIM)
    elsewhere = Approval(proposal="CLM-other", by="ana", at=NOON)

    assert send(proposal, [elsewhere], outbox) == NotApproved(proposal.id)
    assert outbox.delivered == []


def test_an_approved_proposal_is_sent() -> None:
    outbox = Recorded()
    proposal = propose(CLAIM)

    sent = send(proposal, [Approval(proposal=proposal.id, by="ana", at=NOON)], outbox)

    assert sent == Sent(proposal.id)
    assert outbox.delivered == [proposal.id]


def test_pending_are_the_proposals_nobody_approved() -> None:
    first, second = propose(CLAIM), propose(CLAIM.model_copy(update={"units": 3}))

    assert pending([first, second], [Approval(proposal=first.id, by="ana", at=NOON)]) == [second]


def test_the_queue_keeps_proposals_once_and_records_approvals(tmp_path: Path) -> None:
    queue = ClaimQueue(tmp_path)
    proposal = propose(CLAIM)

    assert queue.add(proposal) is True
    assert queue.add(proposal) is False
    assert queue.approve("CLM-nothing", by="ana", at=NOON) is None
    approval = queue.approve(proposal.id, by="ana", at=NOON)

    assert queue.proposals() == (proposal,)
    assert queue.approvals() == (approval,)


def test_an_empty_queue_has_nothing(tmp_path: Path) -> None:
    queue = ClaimQueue(tmp_path / "new")

    assert (queue.proposals(), queue.approvals()) == ((), ())


def test_the_outbox_writes_the_letter(tmp_path: Path) -> None:
    proposal = propose(CLAIM)

    FolderOutbox(tmp_path / "outbox").deliver(proposal)

    assert (tmp_path / "outbox" / f"{proposal.id}.txt").read_text(encoding="utf-8") == (
        proposal.letter + "\n"
    )


def test_a_proposal_changed_after_it_was_approved_is_not_sent() -> None:
    outbox = Recorded()
    proposal = propose(CLAIM)
    approvals = [Approval(proposal=proposal.id, by="ana", at=NOON)]
    edited = proposal.model_copy(update={"claim": CLAIM.model_copy(update={"units": 500})})
    reworded = proposal.model_copy(update={"letter": "Send us 500 units."})

    assert intact(proposal)
    assert send(edited, approvals, outbox) == Tampered(proposal.id)
    assert send(reworded, approvals, outbox) == Tampered(proposal.id)
    assert outbox.delivered == []


def test_a_claim_is_sent_once() -> None:
    outbox = Recorded()
    proposal = propose(CLAIM)
    approvals = [Approval(proposal=proposal.id, by="ana", at=NOON)]

    assert send(proposal, approvals, outbox) == Sent(proposal.id)
    assert send(proposal, approvals, outbox) == AlreadySent(proposal.id)
    assert outbox.delivered == [proposal.id]


def test_the_outbox_knows_what_it_sent(tmp_path: Path) -> None:
    outbox = FolderOutbox(tmp_path / "outbox")
    proposal = propose(CLAIM)

    assert outbox.sent() == frozenset()
    outbox.deliver(proposal)
    assert outbox.sent() == {proposal.id}


@pytest.mark.parametrize(
    ("units", "coming", "problem"),
    [
        (12, {}, None),
        (12, {"washer-8": 12}, "the 12 units of washer-8 are already on their way"),
        (8, {"washer-8": 4}, None),
        (12, {"washer-8": 4}, "units must be between 1 and 8"),
        (12, {"nut-m6": 40}, None),
    ],
    ids=["nothing-coming", "all-coming", "rest-of-it", "more-than-the-rest", "another-article"],
)
def test_units_on_their_way_are_not_claimed(
    units: int, coming: dict[str, int], problem: str | None
) -> None:
    proposed = ClaimInput(delivery_id="ALB-1", sku="washer-8", units=units)

    assert claim_problem(proposed, SHORT, coming) == problem


def test_the_queue_keeps_what_was_set_aside(tmp_path: Path) -> None:
    from docket.claim_queue import Review

    queue = ClaimQueue(tmp_path)
    review = Review(delivery="ALB-1", reason="screw-m8 was not ordered", verdict={"kind": "ok"})

    assert queue.reviews() == ()
    queue.set_aside(review)

    assert queue.reviews() == (review,)
