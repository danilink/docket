"""A candidate extractor in the shadow of the live one (lesson 11.3).

The live extractor decides; the shadow reads the same delivery note afterwards, goes through the
same checks, and its decision is only written down, never returned. Comparing the two over real
traffic says, before any switch, where the candidate would decide otherwise: what an evaluation
with expected answers cannot say about notes nobody labelled, and what the monitor of lesson
11.2 only says after the switch.

The comparison that matters most is not the decision. Two readings can both be accepted and be
different: one of them is a silent error, and only comparing the readings shows it.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from pydantic import BaseModel

from docket.documents import DeliveryNote
from docket.evaluation import differences
from docket.intake import Accepted, Outcome, Refused, ToReview
from docket.metrics import Decision, Proportion, wilson


class ShadowRecord(BaseModel, frozen=True, extra="forbid"):
    """One note read by both extractors: the versions, the two decisions, and whether the two
    readings say the same. No content, like the check log."""

    at: datetime
    live: str
    shadow: str
    live_decision: Decision
    shadow_decision: Decision
    same_reading: bool
    shadow_seconds: float


def decision_of(outcome: Outcome) -> Decision:
    match outcome:
        case Accepted():
            return "accepted"
        case ToReview():
            return "to_review"
        case Refused():
            return "refused"


def reading_of(outcome: Outcome) -> DeliveryNote | None:
    match outcome:
        case Accepted(delivery_note=note) | ToReview(delivery_note=note):
            return note
        case Refused():
            return None


def same_reading(live: Outcome, shadow: Outcome) -> bool:
    """Whether both read the same note: same reference and lines. Two refusals read nothing,
    and count as different: there is nothing to agree on."""
    first, second = reading_of(live), reading_of(shadow)
    if first is None or second is None:
        return False
    return first.reference == second.reference and differences(first, second) == ()


def shadow_record(
    live: Outcome,
    shadow: Outcome,
    *,
    live_version: str,
    shadow_version: str,
    at: datetime,
    seconds: float,
) -> ShadowRecord:
    return ShadowRecord(
        at=at,
        live=live_version,
        shadow=shadow_version,
        live_decision=decision_of(live),
        shadow_decision=decision_of(shadow),
        same_reading=same_reading(live, shadow),
        shadow_seconds=seconds,
    )


@dataclass(frozen=True, slots=True)
class ShadowReport:
    notes: int
    same_decision: Proportion
    same_reading: Proportion
    flips: dict[tuple[Decision, Decision], int]
    """How many notes went from each live decision to each other shadow decision."""
    accepted_apart: int
    """Both accepted, with different readings: one of the two is a silent error."""
    would_accept: int
    """The shadow accepts what the live one sent to a person or refused."""


def shadow_report(records: Sequence[ShadowRecord]) -> ShadowReport:
    total = len(records)
    flips: Counter[tuple[Decision, Decision]] = Counter(
        (record.live_decision, record.shadow_decision)
        for record in records
        if record.live_decision != record.shadow_decision
    )
    both_accepted = [
        record
        for record in records
        if record.live_decision == "accepted" and record.shadow_decision == "accepted"
    ]
    return ShadowReport(
        notes=total,
        same_decision=wilson(
            sum(1 for record in records if record.live_decision == record.shadow_decision), total
        ),
        same_reading=wilson(sum(1 for record in records if record.same_reading), total),
        flips=dict(sorted(flips.items())),
        accepted_apart=sum(1 for record in both_accepted if not record.same_reading),
        would_accept=sum(
            1
            for record in records
            if record.shadow_decision == "accepted" and record.live_decision != "accepted"
        ),
    )
