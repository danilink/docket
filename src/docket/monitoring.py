"""Watching quality without expected answers (lesson 11.2).

In production nobody knows the right reading of each delivery note: that was the whole point of
reading it. But Docket knows what it did with each one, and that leaves a trace: how many it
accepted, sent to a person or refused, and why. When the model, its quantization or its server
changes, that mix changes too, often before anyone complains. This module keeps one record per
note checked, summarizes a window of records, and compares two windows.

A change is not a verdict. It says that something moved, not whether for better or worse, and a
person looks. That is also why the comparison is careful with noise: two windows with the same
model and different notes must not raise an alarm, or people stop reading the alarms. A rate
only counts as changed when the Wilson intervals of the two windows do not overlap.

The records hold no content: the decision, the kind of each reason ("shortage", "suspicious
text"), never its SKUs or quantities.
"""

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime

from pydantic import BaseModel

from docket.comparison import Surplus
from docket.intake import Accepted, Outcome, Refused, ToReview
from docket.metrics import Decision, Proportion, wilson

DECISIONS: tuple[Decision, ...] = ("accepted", "to_review", "refused")


class CheckRecord(BaseModel, frozen=True, extra="forbid"):
    """What Docket did with one delivery note, as the check log keeps it."""

    at: datetime
    model: str
    version: str = ""
    """The extractor's version (lesson 11.3); empty in records written before it."""
    decision: Decision
    reasons: tuple[str, ...] = ()
    """The kind of each reason, without its details."""
    seconds: float
    surplus: bool = False
    """Accepted with more units than ordered of some article: where a misread quantity hides,
    because a surplus needs no claim (lesson 11.2 exercise)."""


def reason_kind(reason: str) -> str:
    """The kind of a reason: what comes before its details ("shortage: nut-m6, 4 units")."""
    return reason.split(":", 1)[0].strip()


def record_of(
    outcome: Outcome, *, model: str, at: datetime, seconds: float, version: str = ""
) -> CheckRecord:
    """The record of one note checked."""
    match outcome:
        case Accepted(comparison=comparison):
            surplus = any(isinstance(result, Surplus) for result in comparison)
            return CheckRecord(
                at=at,
                model=model,
                version=version,
                decision="accepted",
                seconds=seconds,
                surplus=surplus,
            )
        case ToReview(reasons=reasons):
            kinds = tuple(reason_kind(reason) for reason in reasons)
            return CheckRecord(
                at=at,
                model=model,
                version=version,
                decision="to_review",
                reasons=kinds,
                seconds=seconds,
            )
        case Refused():
            return CheckRecord(
                at=at, model=model, version=version, decision="refused", seconds=seconds
            )


def parse_records(lines: Iterable[str]) -> list[CheckRecord]:
    return [CheckRecord.model_validate_json(line) for line in lines if line.strip()]


@dataclass(frozen=True, slots=True)
class Window:
    """A stretch of traffic, summarized."""

    notes: int
    models: tuple[str, ...]
    versions: tuple[str, ...]
    decisions: dict[Decision, Proportion]
    reasons: dict[str, Proportion]
    """Notes with each kind of reason, out of every note."""
    median_seconds: float
    surplus: Proportion
    """Notes accepted with a surplus, out of every note."""


def summarize(records: Sequence[CheckRecord]) -> Window:
    total = len(records)
    decisions = Counter(record.decision for record in records)
    reasons: Counter[str] = Counter()
    for record in records:
        reasons.update(set(record.reasons))
    seconds = sorted(record.seconds for record in records)
    return Window(
        notes=total,
        models=tuple(sorted({record.model for record in records})),
        versions=tuple(sorted({record.version for record in records if record.version})),
        decisions={decision: wilson(decisions[decision], total) for decision in DECISIONS},
        reasons={kind: wilson(count, total) for kind, count in sorted(reasons.items())},
        median_seconds=seconds[total // 2] if seconds else 0.0,
        surplus=wilson(sum(1 for record in records if record.surplus), total),
    )


def moved(before: Proportion, after: Proportion) -> bool:
    """Whether a rate changed beyond noise: the two intervals do not overlap."""
    return after.low > before.high or after.high < before.low


def describe_rate(name: str, before: Proportion, after: Proportion) -> str:
    counts = f"{before.hits}/{before.total} -> {after.hits}/{after.total}"
    return f"{name}: {before.rate:.0%} -> {after.rate:.0%} ({counts})"


@dataclass(frozen=True, slots=True)
class Change:
    """Something that moved between two windows, for a person to look at."""

    what: str


def changes(before: Window, after: Window, *, slower: float = 1.5) -> tuple[Change, ...]:
    """What moved from one window to the next: a model that is not the same, a decision or a kind
    of reason whose rate moved beyond noise, or notes that take `slower` times longer or less."""
    found: list[Change] = []
    if before.models != after.models:
        found.append(Change(f"model: {', '.join(before.models)} -> {', '.join(after.models)}"))
    if before.versions != after.versions:
        then, now = ", ".join(before.versions) or "-", ", ".join(after.versions) or "-"
        found.append(Change(f"version: {then} -> {now}"))
    for decision in DECISIONS:
        if moved(before.decisions[decision], after.decisions[decision]):
            found.append(
                Change(
                    describe_rate(decision, before.decisions[decision], after.decisions[decision])
                )
            )
    for kind in sorted(set(before.reasons) | set(after.reasons)):
        then = before.reasons.get(kind, wilson(0, before.notes))
        now = after.reasons.get(kind, wilson(0, after.notes))
        if moved(then, now):
            found.append(Change(describe_rate(f"reason {kind!r}", then, now)))
    if moved(before.surplus, after.surplus):
        found.append(
            Change(describe_rate("accepted with a surplus", before.surplus, after.surplus))
        )
    if before.median_seconds and after.median_seconds:
        ratio = after.median_seconds / before.median_seconds
        if ratio >= slower or ratio <= 1 / slower:
            found.append(
                Change(f"median seconds: {before.median_seconds:.1f} -> {after.median_seconds:.1f}")
            )
    return tuple(found)
