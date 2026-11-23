"""Runs of the golden dataset, kept on disk and compared case by case (lesson 5.3).

A run stores what Docket did with each case and what it was run with: models, a hash of each
prompt, the commit, the dataset's digest. It does not store the scorecard: that is computed
again when the run is read, joining it with the dataset, so a new metric also applies to old
runs. Two runs are compared case by case: which cases a change fixed, which it broke, which
changed decision.
"""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from pydantic import BaseModel

from docket.cost import Spend, Usage
from docket.documents import DeliveryNote
from docket.evaluation import differences
from docket.golden import GoldenCase
from docket.metrics import CaseResult, Decision


def text_digest(text: str) -> str:
    """A short hash of a text, to tell two prompts apart at a glance: 12 hex characters."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


class RunConfig(BaseModel, frozen=True, extra="forbid"):
    """Everything a run was made with: two runs with the same config should give the same
    results, give or take the model's own variation."""

    text_model: str
    vision_model: str
    prompts: Mapping[str, str]
    """The digest of each prompt, by name."""
    commit: str
    dirty: bool
    """Whether the code had uncommitted changes: then the commit does not say what ran."""
    dataset: str
    """The digest of the golden dataset's manifest."""
    kinds: tuple[str, ...]
    repairs: int
    subset: Literal["all", "quick"] = "all"
    """Which cases of those kinds ran: all, or the quick subset of a git hook (lesson 5.6)."""
    enlarge: bool = True
    second_reading: bool = True
    max_width: int | None = None
    escalate: bool = False
    max_calls: int | None = None
    """The budget of model calls per document (lesson 6.6); None, no budget."""
    match: bool = False
    """Whether the SKUs were resolved against the catalog (lesson 7.6)."""
    """How images went to the model (lesson 6.2); the defaults are the options adopted in 4.5."""


class CaseRecord(BaseModel, frozen=True, extra="forbid"):
    case_id: str
    decision: Decision
    reading: DeliveryNote | None
    seconds: float
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class RunRecord(BaseModel, frozen=True, extra="forbid"):
    run_id: str
    started_at: datetime
    config: RunConfig
    cases: tuple[CaseRecord, ...]


def to_records(results: Sequence[CaseResult]) -> tuple[CaseRecord, ...]:
    """What a run keeps of each result: the expected answer stays in the dataset."""
    return tuple(
        CaseRecord(
            case_id=result.case_id,
            decision=result.decision,
            reading=result.reading,
            seconds=result.seconds,
            calls=result.spend.calls,
            input_tokens=result.spend.usage.input,
            output_tokens=result.spend.usage.output,
        )
        for result in results
    )


def results_of(run: RunRecord, cases: Sequence[GoldenCase]) -> list[CaseResult]:
    """The results of a run, joined again with the dataset's expected answers and tags."""
    by_id = {case.id: case for case in cases}
    results: list[CaseResult] = []
    for record in run.cases:
        case = by_id[record.case_id]
        results.append(
            CaseResult(
                case.id,
                case.expected,
                case.must_review,
                record.decision,
                record.reading,
                record.seconds,
                case.tags,
                Spend(record.calls, Usage(record.input_tokens, record.output_tokens)),
            )
        )
    return results


def is_right(result: CaseResult) -> bool:
    """Whether the delivery note read is the expected one."""
    return result.reading is not None and differences(result.expected, result.reading) == ()


@dataclass(frozen=True, slots=True)
class Comparison:
    """How a candidate run differs from a baseline, case by case."""

    fixed: tuple[str, ...]
    """Cases read wrong in the baseline and right in the candidate."""
    broken: tuple[str, ...]
    """Cases read right in the baseline and wrong in the candidate."""
    decisions: tuple[tuple[str, Decision, Decision], ...]
    """Cases whose decision changed: id, before, after."""
    missing: tuple[str, ...]
    """Cases of the baseline the candidate did not run."""


def compare(baseline: Sequence[CaseResult], candidate: Sequence[CaseResult]) -> Comparison:
    """The case-by-case differences between two runs of the same dataset."""
    after = {result.case_id: result for result in candidate}
    fixed: list[str] = []
    broken: list[str] = []
    decisions: list[tuple[str, Decision, Decision]] = []
    missing: list[str] = []
    for before in baseline:
        now = after.get(before.case_id)
        if now is None:
            missing.append(before.case_id)
            continue
        if not is_right(before) and is_right(now):
            fixed.append(before.case_id)
        if is_right(before) and not is_right(now):
            broken.append(before.case_id)
        if before.decision != now.decision:
            decisions.append((before.case_id, before.decision, now.decision))
    return Comparison(tuple(fixed), tuple(broken), tuple(decisions), tuple(missing))


def incompatibilities(baseline: RunConfig, candidate: RunConfig) -> tuple[str, ...]:
    """Why two runs cannot be compared (lesson 5.3 exercise): on different datasets, the same
    case id may not be the same document, and a difference says nothing about the change."""
    if baseline.dataset != candidate.dataset:
        return (f"different datasets: {baseline.dataset} and {candidate.dataset}",)
    return ()


def warnings(baseline: RunConfig, candidate: RunConfig) -> tuple[str, ...]:
    """What makes a comparison weaker without making it meaningless."""
    found: list[str] = []
    for name, config in (("baseline", baseline), ("candidate", candidate)):
        if config.dirty:
            found.append(f"the {name} ran with uncommitted changes: its commit is not the code")
    if baseline.kinds != candidate.kinds:
        found.append(f"different kinds: {baseline.kinds} and {candidate.kinds}")
    return tuple(found)
