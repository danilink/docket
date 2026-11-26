"""When a difference between two runs should stop a change (lesson 5.5).

The same configuration, run again, does not give the same results: the model varies. A rule that
stops a change whenever a case gets worse stops good changes because of noise; a rule on the
total ("exact may not drop more than X") has to set X wider than the noise, and with 19 cases
that is wider than most regressions. So the rule works case by case, with the noise measured:

- The guardrail is not negotiable and noise does not excuse it: a silent error in a case that had
  none in the baseline stops the change.
- A case the baseline read right, and that is stable (right in every run of the same
  configuration), stops the change if the candidate breaks it.
- A case known to be unstable that breaks is a note, not a stop: it would break with no change.
"""

from collections.abc import Sequence, Set
from dataclasses import dataclass

from pydantic import BaseModel

from docket.golden import GoldenCase
from docket.metrics import CaseResult, is_silent
from docket.runs import compare, is_right


class NoiseRecord(BaseModel, frozen=True, extra="forbid"):
    """The cases that change between runs of the same configuration, and where that was seen."""

    dataset: str
    """The digest of the dataset the runs were made on: on another one, the ids mean nothing."""
    runs: tuple[str, ...]
    unstable: tuple[str, ...]


def unstable_cases(runs: Sequence[Sequence[CaseResult]]) -> tuple[str, ...]:
    """The cases read right in some runs and wrong in others, all with the same configuration."""
    seen: dict[str, set[bool]] = {}
    for results in runs:
        for result in results:
            seen.setdefault(result.case_id, set()).add(is_right(result))
    return tuple(sorted(case_id for case_id, outcomes in seen.items() if len(outcomes) > 1))


def noise_problems(noise: NoiseRecord, dataset: str, min_runs: int = 3) -> tuple[str, ...]:
    """Why a noise record cannot be trusted for a dataset (lesson 5.5 exercise): measured on
    another one, its ids are other documents; with two runs, a case wrong one time in three
    looks stable 5 times in 9, and with three runs, 1 time in 3."""
    found: list[str] = []
    if noise.dataset != dataset:
        found.append(f"the noise was measured on another dataset: {noise.dataset}, not {dataset}")
    if len(noise.runs) < min_runs:
        found.append(
            f"the noise was measured with {len(noise.runs)} runs; it takes at least {min_runs}"
        )
    return tuple(found)


def quick_subset(cases: Sequence[GoldenCase]) -> tuple[GoldenCase, ...]:
    """Few cases that cover every tag (lesson 5.6): what a git hook can afford to run.

    It picks, each time, the case that covers most tags not covered yet, the first one on a tie;
    a case without tags says nothing about what it tests, so it always goes in.
    """
    uncovered = {tag for case in cases for tag in case.tags}
    chosen: list[GoldenCase] = []
    while uncovered:
        best = max(cases, key=lambda case: len(uncovered.intersection(case.tags)))
        chosen.append(best)
        uncovered -= set(best.tags)
    chosen.extend(case for case in cases if not case.tags)
    return tuple(chosen)


def restrict(results: Sequence[CaseResult], case_ids: Set[str]) -> list[CaseResult]:
    """The results of the cases asked for: a baseline cut to what a quick run ran."""
    return [result for result in results if result.case_id in case_ids]


@dataclass(frozen=True, slots=True)
class Thresholds:
    max_broken: int = 0
    """Stable cases the candidate may break and still pass."""


@dataclass(frozen=True, slots=True)
class GateResult:
    stops: tuple[str, ...]
    """Why the change is stopped; empty if it is not."""
    notes: tuple[str, ...]
    """Differences worth seeing that do not stop it."""

    @property
    def passes(self) -> bool:
        return not self.stops


def gate(
    baseline: Sequence[CaseResult],
    candidate: Sequence[CaseResult],
    unstable: Set[str],
    thresholds: Thresholds = Thresholds(),
) -> GateResult:
    """Whether the candidate may replace the baseline, by the rules of the module's docstring."""
    stops: list[str] = []
    notes: list[str] = []
    silent_before = {result.case_id for result in baseline if is_silent(result)}
    new_silent = [
        result.case_id
        for result in candidate
        if is_silent(result) and result.case_id not in silent_before
    ]
    if new_silent:
        stops.append("new silent errors: " + ", ".join(new_silent))
    comparison = compare(baseline, candidate)
    if comparison.missing:
        stops.append("cases not run: " + ", ".join(comparison.missing))
    stable = [case_id for case_id in comparison.broken if case_id not in unstable]
    if len(stable) > thresholds.max_broken:
        stops.append("broken: " + ", ".join(stable))
    elif stable:
        notes.append("broken, within the threshold: " + ", ".join(stable))
    noisy = [case_id for case_id in comparison.broken if case_id in unstable]
    if noisy:
        notes.append("broken, but unstable: " + ", ".join(noisy))
    if comparison.fixed:
        notes.append("fixed: " + ", ".join(comparison.fixed))
    return GateResult(tuple(stops), tuple(notes))


class SeenRecord(BaseModel, frozen=True, extra="forbid"):
    """The golden cases someone looked at to decide how to train (lesson 10.5 exercise). Getting
    one of them right proves less than getting right a case nobody looked at: the training was
    shaped to pass it."""

    cases: tuple[str, ...]
    why: str


def seen_right(candidate: Sequence[CaseResult], seen: Set[str]) -> tuple[str, ...]:
    """The cases that were looked at and that the candidate reads right, in their order. Not
    only the fixed ones: a case the baseline already read right and an earlier candidate broke
    counts too, because what was looked at is the candidate's training, not the baseline."""
    return tuple(
        result.case_id for result in candidate if result.case_id in seen and is_right(result)
    )
