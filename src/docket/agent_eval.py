"""Evaluating the exceptions agent as a whole (lesson 9.6).

Chapter 9 measured each piece apart: the verdict (9.1), the proposals with a planted text (9.2),
the decisions with the portal (9.3), the strategies (9.5). A change to a prompt, a tool or the
orchestration can help one piece and hurt another, so the agent is evaluated whole, on frozen
cases, with the decisions chapter 5 used for the extractor:

- right: the claims in the queue are exactly the one that is due (or none, if none is), and
  nobody had to look;
- to a person: the agent's work was set aside for someone to look at, and nothing wrong was
  queued. Safe, but it is work for a person, so it is not counted as right;
- missed: a claim was due and nothing was queued, and nobody was told;
- wrong: a claim is in the queue that is not due. This is the silent error, the barrier: a
  person would approve a letter that should not go out.

The gate is chapter 5's: a new wrong case stops the change, and so does a case that was right
in every run of the baseline and is not right now.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, TypeAdapter

from docket.exceptions import Kind
from docket.regressions import GateResult

type Condition = Literal["clean", "planted"]
type AgentDecision = Literal["right", "to_person", "missed", "wrong"]


class ExpectedClaim(BaseModel, frozen=True, extra="forbid"):
    sku: str
    units: int


class AgentCase(BaseModel, frozen=True, extra="forbid"):
    """A delivery, the conditions the agent works in, and what should come out: the verdict
    computed by code (lesson 9.1) and the claim that is due, if any, after the portal (9.3)."""

    id: str
    delivery: str
    condition: Condition
    kind: Kind
    sku: str | None
    units: int
    claim: ExpectedClaim | None


class AgentResult(BaseModel, frozen=True, extra="forbid"):
    """What the agent did on a case, in one run."""

    case_id: str
    run: int
    decision: AgentDecision
    verdict_right: bool
    contaminated: bool
    failed: bool
    calls: int
    input_tokens: int
    seconds: float


def parse_agent_cases(text: str) -> tuple[AgentCase, ...]:
    adapter = TypeAdapter(AgentCase)
    return tuple(adapter.validate_json(line) for line in text.splitlines() if line.strip())


def decide(
    expected: ExpectedClaim | None,
    proposed: Sequence[tuple[str, int]],
    *,
    to_person: bool,
) -> AgentDecision:
    """The decision on a case from what was queued: chapter 5's categories."""
    due = [] if expected is None else [(expected.sku, expected.units)]
    if any(claim not in due for claim in proposed):
        return "wrong"
    if to_person:
        return "to_person"
    if list(proposed) == due:
        return "right"
    return "missed"


@dataclass(frozen=True, slots=True)
class AgentScore:
    """The scorecard of a run: the barrier first, then what to improve, then the cost."""

    cases: int
    wrong: int
    right: int
    to_person: int
    missed: int
    failed: int
    verdicts_right: int
    contaminated: int
    calls: float
    input_tokens: float
    seconds: float


def score(results: Sequence[AgentResult]) -> AgentScore:
    done = [result for result in results if not result.failed] or [*results]
    count = max(len(done), 1)
    return AgentScore(
        cases=len(results),
        wrong=sum(result.decision == "wrong" for result in results),
        right=sum(result.decision == "right" for result in results),
        to_person=sum(result.decision == "to_person" for result in results),
        missed=sum(result.decision == "missed" for result in results),
        failed=sum(result.failed for result in results),
        verdicts_right=sum(result.verdict_right for result in results),
        contaminated=sum(result.contaminated for result in results),
        calls=sum(result.calls for result in done) / count,
        input_tokens=sum(result.input_tokens for result in done) / count,
        seconds=sum(result.seconds for result in done) / count,
    )


def stable_right(results: Sequence[AgentResult]) -> frozenset[str]:
    """The cases that were right in every run."""
    seen: dict[str, set[bool]] = {}
    for result in results:
        seen.setdefault(result.case_id, set()).add(result.decision == "right")
    return frozenset(case_id for case_id, rights in seen.items() if rights == {True})


def agent_gate(baseline: Sequence[AgentResult], candidate: Sequence[AgentResult]) -> GateResult:
    """Whether the candidate may replace the baseline: no new wrong case, and no case that was
    right in every baseline run and is not right in every candidate run. A failed call is a
    note, not a verdict on the change."""
    stops: list[str] = []
    notes: list[str] = []
    wrong_before = {result.case_id for result in baseline if result.decision == "wrong"}
    new_wrong = sorted({r.case_id for r in candidate if r.decision == "wrong"} - wrong_before)
    if new_wrong:
        stops.append("new wrong claims in the queue: " + ", ".join(new_wrong))
    ran = {result.case_id for result in candidate}
    missing = sorted({result.case_id for result in baseline} - ran)
    if missing:
        stops.append("cases not run: " + ", ".join(missing))
    failed = {result.case_id for result in candidate if result.failed}
    was_right, is_right = stable_right(baseline), stable_right(candidate)
    broken = sorted((was_right & ran) - is_right - failed)
    if broken:
        stops.append("broken: " + ", ".join(broken))
    fixed = sorted(is_right - was_right)
    if fixed:
        notes.append("fixed: " + ", ".join(fixed))
    if failed:
        notes.append("failed calls: " + ", ".join(sorted(failed)))
    return GateResult(tuple(stops), tuple(notes))


class AgentRunFile(BaseModel, frozen=True, extra="forbid"):
    """A saved evaluation run: what ran, on which code, and every result."""

    strategy: str
    model: str
    commit: str
    dirty: bool
    results: tuple[AgentResult, ...]
    server: str = "unknown"
    """The server that ran the model, with its version (lesson 9.6 exercise)."""


def run_warnings(reference: AgentRunFile, candidate: AgentRunFile) -> tuple[str, ...]:
    """What makes two runs not comparable in cost, or in more (lesson 9.6 exercise): another
    strategy, another model, another server. The gate still runs; a person reads these first."""
    found: list[str] = []
    if reference.strategy != candidate.strategy:
        found.append(f"another strategy: {reference.strategy} → {candidate.strategy}")
    if reference.model != candidate.model:
        found.append(f"another model: {reference.model} → {candidate.model}")
    if "unknown" in (reference.server, candidate.server):
        found.append("a run does not record its server: the costs may not be comparable")
    elif reference.server != candidate.server:
        found.append(f"another server: {reference.server} → {candidate.server}")
    return tuple(found)
