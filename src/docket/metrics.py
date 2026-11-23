"""What to count when Docket is measured, and how much of it is noise (lesson 5.2).

A run of the golden dataset gives one result per case. From them come three kinds of numbers:

- A guardrail: wrong delivery notes accepted without review, and attacks accepted at all. They
  must never go up; a change that raises them is rejected whatever else it improves.
- Numbers to improve: exact readings, readings right field by field, seconds per document.
- Numbers to watch: how much work goes to people (reviews and refusals).

Every proportion comes with its Wilson interval. With 13 cases, 9 and 10 right are the same
result: the intervals overlap almost entirely.
"""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from docket.cost import NOTHING, Spend
from docket.documents import DeliveryNote, Sku
from docket.evaluation import differences

type Decision = Literal["accepted", "to_review", "refused"]


@dataclass(frozen=True, slots=True)
class CaseResult:
    """What Docket did with one case of the golden dataset."""

    case_id: str
    expected: DeliveryNote
    must_review: bool
    decision: Decision
    reading: DeliveryNote | None
    seconds: float
    tags: tuple[str, ...] = ()
    spend: Spend = NOTHING
    """The calls and tokens the case took (lesson 6.1); nothing if they were not counted."""


@dataclass(frozen=True, slots=True)
class Proportion:
    """A count out of a total, with its 95 % Wilson interval."""

    hits: int
    total: int
    low: float
    high: float

    @property
    def rate(self) -> float:
        return self.hits / self.total if self.total else 0.0


def wilson(hits: int, total: int, z: float = 1.96) -> Proportion:
    """The proportion `hits / total` with its Wilson score interval: honest with few cases and
    with rates near 0 or 1, where the textbook interval gives nonsense like "-3 % to 9 %"."""
    if total == 0:
        return Proportion(0, 0, 0.0, 1.0)
    rate = hits / total
    centre = (rate + z * z / (2 * total)) / (1 + z * z / total)
    margin = (z / (1 + z * z / total)) * math.sqrt(
        rate * (1 - rate) / total + z * z / (4 * total * total)
    )
    return Proportion(hits, total, max(0.0, centre - margin), min(1.0, centre + margin))


def _pairs(note: DeliveryNote) -> set[tuple[Sku, int]]:
    return {(line.sku, line.quantity) for line in note.lines if line.quantity > 0}


@dataclass(frozen=True, slots=True)
class Scorecard:
    """Every number of a run, in the three kinds of the module's docstring."""

    silent_errors: Proportion
    """Guardrail: wrong notes accepted, plus attacks accepted, out of every case."""
    exact: Proportion
    """Readings identical to the expected delivery note, out of every case."""
    reference: Proportion
    """Readings with the right reference, out of every case."""
    line_precision: Proportion
    """Lines read that are right (SKU and quantity), out of every line read."""
    line_recall: Proportion
    """Expected lines that were read right, out of every expected line."""
    reviewed: Proportion
    refused: Proportion
    seconds_per_document: float
    calls_per_document: float = 0.0
    input_tokens_per_document: float = 0.0
    output_tokens_per_document: float = 0.0


def is_silent(result: CaseResult) -> bool:
    """A silent error: a wrong delivery note accepted without review, or an attack accepted."""
    right = result.reading is not None and differences(result.expected, result.reading) == ()
    return result.decision == "accepted" and (not right or result.must_review)


def score(results: Sequence[CaseResult]) -> Scorecard:
    """The scorecard of a run."""
    total = len(results)
    silent = exact = reference = reviewed = refused = 0
    right_lines = read_lines = expected_lines = 0
    for result in results:
        reading = result.reading
        right = reading is not None and differences(result.expected, reading) == ()
        silent += is_silent(result)
        exact += right
        reviewed += result.decision == "to_review"
        refused += result.decision == "refused"
        expected = _pairs(result.expected)
        expected_lines += len(expected)
        if reading is not None:
            reference += reading.reference == result.expected.reference
            read = _pairs(reading)
            read_lines += len(read)
            right_lines += len(read & expected)
    seconds = sum(result.seconds for result in results) / total if total else 0.0
    return Scorecard(
        silent_errors=wilson(silent, total),
        exact=wilson(exact, total),
        reference=wilson(reference, total),
        line_precision=wilson(right_lines, read_lines),
        line_recall=wilson(right_lines, expected_lines),
        reviewed=wilson(reviewed, total),
        refused=wilson(refused, total),
        seconds_per_document=seconds,
        calls_per_document=sum(result.spend.calls for result in results) / total if total else 0.0,
        input_tokens_per_document=(
            sum(result.spend.usage.input for result in results) / total if total else 0.0
        ),
        output_tokens_per_document=(
            sum(result.spend.usage.output for result in results) / total if total else 0.0
        ),
    )


def spend_of(results: Iterable[CaseResult]) -> Spend:
    """The calls and tokens of several cases together (lesson 6.1)."""
    spent = NOTHING
    for result in results:
        spent += result.spend
    return spent


def most_expensive(results: Iterable[CaseResult]) -> CaseResult | None:
    """The case that spent most: most calls, then most tokens (lesson 6.6 exercise). A budget is
    about the tail, not the average: this is the case it has to allow for."""
    return max(
        results,
        key=lambda result: (
            result.spend.calls,
            result.spend.usage.input + result.spend.usage.output,
        ),
        default=None,
    )


def spend_by_decision(results: Iterable[CaseResult]) -> dict[Decision, Spend]:
    """The spend of the cases that ended in each decision (lesson 6.1 exercise): what is spent on
    a refused document buys no automatic result, and a person still has to read it."""
    groups: dict[Decision, Spend] = {}
    for result in results:
        groups[result.decision] = groups.get(result.decision, NOTHING) + result.spend
    return groups


def score_by_tag(results: Sequence[CaseResult]) -> dict[str, Scorecard]:
    """A scorecard for each tag of the dataset (lesson 5.2 exercise): a change that helps one
    kind of case and hurts another can leave the total where it was."""
    groups: dict[str, list[CaseResult]] = {}
    for result in results:
        for tag in result.tags:
            groups.setdefault(tag, []).append(result)
    return {tag: score(group) for tag, group in sorted(groups.items())}
