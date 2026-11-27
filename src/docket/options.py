"""The options Docket weighed for reading delivery notes, with the evidence behind each decision
(lesson 12.4).

"Why this model and not that one?" is answered with the run that decided it, kept in the
repository: evals/candidates/ holds the run of every option that was measured, adopted or not,
and decisions.json says what was decided and why. A rejected option keeps its evidence, so the
same question months later gets the same answer, and the option can be measured again when
something changes.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, TypeAdapter

from docket.adoption import adoption_problems
from docket.metrics import Scorecard


class DecisionRecord(BaseModel, frozen=True, extra="forbid"):
    option: str
    run: str
    """The file in evals/candidates/ with the run that decided it."""
    verdict: Literal["adopted", "rejected"]
    reason: str
    lesson: str


DECISIONS: TypeAdapter[list[DecisionRecord]] = TypeAdapter(list[DecisionRecord])


@dataclass(frozen=True, slots=True)
class Option:
    record: DecisionRecord
    card: Scorecard


def reference_of(options: Sequence[Option]) -> Option:
    """The adopted option: the one every other is measured against. There must be one."""
    adopted = [option for option in options if option.record.verdict == "adopted"]
    if len(adopted) != 1:
        raise ValueError(f"exactly one option must be adopted, not {len(adopted)}")
    return adopted[0]


def shortfalls(option: Option, reference: Option) -> tuple[str, ...]:
    """What an option lacks to replace the reference, by the bar of lesson 10.1."""
    if option is reference:
        return ()
    return adoption_problems(option.card, reference.card)
