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
    outside_the_bar: str | None = None
    """For an option rejected although it clears the bar: the reason the bar does not measure,
    like a licence, a cost or where the data goes (lesson 12.4 exercise)."""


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


def decision_problems(options: Sequence[Option]) -> tuple[str, ...]:
    """Where the record of decisions contradicts its own evidence (lesson 12.4 exercise): no
    single reference, or an option rejected although it clears the bar with no reason the bar
    does not measure. Either the reason is written down, or the option should be adopted."""
    adopted = [option for option in options if option.record.verdict == "adopted"]
    if len(adopted) != 1:
        return (f"exactly one option must be adopted, not {len(adopted)}",)
    reference = adopted[0]
    problems: list[str] = []
    for option in options:
        if option is reference or option.record.outside_the_bar is not None:
            continue
        if not shortfalls(option, reference):
            problems.append(
                f"{option.record.option} is rejected but clears the bar: write the reason the "
                "bar does not measure (outside_the_bar), or adopt it"
            )
    return tuple(problems)
