"""Evaluating the assistant against labels, run several times (lesson 8.5).

No judge model: the questions carry a person's labels, written once. An answer about incidents
is right if it says nothing when nothing is relevant, or cites only relevant incidents, at least
one, with no problems the code found; citing an irrelevant incident is the invented relevance of
lesson 8.3, now counted. An answer with a figure is right if it carries the expected figure and
no figure from nowhere. Answers vary from run to run, so every question is asked several times:
its score is how many times it was right, and a question right some times and wrong others is
unstable (lesson 5.5).
"""

from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel

from docket.llm import CallFailure, ToolAnswer
from docket.metrics import Proportion, wilson
from docket.rag import Answer, figures


def grade_incidents(
    answer: Answer | CallFailure, relevant: Sequence[str], problems: Sequence[str]
) -> bool:
    """Whether an answer from the incidents is right, by the labels."""
    if not isinstance(answer, Answer) or problems:
        return False
    if not relevant:
        return not answer.found
    return answer.found and bool(answer.citations) and set(answer.citations) <= set(relevant)


def grade_figure(answer: ToolAnswer | CallFailure, expected: int, problems: Sequence[str]) -> bool:
    """Whether an answer from the tools carries the expected figure, and only figures it was
    given."""
    if not isinstance(answer, ToolAnswer) or problems:
        return False
    return str(expected) in figures(answer.text)


class QuestionScore(BaseModel, frozen=True, extra="forbid"):
    question: str
    passes: int
    runs: int


class AssistantEvaluation(BaseModel, frozen=True, extra="forbid"):
    """An evaluation kept on disk, to compare with the next one (lesson 8.5 exercise)."""

    model: str
    runs: int
    scores: tuple[QuestionScore, ...]


@dataclass(frozen=True, slots=True)
class ScoreChanges:
    """How a new evaluation differs from an old one, question by question: question, passes
    before, passes after."""

    better: tuple[tuple[str, int, int], ...]
    worse: tuple[tuple[str, int, int], ...]
    missing: tuple[str, ...]


def overall(scores: Sequence[QuestionScore]) -> Proportion:
    """Every run of every question that was right, with its Wilson interval."""
    return wilson(sum(score.passes for score in scores), sum(score.runs for score in scores))


def unstable(scores: Sequence[QuestionScore]) -> tuple[str, ...]:
    """The questions right some times and wrong others: one run says nothing about them."""
    return tuple(score.question for score in scores if 0 < score.passes < score.runs)


def compare_scores(before: Sequence[QuestionScore], after: Sequence[QuestionScore]) -> ScoreChanges:
    """The questions right more times, right fewer times, and gone, from one evaluation to the
    next. With a few runs per question, a change of one may be noise (lesson 5.5): read it
    next to the unstable questions."""
    now = {score.question: score.passes for score in after}
    better: list[tuple[str, int, int]] = []
    worse: list[tuple[str, int, int]] = []
    missing: list[str] = []
    for score in before:
        passes = now.get(score.question)
        if passes is None:
            missing.append(score.question)
        elif passes > score.passes:
            better.append((score.question, score.passes, passes))
        elif passes < score.passes:
            worse.append((score.question, score.passes, passes))
    return ScoreChanges(tuple(better), tuple(worse), tuple(missing))
