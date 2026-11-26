"""Whether to adopt a model, by the bar written before training it (lessons 10.1 and 10.6).

The gate of chapter 5 answers whether a candidate may replace the baseline case by case: no new
silent error, no stable case broken. A model change needs that and more, because a smaller
model is only worth its trouble if it pays: lesson 10.1 wrote, before any training, that the
fine-tuned extractor is adopted only with no silent error, at least 15 of the 19 text notes
exact, and faster than lfm3. Written here, the decision is an output of the program, measured
against the reference run on the same machine and day, and not a paragraph.
"""

from dataclasses import dataclass

from docket.metrics import Scorecard


@dataclass(frozen=True, slots=True)
class AdoptionBar:
    max_silent: int
    min_exact: int
    faster: bool
    """Whether the candidate must take fewer seconds per note than the reference."""


BAR_10_1 = AdoptionBar(max_silent=0, min_exact=15, faster=True)
"""The bar lesson 10.1 wrote for the fine-tuned extractor, before training it."""


def adoption_problems(
    candidate: Scorecard, reference: Scorecard, bar: AdoptionBar = BAR_10_1
) -> tuple[str, ...]:
    """Why the candidate falls short of the bar, or nothing if it clears it. A run that made no
    model calls, like a replay of recorded readings (lesson 10.4), has measured no speed."""
    problems: list[str] = []
    if candidate.silent_errors.hits > bar.max_silent:
        problems.append(
            f"silent errors: {candidate.silent_errors.hits}, at most {bar.max_silent} allowed"
        )
    exact = candidate.exact
    if exact.hits < bar.min_exact:
        problems.append(f"exact: {exact.hits}/{exact.total}, at least {bar.min_exact} needed")
    if bar.faster and candidate.calls_per_document == 0:
        problems.append("seconds per note: not measured, the run made no model calls")
    elif bar.faster and candidate.seconds_per_document >= reference.seconds_per_document:
        problems.append(
            f"seconds per note: {candidate.seconds_per_document:.1f}, "
            f"not below the reference's {reference.seconds_per_document:.1f}"
        )
    return tuple(problems)
