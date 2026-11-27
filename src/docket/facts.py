"""Docket's numbers, each with where it comes from (lesson 12.1).

In a design interview, a number said without a source is an opinion: "about 80 % right" invites
"on what?". Every fact here is computed from a file the repository versions, the same files the
gates of chapters 5 and 9 read, so it says which run, which model and which day it comes from,
and it cannot drift from what was measured. Nothing is typed by hand.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta

from docket.agent_eval import AgentRunFile
from docket.agent_eval import score as agent_score
from docket.golden import GoldenCase
from docket.metrics import Proportion, score
from docket.runs import RunRecord, results_of


@dataclass(frozen=True, slots=True)
class Fact:
    name: str
    value: str
    source: str
    model: str
    measured: date | None = None


def share(proportion: Proportion) -> str:
    """The count, the rate and its interval, as chapter 5 said them: 15/19 (79%, 57%-91%)."""
    return (
        f"{proportion.hits}/{proportion.total} ({proportion.rate:.0%}, "
        f"{proportion.low:.0%}-{proportion.high:.0%})"
    )


def golden_facts(cases: Sequence[GoldenCase], source: str) -> list[Fact]:
    text = sum(1 for case in cases if case.kind == "text")
    return [
        Fact(
            "golden dataset",
            f"{len(cases)} cases: {text} text, {len(cases) - text} PDFs and photos",
            source,
            "-",
        )
    ]


def extractor_facts(run: RunRecord, cases: Sequence[GoldenCase], source: str) -> list[Fact]:
    """What a run of the extractor says: right, silent errors, time and, if metered, tokens."""
    card = score(results_of(run, cases))
    model = run.config.text_model
    when = run.started_at.date()
    kinds = ", ".join(run.config.kinds) if len(run.config.kinds) == 1 else "every kind"
    facts = [
        Fact(f"read exactly ({kinds})", share(card.exact), source, model, when),
        Fact(f"silent errors ({kinds})", share(card.silent_errors), source, model, when),
        Fact(
            f"seconds per note ({kinds})", f"{card.seconds_per_document:.1f}", source, model, when
        ),
    ]
    if card.calls_per_document:
        facts.append(
            Fact(
                f"model calls and tokens per note ({kinds})",
                f"{card.calls_per_document:.1f} calls, {card.input_tokens_per_document:.0f} in, "
                f"{card.output_tokens_per_document:.0f} out",
                source,
                model,
                when,
            )
        )
    return facts


def agent_facts(run: AgentRunFile, source: str) -> list[Fact]:
    """What the evaluation of the exceptions agent says (lesson 9.6)."""
    card = agent_score(run.results)
    return [
        Fact(
            "exceptions agent",
            f"{card.wrong} wrong, {card.right} right, {card.to_person} to a person, "
            f"{card.missed} missed of {card.cases}",
            source,
            run.model,
        ),
        Fact(
            "agent calls and tokens per case",
            f"{card.calls:.1f} calls, {card.input_tokens:.0f} in, {card.seconds:.0f} s",
            source,
            run.model,
        ),
    ]


def staleness(
    fact: Fact, model: str, today: date, max_age: timedelta = timedelta(days=30)
) -> str | None:
    """Why a fact should not be said without a warning, or None (lesson 12.1 exercise): it was
    measured with another model than the one Docket reads with now, or too long ago."""
    if fact.model not in ("-", model):
        return f"measured with {fact.model}, and Docket now reads with {model}"
    if fact.measured is not None and today - fact.measured > max_age:
        return f"measured {(today - fact.measured).days} days ago"
    return None


def facts_table(facts: Sequence[Fact]) -> str:
    """The facts as the rows of a Markdown table: name, value and where it comes from."""
    rows: list[str] = []
    for fact in facts:
        when = f", {fact.measured}" if fact.measured is not None else ""
        rows.append(f"| {fact.name} | {fact.value} | `{fact.source}` ({fact.model}{when}) |")
    return "\n".join(rows)


def render(template: str, facts: Sequence[Fact], model_lines: int, total_lines: int) -> str:
    """The design document: the template with its facts and its share of code filled in. The
    lines are rounded to hundreds, so the document does not go stale with every commit."""
    model_share = model_lines / total_lines if total_lines else 0.0
    values = {
        "{{facts}}": facts_table(facts),
        "{{total_lines}}": f"{round(total_lines, -2):,}".replace(",", " "),
        "{{model_lines}}": f"{round(model_lines, -2):,}".replace(",", " "),
        "{{model_share}}": f"{model_share:.0%}",
    }
    for placeholder, value in values.items():
        template = template.replace(placeholder, value)
    return template
