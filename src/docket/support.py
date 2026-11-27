"""A support assistant over a product's documentation: the one-day prototype behind a design
(lesson 12.6).

The design of chapter 12's milestone is another system, an assistant that answers support
questions from the documentation of a product. Before defending it on a whiteboard, its numbers
are measured on a small real case: the product is Docket, and its documentation is the one in
this repository. This module cuts the documents into pieces, labels questions with the pieces
that answer them, and measures what retrieval finds, the same way lessons 7.5 and 8.2 measured
the catalog and the history.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel

HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass(frozen=True, slots=True)
class Chunk:
    source: str
    heading: str
    text: str

    @property
    def section(self) -> str:
        """`source#heading`: how questions name the sections that answer them."""
        return f"{self.source}#{self.heading}"


def chunk_markdown(text: str, source: str, max_words: int = 150) -> list[Chunk]:
    """The document cut at every heading, and each section in pieces of at most `max_words`
    words, by paragraphs. A `#` inside a code block is not a heading: it is a comment."""
    sections: list[tuple[str, list[str]]] = [("", [])]
    fenced = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            fenced = not fenced
        found = None if fenced else HEADING.match(line)
        if found is not None:
            sections.append((found.group(2).strip(), []))
        else:
            sections[-1][1].append(line)
    chunks: list[Chunk] = []
    for heading, lines in sections:
        pieces: list[str] = []
        words = 0
        for paragraph in "\n".join(lines).split("\n\n"):
            count = len(paragraph.split())
            if pieces and words + count > max_words:
                chunks.append(Chunk(source, heading, "\n\n".join(pieces).strip()))
                pieces, words = [], 0
            if paragraph.strip():
                pieces.append(paragraph.strip())
                words += count
        if pieces:
            chunks.append(Chunk(source, heading, "\n\n".join(pieces).strip()))
    return chunks


class SupportQuestion(BaseModel, frozen=True, extra="forbid"):
    """A question with the sections that answer it; none if the documentation does not."""

    question: str
    sections: tuple[str, ...]

    @property
    def answerable(self) -> bool:
        return bool(self.sections)


def parse_support_questions(text: str) -> tuple[SupportQuestion, ...]:
    return tuple(
        SupportQuestion.model_validate_json(line) for line in text.splitlines() if line.strip()
    )


@dataclass(frozen=True, slots=True)
class Retrieved:
    question: SupportQuestion
    ranked: tuple[tuple[str, float], ...]
    """The sections of the closest pieces, with their similarity, the closest first."""

    @property
    def hit(self) -> bool:
        """Whether a piece of a section that answers the question came back."""
        return any(section in self.question.sections for section, _ in self.ranked)

    @property
    def best(self) -> float:
        return self.ranked[0][1] if self.ranked else 0.0


@dataclass(frozen=True, slots=True)
class SupportQuality:
    answerable: int
    found: int
    """Answerable questions with a piece of an answering section among the first k."""
    best_answerable: tuple[float, ...]
    best_unanswerable: tuple[float, ...]


def support_quality(results: Sequence[Retrieved]) -> SupportQuality:
    answerable = [result for result in results if result.question.answerable]
    return SupportQuality(
        answerable=len(answerable),
        found=sum(1 for result in answerable if result.hit),
        best_answerable=tuple(sorted(result.best for result in answerable)),
        best_unanswerable=tuple(
            sorted(result.best for result in results if not result.question.answerable)
        ),
    )


REFUSAL = re.compile(
    r"(?i)\bno (tengo|dispongo de|encuentro) (esa |ninguna )?informaci[oó]n|\bno lo s[eé]\b"
)
"""How the answering model says that the documentation does not answer the question."""


def is_refusal(answer: str) -> bool:
    return REFUSAL.search(answer) is not None


class SpikeAnswer(BaseModel, frozen=True, extra="forbid"):
    question: str
    answerable: bool
    hit: bool
    ranked: tuple[tuple[str, float], ...]
    answer: str
    input_tokens: int
    output_tokens: int
    seconds: float


class Spike(BaseModel, frozen=True, extra="forbid"):
    """What the prototype measured, as support/spike.json keeps it."""

    chunks: int
    documents: int
    words: int
    k: int
    embedding_model: str
    model: str
    answers: tuple[SpikeAnswer, ...]


@dataclass(frozen=True, slots=True)
class SpikeSummary:
    answerable: int
    found: int
    unanswerable: int
    refused_right: int
    """Questions the documentation does not answer, and the model said so."""
    false_refusals: int
    """Answerable questions whose answering piece came back, and the model said it did not know."""
    median_input: int
    median_output: int
    median_seconds: float
    mean_input: float
    mean_output: float


def median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def summarize_spike(spike: Spike) -> SpikeSummary:
    answers = spike.answers
    answerable = [answer for answer in answers if answer.answerable]
    unanswerable = [answer for answer in answers if not answer.answerable]
    return SpikeSummary(
        answerable=len(answerable),
        found=sum(1 for answer in answerable if answer.hit),
        unanswerable=len(unanswerable),
        refused_right=sum(1 for answer in unanswerable if is_refusal(answer.answer)),
        false_refusals=sum(1 for answer in answerable if answer.hit and is_refusal(answer.answer)),
        median_input=round(median([answer.input_tokens for answer in answers])),
        median_output=round(median([answer.output_tokens for answer in answers])),
        median_seconds=median([answer.seconds for answer in answers]),
        mean_input=sum(answer.input_tokens for answer in answers) / len(answers),
        mean_output=sum(answer.output_tokens for answer in answers) / len(answers),
    )


def render_support(template: str, spike: Spike, costs: str) -> str:
    """The design of the support assistant: its template with the prototype's numbers."""
    summary = summarize_spike(spike)
    values = {
        "{{documents}}": str(spike.documents),
        "{{words}}": f"{spike.words:,}".replace(",", " "),
        "{{chunks}}": str(spike.chunks),
        "{{questions}}": str(len(spike.answers)),
        "{{unanswerable}}": str(summary.unanswerable),
        "{{answerable}}": str(summary.answerable),
        "{{embedding_model}}": spike.embedding_model,
        "{{model}}": spike.model,
        "{{k}}": str(spike.k),
        "{{found}}": str(summary.found),
        "{{refused_right}}": str(summary.refused_right),
        "{{false_refusals}}": str(summary.false_refusals),
        "{{median_input}}": str(summary.median_input),
        "{{median_output}}": str(summary.median_output),
        "{{median_seconds}}": f"{summary.median_seconds:.1f}".replace(".", ","),
        "{{costs}}": costs,
        "{{citation_problems}}": str(
            sum(1 for answer in spike.answers if citation_problems(answer.answer, answer.ranked))
        ),
        "{{truncated}}": str(sum(1 for answer in spike.answers if answer.output_tokens >= 300)),
    }
    for placeholder, value in values.items():
        template = template.replace(placeholder, value)
    return template


CITATION = re.compile(r"\[`?([^\[\]`]+?#[^\[\]`]+?)`?\]")
"""A section cited as [source#heading], as the answering prompt asks."""


def citation_problems(answer: str, ranked: Sequence[tuple[str, float]]) -> tuple[str, ...]:
    """What code can tell about an answer's citations (lesson 12.6 exercise): an answer that is
    not a refusal must cite a section, and only sections it was given. It cannot tell whether
    the answer says what the section says: that takes a person."""
    if is_refusal(answer):
        return ()
    given = {section for section, _ in ranked}
    cited = CITATION.findall(answer)
    if not cited:
        return ("no section cited",)
    return tuple(
        f"cites {section}, which it was not given" for section in cited if section not in given
    )
