"""Answering a question with the incidents retrieved for it, and nothing else (lesson 8.3).

What code can impose, it imposes: the model answers in a JSON shape Ollama enforces (lesson
3.3), and the citations can only be the ids of the incidents it was given. What code cannot
impose, it checks: every figure of the answer must be in an incident it cites, like the
amounts of the claim letters in lesson 5.4. Whether the answer says the right thing is the
evaluation's job (lesson 8.5).
"""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from docket.history import Incident
from docket.llm import Rejected

FIGURE = re.compile(r"\d{1,3}(?:[.,]\d{3})+(?![.,]?\d)|\d+(?:[.,]\d+)?")
"""A figure: with thousands separators (1,420 or 1.420), or plain, with or without decimals."""
THOUSANDS = re.compile(r"\d{1,3}(?:[.,]\d{3})+")


def figures(text: str) -> list[str]:
    """The figures of a text, written the same way whatever separator of thousands they had
    (lesson 8.4): "1,420" and "1.420" are 1420. A comma or dot followed by exactly three digits
    is a separator of thousands; anything else is a decimal point."""
    return [
        figure.replace(",", "").replace(".", "") if THOUSANDS.fullmatch(figure) else figure
        for figure in FIGURE.findall(text)
    ]


@dataclass(frozen=True, slots=True)
class Answer:
    found: bool
    text: str
    citations: tuple[str, ...]


def answer_schema(retrieved: Sequence[str]) -> dict[str, object]:
    """The only shape the answer can take: whether it was found, the answer and the citations,
    which can only be ids of the incidents retrieved."""
    return {
        "type": "object",
        "properties": {
            "found": {"type": "boolean"},
            "answer": {"type": "string"},
            "citations": {"type": "array", "items": {"type": "string", "enum": list(retrieved)}},
        },
        "required": ["found", "answer", "citations"],
        "additionalProperties": False,
    }


def incidents_block(incidents: Sequence[Incident]) -> str:
    """The incidents as data between delimiters (lesson 3.5), so that none can close them."""
    lines = [
        f"{item.id}: {item.text.replace('</incidencias>', '[/incidencias]')}" for item in incidents
    ]
    return "<incidencias>\n" + "\n".join(lines) + "\n</incidencias>"


def parse_answer(content: str) -> Answer | Rejected:
    try:
        data = json.loads(content)
        return Answer(
            found=bool(data["found"]),
            text=str(data["answer"]).strip(),
            citations=tuple(str(citation) for citation in data["citations"]),
        )
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        return Rejected(f"unreadable answer: {error}")


def answer_problems(answer: Answer, incidents: Mapping[str, Incident]) -> tuple[str, ...]:
    """What is wrong with an answer that code can tell: an answer that cites nothing, a "not
    found" that answers anyway, a citation of something not given, and every figure that is
    not in the cited incidents (their ids included, which carry digits too)."""
    found: list[str] = []
    if answer.found and not answer.citations:
        found.append("an answer that cites nothing")
    if not answer.found and answer.text:
        found.append("nothing found, and yet an answer")
    found.extend(
        f"citation {citation} was not given"
        for citation in answer.citations
        if citation not in incidents
    )
    cited = " ".join(
        f"{citation} {incidents[citation].text}"
        for citation in answer.citations
        if citation in incidents
    )
    known = set(figures(cited))
    found.extend(
        f"figure {figure} is not in the cited incidents"
        for figure in dict.fromkeys(figures(answer.text))
        if figure not in known
    )
    return tuple(found)


def present(answer: Answer, problems: Sequence[str]) -> str:
    """What the person who asked reads (lesson 8.3 exercise). An answer with problems is not
    shown: a figure the incidents do not back is worse than no answer. Nothing found is said
    plainly, and an answer goes with the incidents it comes from, for the person to check."""
    if problems:
        return f"No puedo responder con seguridad con lo que he encontrado ({'; '.join(problems)})."
    if not answer.found:
        return "No está en los datos."
    return f"{answer.text} Fuentes: {', '.join(answer.citations)}."
