"""Retrieving the incidents a question is about, before anything answers it (lesson 8.2).

Each incident's text becomes a vector, kept with its model and digest like the catalog's
(lesson 7.2); a question becomes a vector, and the nearest incidents are what the answer will
be built from. Retrieval is measured against labelled questions: of the relevant incidents, how
many were found (recall), and of those retrieved, how many were relevant (precision).
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, TypeAdapter

from docket.embeddings import Embedder, Vector
from docket.history import Incident
from docket.llm import CallFailure
from docket.matching import text_digest


class IncidentVectors(Protocol):
    """Where the incidents' vectors are kept: with Postgres, `IncidentIndex`."""

    async def save(
        self,
        incidents: Sequence[str],
        vectors: Sequence[Vector],
        *,
        model: str,
        digests: Sequence[str],
    ) -> None: ...

    async def digests(self, *, model: str) -> dict[str, str]: ...

    async def nearest(self, vector: Vector, *, model: str, k: int) -> list[tuple[str, float]]: ...


class HistoryQuestion(BaseModel, frozen=True, extra="forbid"):
    """A question about the history and the incidents a person would want to read for it."""

    text: str
    relevant: tuple[str, ...]


def parse_questions(text: str) -> tuple[HistoryQuestion, ...]:
    adapter = TypeAdapter(HistoryQuestion)
    return tuple(adapter.validate_json(line) for line in text.splitlines() if line.strip())


async def index_incidents(
    incidents: Sequence[Incident], embedder: Embedder, index: IncidentVectors, *, model: str
) -> int | CallFailure:
    """Embeds, in one call, the incidents whose text is new or changed, and keeps them."""
    kept = await index.digests(model=model)
    stale = [item for item in incidents if kept.get(item.id) != text_digest(item.text)]
    if not stale:
        return 0
    vectors = await embedder.embed([item.text for item in stale])
    if not isinstance(vectors, tuple):
        return vectors
    await index.save(
        [item.id for item in stale],
        vectors,
        model=model,
        digests=[text_digest(item.text) for item in stale],
    )
    return len(stale)


async def retrieve(
    question: str, embedder: Embedder, index: IncidentVectors, *, model: str, k: int
) -> list[tuple[str, float]] | CallFailure:
    """The `k` incidents nearest to a question, the closest first."""
    vectors = await embedder.embed([question])
    if not isinstance(vectors, tuple):
        return vectors
    return await index.nearest(vectors[0], model=model, k=k)


@dataclass(frozen=True, slots=True)
class RetrievalQuality:
    """Over the questions that have relevant incidents: how many of those were found, how many
    there were, and how many were retrieved in all."""

    found: int
    relevant: int
    retrieved: int


def retrieval_quality(
    questions: Sequence[HistoryQuestion], retrieved: Sequence[Sequence[str]]
) -> RetrievalQuality:
    """Recall is `found / relevant`, precision `found / retrieved`. A question with nothing
    relevant has no recall to measure, so it does not count here."""
    found = relevant = total = 0
    for question, got in zip(questions, retrieved, strict=True):
        if not question.relevant:
            continue
        found += len(set(question.relevant) & set(got))
        relevant += len(question.relevant)
        total += len(got)
    return RetrievalQuality(found, relevant, total)


STOPWORDS = frozenset(
    {
        "hemos",
        "tenido",
        "problemas",
        "alguna",
        "alguno",
        "algún",
        "llegó",
        "pedido",
        "pedidos",
        "pedimos",
        "mandado",
        "servido",
        "unidades",
        "material",
    }
)
"""Words of five letters or more that say nothing about what to look for (lesson 8.2
exercise). Written looking at the labelled questions, so it fits them; new questions will need
more."""


def keywords(text: str) -> frozenset[str]:
    """The content words of a text, lowercase and in singular by dropping a final "s": words of
    five letters or more that are not in `STOPWORDS`."""
    words = [word for word in re.findall(r"\w+", text.lower()) if len(word) >= 5]
    return frozenset(word.removesuffix("s") for word in words if word not in STOPWORDS)


def keyword_hits(question: str, incidents: Sequence[Incident]) -> list[str]:
    """The incidents whose text contains a keyword of the question: letters, not meaning, like
    the lexical half of lesson 7.4."""
    wanted = keywords(question)
    return [
        incident.id
        for incident in incidents
        if any(word in incident.text.lower() for word in wanted)
    ]


def merge_hits(semantic: Sequence[str], lexical: Sequence[str]) -> list[str]:
    """The incidents found by meaning, then those found by words that meaning missed."""
    return list(dict.fromkeys([*semantic, *lexical]))
