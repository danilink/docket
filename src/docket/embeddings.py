"""Embeddings: texts as vectors, close when the texts are about the same thing (lesson 7.1).

An embedding model turns a text into a vector of a fixed length (768 numbers with the course's
model). Two texts that mean similar things get vectors that point in similar directions, and
the cosine of the angle between them says how much: 1 is the same direction, 0 nothing in
common. It measures what a text is about, not what it is: "tuerca M6" lands closer to
"tornillo M6" than to "nut-m6", because "M6" weighs more than the kind of part.

This module is pure: the vectors come from an `Embedder`, which does the input and output.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Protocol

from docket.llm import CallFailure

type Vector = tuple[float, ...]


class Embedder(Protocol):
    """Something that turns texts into vectors: with Ollama, an embedding model."""

    async def embed(self, texts: Sequence[str]) -> tuple[Vector, ...] | CallFailure: ...


def cosine(first: Vector, second: Vector) -> float:
    """The cosine of the angle between two vectors: 1 the same direction, 0 orthogonal, -1
    opposite. A zero vector has no direction, and is similar to nothing."""
    norms = math.hypot(*first) * math.hypot(*second)
    if norms == 0:
        return 0.0
    return sum(one * other for one, other in zip(first, second, strict=True)) / norms


def nearest(query: Vector, candidates: Mapping[str, Vector], k: int = 3) -> list[tuple[str, float]]:
    """The `k` candidates most similar to the query, with their similarity, the closest first."""
    ranked = sorted(
        ((name, cosine(query, vector)) for name, vector in candidates.items()),
        key=lambda pair: pair[1],
        reverse=True,
    )
    return ranked[:k]


def margin(ranked: Sequence[tuple[str, float]]) -> float | None:
    """How far ahead of the second the first candidate is (lesson 7.1 exercise): a first place
    by a hair says little. None with fewer than two candidates."""
    if len(ranked) < 2:
        return None
    return ranked[0][1] - ranked[1][1]
