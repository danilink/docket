"""Which way a question goes: the incidents or the tools (lesson 8.6).

The person who asks does not know whether their question is a sum or a story, nor should they.
A router decides, and it was measured, not assumed. The model, asked to choose with a schema,
sent almost everything to the figures (10 of 19, then 12 of 19 with a better prompt). The
nearest labelled example, by embeddings, routed 15 of the 17 evaluation questions right, with
examples written apart from them so that the measure is not flattered (lesson 7.5).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, TypeAdapter

from docket.embeddings import Embedder, Vector, cosine
from docket.llm import CallFailure

type Route = Literal["incidents", "figures"]


class RouteExample(BaseModel, frozen=True, extra="forbid"):
    """A question a person routed: an example the router compares with."""

    text: str
    route: Route


def parse_route_examples(text: str) -> tuple[RouteExample, ...]:
    adapter = TypeAdapter(RouteExample)
    return tuple(adapter.validate_json(line) for line in text.splitlines() if line.strip())


@dataclass(frozen=True, slots=True)
class Router:
    """The routing examples with their vectors."""

    examples: tuple[tuple[Vector, Route], ...]


async def build_router(
    examples: Sequence[RouteExample], embedder: Embedder
) -> Router | CallFailure:
    """A router from its examples, embedded in one call."""
    vectors = await embedder.embed([example.text for example in examples])
    if not isinstance(vectors, tuple):
        return vectors
    return Router(
        tuple((vector, example.route) for vector, example in zip(vectors, examples, strict=True))
    )


def route_of(router: Router, question: Vector) -> Route:
    """The route of the example nearest to the question."""
    return max(router.examples, key=lambda example: cosine(question, example[0]))[1]


async def route_question(question: str, router: Router, embedder: Embedder) -> Route | CallFailure:
    vectors = await embedder.embed([question])
    if not isinstance(vectors, tuple):
        return vectors
    return route_of(router, vectors[0])
