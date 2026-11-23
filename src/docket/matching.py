"""Matching a text from a delivery note with the articles of the catalog (lesson 7.2).

Indexing turns the text of every article into a vector and keeps it; matching turns the text
of a line into a vector and asks for the nearest ones. Both depend on two protocols, so the
model and the database stay at the edge: an `Embedder` and a `VectorStore`.
"""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from docket.batch import Reading
from docket.catalog import CatalogItem, embedding_text
from docket.documents import DeliveryNote, Line, Sku
from docket.embeddings import Embedder, Vector
from docket.lexical import (
    decide_lexical,
    distance,
    lexical_ranking,
    looks_like_sku,
    normalize,
)
from docket.llm import CallFailure, Rejected, Unavailable
from docket.metrics import Proportion, wilson


class VectorStore(Protocol):
    """Where the catalog's vectors are kept: with Postgres, `CatalogStore`."""

    async def save(
        self,
        items: Sequence[CatalogItem],
        vectors: Sequence[Vector],
        *,
        model: str,
        digests: Sequence[str],
    ) -> None: ...

    async def nearest(self, vector: Vector, *, model: str, k: int) -> list[tuple[Sku, float]]: ...

    async def digests(self, *, model: str) -> dict[Sku, str]: ...


def text_digest(text: str) -> str:
    """A digest of the text an article's vector was made from: when it changes, so must the
    vector."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


async def index_catalog(
    items: Sequence[CatalogItem], embedder: Embedder, store: VectorStore, *, model: str
) -> int | CallFailure:
    """Embeds, in one call, the articles whose vector no longer holds, keeps them, and says how
    many there were; the failure of the call, if any, and nothing is kept.

    A vector stops holding when the text it was made from changes, or when it was made by
    another model (lesson 7.2 exercise): the store keeps the digest of each text, by model.
    """
    kept = await store.digests(model=model)
    texts = {item.sku: embedding_text(item) for item in items}
    stale = [item for item in items if kept.get(item.sku) != text_digest(texts[item.sku])]
    if not stale:
        return 0
    vectors = await embedder.embed([texts[item.sku] for item in stale])
    if not isinstance(vectors, tuple):
        return vectors
    digests = [text_digest(texts[item.sku]) for item in stale]
    await store.save(stale, vectors, model=model, digests=digests)
    return len(stale)


async def match_text(
    text: str, embedder: Embedder, store: VectorStore, *, model: str, k: int = 3
) -> list[tuple[Sku, float]] | CallFailure:
    """The `k` articles nearest to a text, the closest first, with their similarity."""
    vectors = await embedder.embed([text])
    if not isinstance(vectors, tuple):
        return vectors
    return await store.nearest(vectors[0], model=model, k=k)


@dataclass(frozen=True, slots=True)
class Matched:
    """A text matched with one article, trusted enough to use without a person."""

    sku: Sku
    similarity: float
    """The cosine of the embeddings; for a lexical match, 1 minus the letter distance."""
    method: Literal["semantic", "lexical"] = "semantic"


@dataclass(frozen=True, slots=True)
class Unsure:
    """A text the matcher will not decide on: the candidates go to a person."""

    candidates: tuple[tuple[Sku, float], ...]


@dataclass(frozen=True, slots=True)
class MatchRule:
    """When a first place is trusted (lesson 7.3): how similar it must be, and how far ahead of
    the second. The similarity alone does not separate right from wrong; the margin does."""

    min_similarity: float = 0.0
    min_margin: float = 0.0


def decide_match(ranked: Sequence[tuple[Sku, float]], rule: MatchRule) -> Matched | Unsure:
    """A match if the first candidate is similar enough and far enough ahead of the second;
    unsure otherwise. A lone candidate has no margin to show, so it is never trusted."""
    if len(ranked) < 2:
        return Unsure(tuple(ranked))
    (sku, similarity), (_, second) = ranked[0], ranked[1]
    if similarity < rule.min_similarity or similarity - second < rule.min_margin:
        return Unsure(tuple(ranked))
    return Matched(sku, similarity)


def decide_hybrid(
    text: str, ranked: Sequence[tuple[Sku, float]], skus: Sequence[Sku], rule: MatchRule
) -> Matched | Unsure:
    """Letters first for what looks like a SKU, meaning for the rest (lesson 7.4).

    A text with the shape of a SKU once normalized ("WASHER 8" is "washer-8") that is clearly
    close to one of the catalog, counting the letters the reader confuses, is that SKU.
    Anything else, descriptions and SKUs with no clear neighbour, is decided by the embeddings
    with the rule of lesson 7.3.
    """
    written = normalize(text)
    if looks_like_sku(written):
        sku = decide_lexical(lexical_ranking(written, skus))
        if sku is not None:
            return Matched(sku, 1.0 - distance(written, sku), method="lexical")
    return decide_match(ranked, rule)


@dataclass(frozen=True, slots=True)
class MatchQuality:
    """What a rule did with labelled queries: matches right, matches wrong, sent to a person."""

    right: int
    wrong: int
    unsure: int


def match_quality(decided: Sequence[tuple[Matched | Unsure, Sku | None]]) -> MatchQuality:
    """Counts the decisions against the right answers. A match of a text that is not in the
    catalog is wrong: the right answer was to say it is not known."""
    right = wrong = unsure = 0
    for decision, answer in decided:
        match decision:
            case Matched(sku=sku):
                right += sku == answer
                wrong += sku != answer
            case Unsure():
                unsure += 1
    return MatchQuality(right, wrong, unsure)


@dataclass(frozen=True, slots=True)
class MatchEvaluation:
    """What the matcher did with labelled queries, and how little the wrong matches can say:
    none in a few queries is an upper bound, not a zero (lesson 5.2)."""

    quality: MatchQuality
    wrong: Proportion


def evaluate_matching(decided: Sequence[tuple[Matched | Unsure, Sku | None]]) -> MatchEvaluation:
    """The decisions counted against the answers, with the Wilson interval of the wrong ones."""
    quality = match_quality(decided)
    return MatchEvaluation(quality, wilson(quality.wrong, len(decided)))


def best_rule(measured: Sequence[tuple[MatchRule, MatchQuality]]) -> MatchRule | None:
    """Among the rules that let no wrong match through, the one with most right matches; on a
    tie, the least demanding, which fits the few labelled queries least (lesson 7.3 exercise).
    None if every rule lets a wrong match through."""
    safe = [(rule, quality) for rule, quality in measured if quality.wrong == 0]
    if not safe:
        return None
    return max(
        safe,
        key=lambda pair: (pair[1].right, -pair[0].min_margin, -pair[0].min_similarity),
    )[0]


ADOPTED_RULE = MatchRule(min_margin=0.04)
"""The rule measured in lesson 7.3: 9 of 14 catalog texts matched, no wrong match, the five
texts out of the catalog sent to a person. Measured on 19 queries; lesson 7.5 checks it on more."""


def recall_at_k(
    rankings: Sequence[Sequence[tuple[Sku, float]]], answers: Sequence[Sku | None], k: int
) -> Proportion:
    """How often the right article is among the first `k` candidates (lesson 7.5 exercise): what
    a person who resolves a doubt is shown. Queries with no article in the catalog do not count."""
    found = total = 0
    for ranked, answer in zip(rankings, answers, strict=True):
        if answer is None:
            continue
        total += 1
        found += answer in [sku for sku, _ in ranked[:k]]
    return wilson(found, total)


class SkuMatcher(Protocol):
    """What resolves the SKUs of a reading against the catalog (lesson 7.6)."""

    def knows(self, sku: Sku) -> bool: ...

    async def match(self, text: str) -> Matched | Unsure | CallFailure: ...


@dataclass(frozen=True, slots=True)
class CatalogMatcher:
    """The hybrid matcher on the catalog kept in a vector store, with the adopted rule."""

    embedder: Embedder
    store: VectorStore
    skus: frozenset[Sku]
    model: str
    rule: MatchRule = ADOPTED_RULE

    def knows(self, sku: Sku) -> bool:
        return sku in self.skus

    async def match(self, text: str) -> Matched | Unsure | CallFailure:
        ranked = await match_text(text, self.embedder, self.store, model=self.model, k=3)
        if not isinstance(ranked, list):
            return ranked
        return decide_hybrid(text, ranked, sorted(self.skus), self.rule)


async def resolve_skus(
    reading: Reading, matcher: SkuMatcher | None
) -> tuple[Reading, tuple[str, ...]]:
    """The reading with each SKU outside the catalog matched to its article when the matcher is
    sure, and the reasons a person must look at it (lesson 7.6): every correction, and every SKU
    that stays unknown. A correction is a reason too: a reader that got a SKU wrong may have got
    the rest wrong, like the reference, and before the matcher the unknown SKU was what sent
    such a reading to a person. Lines that become the same SKU add up, as two lots of one article
    do; a line with no units does not count, and is not matched."""
    if matcher is None or not isinstance(reading, DeliveryNote):
        return reading, ()
    units: dict[Sku, int] = {}
    reasons: list[str] = []
    for line in reading.lines:
        sku = line.sku
        if line.quantity > 0 and not matcher.knows(sku):
            decision = await matcher.match(sku)
            match decision:
                case Matched(sku=matched, method=method):
                    reasons.append(f"SKU corrected: {sku} -> {matched} ({method})")
                    sku = matched
                case Unsure(candidates=candidates):
                    names = ", ".join(candidate for candidate, _ in candidates)
                    reasons.append(f"unknown SKU {sku}; candidates: {names}")
                case Unavailable(reason=reason) | Rejected(reason=reason):
                    reasons.append(f"unknown SKU {sku}; matcher failed: {reason}")
        units[sku] = units.get(sku, 0) + line.quantity
    lines = tuple(Line(sku=sku, quantity=quantity) for sku, quantity in units.items())
    return reading.model_copy(update={"lines": lines}), tuple(reasons)
