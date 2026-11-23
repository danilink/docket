"""Matching a text from a delivery note with the articles of the catalog (lesson 7.2).

Indexing turns the text of every article into a vector and keeps it; matching turns the text
of a line into a vector and asks for the nearest ones. Both depend on two protocols, so the
model and the database stay at the edge: an `Embedder` and a `VectorStore`.
"""

import hashlib
from collections.abc import Sequence
from typing import Protocol

from docket.catalog import CatalogItem, embedding_text
from docket.documents import Sku
from docket.embeddings import Embedder, Vector
from docket.llm import CallFailure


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
