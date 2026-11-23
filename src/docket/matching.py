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


def text_digest(text: str) -> str:
    """A digest of the text an article's vector was made from: when it changes, so must the
    vector."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


async def index_catalog(
    items: Sequence[CatalogItem], embedder: Embedder, store: VectorStore, *, model: str
) -> CallFailure | None:
    """Embeds the text of every article in one call and keeps the vectors; the failure of the
    call, if any, and nothing is kept."""
    texts = [embedding_text(item) for item in items]
    vectors = await embedder.embed(texts)
    if not isinstance(vectors, tuple):
        return vectors
    await store.save(items, vectors, model=model, digests=[text_digest(text) for text in texts])
    return None


async def match_text(
    text: str, embedder: Embedder, store: VectorStore, *, model: str, k: int = 3
) -> list[tuple[Sku, float]] | CallFailure:
    """The `k` articles nearest to a text, the closest first, with their similarity."""
    vectors = await embedder.embed([text])
    if not isinstance(vectors, tuple):
        return vectors
    return await store.nearest(vectors[0], model=model, k=k)
