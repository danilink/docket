"""The catalog's vectors in Postgres with pgvector (lesson 7.2).

Each article is kept with the vector of its text, the model that made it and a digest of the
text: a vector is only comparable with vectors of the same model, and only valid while its text
is the same. `<=>` is pgvector's cosine distance, 1 minus the cosine of lesson 7.1, so the
nearest articles are those with the smallest distance. The vectors travel as pgvector's text
literal, cast with `::vector`: no adapter library needed.
"""

from collections.abc import Sequence

import psycopg
from psycopg.rows import TupleRow

from docket.catalog import CatalogItem
from docket.documents import Sku
from docket.embeddings import Vector

DIMENSIONS = 768
"""The length of the course's embedding model's vectors. `SCHEMA` writes it out instead of
formatting it in: psycopg only takes a query written in the code, a `LiteralString` (PEP 675),
so that no value can slip into the SQL. A test keeps the two the same."""

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS catalog_items (
    sku text NOT NULL,
    model text NOT NULL,
    description text NOT NULL,
    text_digest text NOT NULL,
    embedding vector(768) NOT NULL,
    PRIMARY KEY (sku, model)
);
"""


def to_literal(vector: Vector) -> str:
    """A vector as pgvector's text literal: "[0.5,-1.0]"."""
    return "[" + ",".join(repr(value) for value in vector) + "]"


class CatalogStore:
    """The catalog's vectors, in one Postgres connection."""

    def __init__(self, connection: psycopg.AsyncConnection[TupleRow]) -> None:
        self.connection = connection

    async def ensure_schema(self) -> None:
        await self.connection.execute(SCHEMA)

    async def save(
        self,
        items: Sequence[CatalogItem],
        vectors: Sequence[Vector],
        *,
        model: str,
        digests: Sequence[str],
    ) -> None:
        """Keeps each article with its vector, replacing what there was for the same model."""
        async with self.connection.cursor() as cursor:
            await cursor.executemany(
                """
                INSERT INTO catalog_items (sku, model, description, text_digest, embedding)
                VALUES (%s, %s, %s, %s, %s::vector)
                ON CONFLICT (sku, model) DO UPDATE SET
                    description = EXCLUDED.description,
                    text_digest = EXCLUDED.text_digest,
                    embedding = EXCLUDED.embedding
                """,
                [
                    (item.sku, model, item.description, digest, to_literal(vector))
                    for item, vector, digest in zip(items, vectors, digests, strict=True)
                ],
            )

    async def digests(self, *, model: str) -> dict[Sku, str]:
        """The digest of the text each article's vector was made from, for one model."""
        cursor = await self.connection.execute(
            "SELECT sku, text_digest FROM catalog_items WHERE model = %s", (model,)
        )
        return {Sku(str(sku)): str(digest) for sku, digest in await cursor.fetchall()}

    async def nearest(self, vector: Vector, *, model: str, k: int) -> list[tuple[Sku, float]]:
        """The `k` articles nearest to the vector, among those of the same model, with their
        cosine similarity, the closest first."""
        literal = to_literal(vector)
        cursor = await self.connection.execute(
            """
            SELECT sku, 1 - (embedding <=> %s::vector)
            FROM catalog_items
            WHERE model = %s
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (literal, model, literal, k),
        )
        return [(Sku(str(sku)), float(similarity)) for sku, similarity in await cursor.fetchall()]
