"""The vectors of the history's incidents, in Docket's Postgres (lesson 8.2).

The same shape as the catalog's vectors (lesson 7.2): each vector with the model that made it
and a digest of its text, so that it is only compared with vectors of its model and made again
when its text changes.
"""

from collections.abc import Sequence

import psycopg
from psycopg.rows import TupleRow

from docket.catalog_store import to_literal
from docket.embeddings import Vector

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS incident_vectors (
    incident_id text NOT NULL,
    model text NOT NULL,
    text_digest text NOT NULL,
    embedding vector(768) NOT NULL,
    PRIMARY KEY (incident_id, model)
);
"""


class IncidentIndex:
    """The incidents' vectors, in one Postgres connection."""

    def __init__(self, connection: psycopg.AsyncConnection[TupleRow]) -> None:
        self.connection = connection

    async def ensure_schema(self) -> None:
        await self.connection.execute(SCHEMA)

    async def save(
        self,
        incidents: Sequence[str],
        vectors: Sequence[Vector],
        *,
        model: str,
        digests: Sequence[str],
    ) -> None:
        async with self.connection.cursor() as cursor:
            await cursor.executemany(
                """
                INSERT INTO incident_vectors (incident_id, model, text_digest, embedding)
                VALUES (%s, %s, %s, %s::vector)
                ON CONFLICT (incident_id, model) DO UPDATE SET
                    text_digest = EXCLUDED.text_digest,
                    embedding = EXCLUDED.embedding
                """,
                [
                    (incident, model, digest, to_literal(vector))
                    for incident, vector, digest in zip(incidents, vectors, digests, strict=True)
                ],
            )

    async def digests(self, *, model: str) -> dict[str, str]:
        cursor = await self.connection.execute(
            "SELECT incident_id, text_digest FROM incident_vectors WHERE model = %s", (model,)
        )
        return {str(incident): str(digest) for incident, digest in await cursor.fetchall()}

    async def nearest(self, vector: Vector, *, model: str, k: int) -> list[tuple[str, float]]:
        """The `k` incidents nearest to a vector, with their cosine similarity."""
        literal = to_literal(vector)
        cursor = await self.connection.execute(
            """
            SELECT incident_id, 1 - (embedding <=> %s::vector)
            FROM incident_vectors
            WHERE model = %s
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (literal, model, literal, k),
        )
        return [
            (str(incident), float(similarity)) for incident, similarity in await cursor.fetchall()
        ]
