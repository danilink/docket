"""Keeps the vectors of the history's incidents in Docket's Postgres (lesson 8.2).

Usage: uv run python scripts/index_incidents.py
"""

import asyncio
from pathlib import Path

import httpx2
import psycopg

from docket.history import History
from docket.incident_index import IncidentIndex
from docket.ollama import OllamaEmbedder
from docket.retrieval import index_incidents
from docket.settings import Settings

FROZEN = Path(__file__).parent.parent / "history" / "history.json"


async def main() -> None:
    settings = Settings()
    history = History.model_validate_json(FROZEN.read_text(encoding="utf-8"))
    async with (
        httpx2.AsyncClient(base_url=settings.model_url, timeout=300) as client,
        await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True) as connection,
    ):
        index = IncidentIndex(connection)
        await index.ensure_schema()
        indexed = await index_incidents(
            history.incidents,
            OllamaEmbedder(client, settings.embedding_model),
            index,
            model=settings.embedding_model,
        )
    if not isinstance(indexed, int):
        raise SystemExit(f"not indexed: {indexed}")
    print(f"{len(history.incidents)} incidents; {indexed} embedded")


if __name__ == "__main__":
    asyncio.run(main())
