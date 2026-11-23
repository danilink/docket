"""Keeps the vectors of the catalog in Docket's Postgres (lesson 7.2).

Usage: docker compose -f infra/docker-compose.yml up -d --wait
       uv run python scripts/index_catalog.py
"""

import asyncio
from pathlib import Path

import httpx2
import psycopg

from docket.catalog import parse_catalog
from docket.catalog_store import CatalogStore
from docket.matching import index_catalog
from docket.ollama import OllamaEmbedder
from docket.settings import Settings

CATALOG = Path(__file__).parent.parent / "catalog"


async def main() -> None:
    settings = Settings()
    items = parse_catalog((CATALOG / "items.jsonl").read_text(encoding="utf-8"))
    async with (
        httpx2.AsyncClient(base_url=settings.model_url, timeout=300) as client,
        await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True) as connection,
    ):
        store = CatalogStore(connection)
        await store.ensure_schema()
        indexed = await index_catalog(
            items,
            OllamaEmbedder(client, settings.embedding_model),
            store,
            model=settings.embedding_model,
        )
    if not isinstance(indexed, int):
        raise SystemExit(f"not indexed: {indexed}")
    print(
        f"{len(items)} articles; {indexed} embedded with {settings.embedding_model}, "
        f"{len(items) - indexed} unchanged"
    )


if __name__ == "__main__":
    asyncio.run(main())
