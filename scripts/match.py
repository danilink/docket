"""The catalog articles nearest to a text, from Docket's Postgres (lesson 7.2).

Usage: uv run python scripts/match.py "tuerca M6"
       uv run python scripts/match.py --all      # every labelled query of catalog/queries.jsonl
"""

import argparse
import asyncio
from pathlib import Path

import httpx2
import psycopg

from docket.catalog import parse_queries
from docket.catalog_store import CatalogStore
from docket.matching import match_text
from docket.ollama import OllamaEmbedder
from docket.settings import Settings

CATALOG = Path(__file__).parent.parent / "catalog"


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("text", nargs="?")
    parser.add_argument("--all", action="store_true", help="every labelled query")
    args = parser.parse_args()

    settings = Settings()
    async with (
        httpx2.AsyncClient(base_url=settings.model_url, timeout=300) as client,
        await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True) as connection,
    ):
        embedder = OllamaEmbedder(client, settings.embedding_model)
        store = CatalogStore(connection)
        if not args.all:
            ranked = await match_text(args.text, embedder, store, model=settings.embedding_model)
            if not isinstance(ranked, list):
                raise SystemExit(f"no match: {ranked}")
            for sku, similarity in ranked:
                print(f"{similarity:6.3f}  {sku}")
            return
        queries = parse_queries((CATALOG / "queries.jsonl").read_text(encoding="utf-8"))
        first = 0
        for query in queries:
            ranked = await match_text(query.text, embedder, store, model=settings.embedding_model)
            if not isinstance(ranked, list):
                raise SystemExit(f"no match: {ranked}")
            sku, similarity = ranked[0]
            right = sku == query.sku
            first += right
            print(f"{'ok' if right else 'NO'}  {query.text:>24} -> {sku} ({similarity:.3f})")
        print(f"{first}/{len(queries)} first")


if __name__ == "__main__":
    asyncio.run(main())
