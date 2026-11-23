"""Which text of each article finds it best: the SKU, the description or both (lesson 7.2).

Usage: uv run python scripts/catalog_texts.py

It embeds the catalog three ways, in memory, and counts how many labelled queries get their
article first.
"""

import asyncio
from collections.abc import Callable
from pathlib import Path

import httpx2

from docket.catalog import CatalogItem, embedding_text, parse_catalog, parse_queries
from docket.embeddings import Vector, nearest
from docket.ollama import OllamaEmbedder
from docket.settings import Settings

CATALOG = Path(__file__).parent.parent / "catalog"

WAYS: dict[str, Callable[[CatalogItem], str]] = {
    "sku": lambda item: item.sku,
    "description": lambda item: item.description,
    "sku: description": embedding_text,
}


async def main() -> None:
    items = parse_catalog((CATALOG / "items.jsonl").read_text(encoding="utf-8"))
    queries = parse_queries((CATALOG / "queries.jsonl").read_text(encoding="utf-8"))
    settings = Settings()
    async with httpx2.AsyncClient(base_url=settings.model_url, timeout=300) as client:
        embedder = OllamaEmbedder(client, settings.embedding_model)
        asked = await embedder.embed([query.text for query in queries])
        if not isinstance(asked, tuple):
            raise SystemExit(f"no embeddings: {asked}")
        for name, way in WAYS.items():
            vectors = await embedder.embed([way(item) for item in items])
            if not isinstance(vectors, tuple):
                raise SystemExit(f"no embeddings: {vectors}")
            candidates: dict[str, Vector] = {
                item.sku: vector for item, vector in zip(items, vectors, strict=True)
            }
            firsts = [nearest(vector, candidates, k=1)[0][0] for vector in asked]
            misses = [
                f"{query.text} -> {found}"
                for query, found in zip(queries, firsts, strict=True)
                if found != query.sku
            ]
            first = len(queries) - len(misses)
            print(f"{name:>17}: {first}/{len(queries)} first; wrong: {', '.join(misses)}")


if __name__ == "__main__":
    asyncio.run(main())
