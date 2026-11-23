"""The labelled queries decided by meaning alone and by letters plus meaning (lesson 7.4).

Usage: uv run python scripts/hybrid.py

Both with the adopted rule of lesson 7.3. It prints what each one gets right, wrong and leaves
to a person, and the queries whose decision changes.
"""

import asyncio
from pathlib import Path

import httpx2
import psycopg

from docket.catalog import parse_catalog, parse_queries
from docket.catalog_store import CatalogStore
from docket.documents import Sku
from docket.matching import (
    ADOPTED_RULE,
    Matched,
    Unsure,
    decide_hybrid,
    decide_match,
    match_quality,
    match_text,
)
from docket.ollama import OllamaEmbedder
from docket.settings import Settings

CATALOG = Path(__file__).parent.parent / "catalog"


def shown(decision: Matched | Unsure) -> str:
    match decision:
        case Matched(sku=sku, method=method):
            return f"{sku} ({method})"
        case Unsure():
            return "unsure"


async def main() -> None:
    settings = Settings()
    skus = [item.sku for item in parse_catalog((CATALOG / "items.jsonl").read_text("utf-8"))]
    queries = parse_queries((CATALOG / "queries.jsonl").read_text(encoding="utf-8"))
    rankings: list[list[tuple[Sku, float]]] = []
    async with (
        httpx2.AsyncClient(base_url=settings.model_url, timeout=300) as client,
        await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True) as connection,
    ):
        embedder = OllamaEmbedder(client, settings.embedding_model)
        store = CatalogStore(connection)
        for query in queries:
            ranked = await match_text(
                query.text, embedder, store, model=settings.embedding_model, k=2
            )
            if not isinstance(ranked, list):
                raise SystemExit(f"no match: {ranked}")
            rankings.append(ranked)

    semantic = [decide_match(ranked, ADOPTED_RULE) for ranked in rankings]
    hybrid = [
        decide_hybrid(query.text, ranked, skus, ADOPTED_RULE)
        for query, ranked in zip(queries, rankings, strict=True)
    ]
    answers = [query.sku for query in queries]
    for name, decisions in (("meaning", semantic), ("letters + meaning", hybrid)):
        quality = match_quality(list(zip(decisions, answers, strict=True)))
        print(f"{name:>17}: {quality.right} right, {quality.wrong} wrong, {quality.unsure} unsure")
    print()
    for query, before, after in zip(queries, semantic, hybrid, strict=True):
        if before != after:
            print(f"{query.text:>12}: {shown(before)} -> {shown(after)}")


if __name__ == "__main__":
    asyncio.run(main())
