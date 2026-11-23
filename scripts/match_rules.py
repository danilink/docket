"""How each rule of trust does with the labelled queries (lesson 7.3).

Usage: uv run python scripts/match_rules.py

It matches every query of catalog/queries.jsonl once, then decides with a grid of rules: a
minimum similarity and a minimum margin over the second candidate. For each rule, the matches
right, the matches wrong (a text out of the catalog matched counts as wrong) and those sent to
a person.
"""

import asyncio
from pathlib import Path

import httpx2
import psycopg

from docket.catalog import parse_queries
from docket.catalog_store import CatalogStore
from docket.documents import Sku
from docket.matching import (
    MatchQuality,
    MatchRule,
    best_rule,
    decide_match,
    match_quality,
    match_text,
)
from docket.ollama import OllamaEmbedder
from docket.settings import Settings

CATALOG = Path(__file__).parent.parent / "catalog"
SIMILARITIES = (0.0, 0.6, 0.7, 0.8, 0.85)
MARGINS = (0.0, 0.01, 0.02, 0.03, 0.04, 0.05)


async def main() -> None:
    settings = Settings()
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

    print(f"{len(queries)} queries, {sum(q.sku is None for q in queries)} not in the catalog")
    print(f"{'similarity':>10} {'margin':>6}  {'right':>5} {'wrong':>5} {'unsure':>6}")
    measured: list[tuple[MatchRule, MatchQuality]] = []
    for similarity in SIMILARITIES:
        for margin in MARGINS:
            rule = MatchRule(min_similarity=similarity, min_margin=margin)
            quality = match_quality(
                [
                    (decide_match(ranked, rule), query.sku)
                    for ranked, query in zip(rankings, queries, strict=True)
                ]
            )
            measured.append((rule, quality))
            print(
                f"{similarity:>10.2f} {margin:>6.2f}  "
                f"{quality.right:>5} {quality.wrong:>5} {quality.unsure:>6}"
            )
    best = best_rule(measured)
    if best is None:
        print("no rule lets no wrong match through")
    else:
        print(f"best: similarity {best.min_similarity:.2f}, margin {best.min_margin:.2f}")


if __name__ == "__main__":
    asyncio.run(main())
