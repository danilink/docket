"""The matcher on the queries it was tuned with and on the held-out ones (lesson 7.5).

Usage: uv run python scripts/evaluate_matching.py

Both sets go through the hybrid matcher with the adopted rule. For each, the matches right and
wrong, those left to a person, and the Wilson interval of the wrong ones; then every held-out
query with its decision.
"""

import asyncio
from collections.abc import Sequence
from pathlib import Path

import httpx2
import psycopg

from docket.catalog import CatalogQuery, parse_catalog, parse_queries
from docket.catalog_store import CatalogStore
from docket.documents import Sku
from docket.embeddings import Embedder
from docket.matching import (
    ADOPTED_RULE,
    Matched,
    Unsure,
    VectorStore,
    decide_hybrid,
    evaluate_matching,
    match_text,
)
from docket.ollama import OllamaEmbedder
from docket.settings import Settings

CATALOG = Path(__file__).parent.parent / "catalog"


async def decide_all(
    queries: Sequence[CatalogQuery],
    skus: Sequence[Sku],
    embedder: Embedder,
    store: VectorStore,
    model: str,
) -> list[Matched | Unsure]:
    decisions: list[Matched | Unsure] = []
    for query in queries:
        ranked = await match_text(query.text, embedder, store, model=model, k=3)
        if not isinstance(ranked, list):
            raise SystemExit(f"no match: {ranked}")
        decisions.append(decide_hybrid(query.text, ranked, skus, ADOPTED_RULE))
    return decisions


def shown(decision: Matched | Unsure) -> str:
    match decision:
        case Matched(sku=sku, method=method):
            return f"{sku} ({method})"
        case Unsure(candidates=candidates):
            return "unsure: " + ", ".join(sku for sku, _ in candidates)


async def main() -> None:
    settings = Settings()
    skus = [item.sku for item in parse_catalog((CATALOG / "items.jsonl").read_text("utf-8"))]
    sets = {
        "tuning": parse_queries((CATALOG / "queries.jsonl").read_text(encoding="utf-8")),
        "held out": parse_queries((CATALOG / "heldout.jsonl").read_text(encoding="utf-8")),
    }
    async with (
        httpx2.AsyncClient(base_url=settings.model_url, timeout=300) as client,
        await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True) as connection,
    ):
        embedder = OllamaEmbedder(client, settings.embedding_model)
        store = CatalogStore(connection)
        decided = {
            name: await decide_all(queries, skus, embedder, store, settings.embedding_model)
            for name, queries in sets.items()
        }
    for name, queries in sets.items():
        evaluation = evaluate_matching(
            list(zip(decided[name], [query.sku for query in queries], strict=True))
        )
        quality, wrong = evaluation.quality, evaluation.wrong
        print(
            f"{name:>8}: {len(queries)} queries, {quality.right} right, {quality.wrong} wrong "
            f"[{wrong.low:.0%}, {wrong.high:.0%}], {quality.unsure} unsure"
        )
    print()
    for query, decision in zip(sets["held out"], decided["held out"], strict=True):
        answer = query.sku or "(none)"
        print(f"{query.text:>14} -> {shown(decision):<44} answer: {answer}")


if __name__ == "__main__":
    asyncio.run(main())
