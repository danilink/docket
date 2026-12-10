"""Other embedding models on Docket's matcher (lessons 7.3 and 7.5), in memory.

Usage: uv run python scripts/compare_embeddings.py MODEL [MODEL...] [--prompts]

For each model: the catalog and the queries embedded in memory (no Postgres: the table is sized
for the course's model), the rule of lesson 7.3 tuned on the tuning queries with the grid of
scripts/match_rules.py, and both sets decided by the hybrid matcher with the adopted rule and
with the tuned one. Then recall@1 and recall@3, which need no rule. --prompts adds the query and
document prefixes that qwen3-embedding and embeddinggemma recommend. The models must be pulled.
"""

import asyncio
import importlib.util
import sys
from collections.abc import Sequence
from pathlib import Path

import httpx2

from docket.catalog import embedding_text, parse_catalog, parse_queries
from docket.documents import Sku
from docket.embeddings import Vector, cosine
from docket.matching import (
    ADOPTED_RULE,
    MatchRule,
    best_rule,
    decide_hybrid,
    decide_match,
    evaluate_matching,
    match_quality,
    recall_at_k,
)
from docket.ollama import OllamaEmbedder

ROOT = Path(__file__).parent.parent


def tuning_grid() -> tuple[Sequence[float], Sequence[float]]:
    """The similarities and margins of scripts/match_rules.py, the grid of lesson 7.3."""
    spec = importlib.util.spec_from_file_location("match_rules", ROOT / "scripts/match_rules.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SIMILARITIES, module.MARGINS


PROMPTS = {
    "qwen3-embedding": (
        "Instruct: Given a delivery note line, retrieve the catalog article it refers to\nQuery:",
        "",
    ),
    "embeddinggemma": ("task: search result | query: ", "title: none | text: "),
}


async def embed(embedder: OllamaEmbedder, texts: Sequence[str]) -> list[Vector]:
    vectors = await embedder.embed(list(texts))
    if not isinstance(vectors, tuple):
        raise SystemExit(f"embedding failed: {vectors}")
    return list(vectors)


async def main() -> None:
    args = sys.argv[1:]
    similarities, margins = tuning_grid()
    use_prompts = "--prompts" in args
    models = [a for a in args if not a.startswith("--")]
    items = parse_catalog((ROOT / "catalog" / "items.jsonl").read_text("utf-8"))
    skus = [item.sku for item in items]
    sets = {
        "tuning": parse_queries((ROOT / "catalog" / "queries.jsonl").read_text("utf-8")),
        "held out": parse_queries((ROOT / "catalog" / "heldout.jsonl").read_text("utf-8")),
    }
    async with httpx2.AsyncClient(base_url="http://localhost:11434", timeout=600) as client:
        for model in models:
            family = model.split(":")[0]
            q_prefix, d_prefix = PROMPTS.get(family, ("", "")) if use_prompts else ("", "")
            embedder = OllamaEmbedder(client, model)
            item_vectors = await embed(embedder, [d_prefix + embedding_text(i) for i in items])
            rankings: dict[str, list[list[tuple[Sku, float]]]] = {}
            for name, queries in sets.items():
                query_vectors = await embed(embedder, [q_prefix + q.text for q in queries])
                rankings[name] = [
                    sorted(
                        ((sku, cosine(v, iv)) for sku, iv in zip(skus, item_vectors, strict=True)),
                        key=lambda pair: -pair[1],
                    )[:3]
                    for v in query_vectors
                ]
            tuning = sets["tuning"]
            measured = [
                (
                    rule,
                    match_quality(
                        [
                            (decide_match(r, rule), q.sku)
                            for r, q in zip(rankings["tuning"], tuning, strict=True)
                        ]
                    ),
                )
                for rule in (
                    MatchRule(min_similarity=s, min_margin=m) for s in similarities for m in margins
                )
            ]
            tuned = best_rule(measured)
            label = model + (" +prompts" if use_prompts else "")
            print(f"== {label}  (dims {len(item_vectors[0])}); tuned rule: {tuned}")
            for rule_name, rule in (("adopted", ADOPTED_RULE), ("tuned", tuned)):
                if rule is None:
                    print(f"  {rule_name}: no safe rule")
                    continue
                for name, queries in sets.items():
                    decided = [
                        (decide_hybrid(q.text, r, skus, rule), q.sku)
                        for q, r in zip(queries, rankings[name], strict=True)
                    ]
                    e = evaluate_matching(decided)
                    print(
                        f"  {rule_name:<8}{name:<9} total {len(queries):>2}"
                        f"  right {e.quality.right:>2}"
                        f"  wrong {e.quality.wrong}  person {e.quality.unsure:>2}"
                        f"  wrong<= {e.wrong.high:.0%}"
                    )
            for name, queries in sets.items():
                answers = [q.sku for q in queries]
                r1 = recall_at_k(rankings[name], answers, 1)
                r3 = recall_at_k(rankings[name], answers, 3)
                print(f"  recall {name:<9} @1 {r1.hits}/{r1.total}  @3 {r3.hits}/{r3.total}")


if __name__ == "__main__":
    asyncio.run(main())
