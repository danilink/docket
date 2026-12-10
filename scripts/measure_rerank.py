"""Retrieval with and without the reranker, against history/questions.jsonl (lesson 9.7).

Usage: uv run python scripts/measure_rerank.py [--runs N] [--pointwise]

Candidates are the ten nearest incidents, or those plus the keyword hits (lesson 8.2); the
reranker keeps at most five, in order. Recall and precision as in lesson 8.2, over N runs:
the reranker is a model, and does not choose the same twice. With --pointwise, the reranker of
the exercise: one yes or no for each candidate, four at a time.
"""

import argparse
import asyncio
import time
from collections.abc import Sequence
from pathlib import Path

import httpx2
import psycopg

from docket.history import History, Incident
from docket.incident_index import IncidentIndex
from docket.llm import CallFailure
from docket.ollama import OllamaEmbedder, OllamaRelevance, OllamaReranker
from docket.retrieval import keyword_hits, merge_hits, parse_questions, retrieval_quality, retrieve
from docket.search import Reranker, rerank_pointwise
from docket.settings import Settings

ROOT = Path(__file__).parent.parent / "history"


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--pointwise", action="store_true", help="the exercise's reranker")
    args = parser.parse_args()
    settings = Settings()
    questions = parse_questions((ROOT / "questions.jsonl").read_text(encoding="utf-8"))
    incidents = History.model_validate_json(
        (ROOT / "history.json").read_text(encoding="utf-8")
    ).incidents
    by_id = {item.id: item for item in incidents}
    async with (
        httpx2.AsyncClient(base_url=settings.model_url, timeout=300) as client,
        await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True) as connection,
    ):
        embedder = OllamaEmbedder(client, settings.embedding_model)
        index = IncidentIndex(connection)
        judge = OllamaRelevance(client, settings.model)

        async def pointwise(question: str, pool: Sequence[Incident]) -> list[str] | CallFailure:
            return await rerank_pointwise(question, pool, judge, keep=5, concurrency=4, timeout=600)

        reranker: Reranker = pointwise if args.pointwise else OllamaReranker(client, settings.model)
        nearest: list[list[str]] = []
        for question in questions:
            found = await retrieve(
                question.text, embedder, index, model=settings.embedding_model, k=10
            )
            if not isinstance(found, list):
                raise SystemExit(f"nothing retrieved: {found}")
            nearest.append([incident for incident, _ in found])
        wide = [
            merge_hits(ranked, keyword_hits(question.text, incidents))
            for question, ranked in zip(questions, nearest, strict=True)
        ]
        ways = {
            "nearest 5": [ranked[:5] for ranked in nearest],
            "nearest 5 + words": [
                merge_hits(ranked[:5], keyword_hits(question.text, incidents))
                for question, ranked in zip(questions, nearest, strict=True)
            ],
        }
        for name, sets in ways.items():
            quality = retrieval_quality(questions, sets)
            print(
                f"{name:<30} recall {quality.found}/{quality.relevant}, "
                f"precision {quality.found}/{quality.retrieved}"
            )
        for name, pools in (
            ("rerank of nearest 10", nearest),
            ("rerank of nearest 10 + words", wide),
        ):
            for run in range(args.runs):
                kept: list[list[str]] = []
                empty_right = 0
                started = time.monotonic()
                for question, pool in zip(questions, pools, strict=True):
                    chosen = await reranker(question.text, [by_id[item] for item in pool])
                    if not isinstance(chosen, list):
                        raise SystemExit(f"no ranking: {chosen}")
                    kept.append(chosen)
                    empty_right += not question.relevant and not chosen
                seconds = (time.monotonic() - started) / len(questions)
                quality = retrieval_quality(questions, kept)
                print(
                    f"{name:<30} recall {quality.found}/{quality.relevant}, "
                    f"precision {quality.found}/{quality.retrieved}; "
                    f"empty when nothing is relevant: {empty_right}/2; {seconds:.1f} s a question"
                    f"  (run {run + 1})",
                    flush=True,
                )
                if run == 0:
                    for question, chosen in zip(questions, kept, strict=True):
                        hits = len(set(chosen) & set(question.relevant))
                        print(
                            f"    {hits}/{len(question.relevant)} of {len(chosen)}  {question.text}"
                        )


if __name__ == "__main__":
    asyncio.run(main())
