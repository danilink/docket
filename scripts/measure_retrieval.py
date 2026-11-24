"""Retrieval measured against the labelled questions of history/questions.jsonl (lesson 8.2).

Usage: uv run python scripts/measure_retrieval.py
"""

import asyncio
from pathlib import Path

import httpx2
import psycopg

from docket.history import History
from docket.incident_index import IncidentIndex
from docket.ollama import OllamaEmbedder
from docket.retrieval import (
    keyword_hits,
    merge_hits,
    parse_questions,
    retrieval_quality,
    retrieve,
)
from docket.settings import Settings

QUESTIONS = Path(__file__).parent.parent / "history" / "questions.jsonl"
FROZEN = Path(__file__).parent.parent / "history" / "history.json"
KS = (3, 5, 10)


async def main() -> None:
    settings = Settings()
    questions = parse_questions(QUESTIONS.read_text(encoding="utf-8"))
    incidents = History.model_validate_json(FROZEN.read_text(encoding="utf-8")).incidents
    rankings: list[list[tuple[str, float]]] = []
    async with (
        httpx2.AsyncClient(base_url=settings.model_url, timeout=300) as client,
        await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True) as connection,
    ):
        embedder = OllamaEmbedder(client, settings.embedding_model)
        index = IncidentIndex(connection)
        for question in questions:
            found = await retrieve(
                question.text, embedder, index, model=settings.embedding_model, k=max(KS)
            )
            if not isinstance(found, list):
                raise SystemExit(f"nothing retrieved: {found}")
            rankings.append(found)
    for k in KS:
        quality = retrieval_quality(
            questions, [[incident for incident, _ in ranked[:k]] for ranked in rankings]
        )
        print(
            f"k={k:>2}: recall {quality.found}/{quality.relevant}, "
            f"precision {quality.found}/{quality.retrieved}"
        )
    hybrid = [
        merge_hits([incident for incident, _ in ranked[:5]], keyword_hits(question.text, incidents))
        for question, ranked in zip(questions, rankings, strict=True)
    ]
    quality = retrieval_quality(questions, hybrid)
    print(
        f"k= 5 + words: recall {quality.found}/{quality.relevant}, "
        f"precision {quality.found}/{quality.retrieved}"
    )
    print("\nwith k=5:")
    for question, ranked in zip(questions, rankings, strict=True):
        got = {incident for incident, _ in ranked[:5]}
        hits = len(got & set(question.relevant))
        print(f"  {hits}/{len(question.relevant)}  first {ranked[0][1]:.3f}  {question.text}")


if __name__ == "__main__":
    asyncio.run(main())
