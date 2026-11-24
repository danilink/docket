"""The answers to the labelled questions, checked by code (lesson 8.3).

Usage: uv run python scripts/measure_answers.py

For each question of history/questions.jsonl: the five incidents nearest to it, the model's
answer with its citations, and what code finds wrong with it. Then, in all: the questions with
nothing relevant that the model said were not in the data, how many citations were relevant,
and the answers with problems.
"""

import asyncio
from pathlib import Path

import httpx2
import psycopg

from docket.history import History
from docket.incident_index import IncidentIndex
from docket.ollama import OllamaAnswerer, OllamaEmbedder
from docket.rag import Answer, answer_problems
from docket.retrieval import parse_questions, retrieve
from docket.settings import Settings

ROOT = Path(__file__).parent.parent / "history"


async def main() -> None:
    settings = Settings()
    incidents = {
        item.id: item
        for item in History.model_validate_json(
            (ROOT / "history.json").read_text(encoding="utf-8")
        ).incidents
    }
    questions = parse_questions((ROOT / "questions.jsonl").read_text(encoding="utf-8"))
    empty_right = cited = cited_relevant = with_problems = 0
    async with (
        httpx2.AsyncClient(base_url=settings.model_url, timeout=300) as client,
        await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True) as connection,
    ):
        embedder = OllamaEmbedder(client, settings.embedding_model)
        index = IncidentIndex(connection)
        answerer = OllamaAnswerer(client, settings.model)
        for question in questions:
            found = await retrieve(
                question.text, embedder, index, model=settings.embedding_model, k=5
            )
            if not isinstance(found, list):
                raise SystemExit(f"nothing retrieved: {found}")
            answer = await answerer(question.text, [incidents[i] for i, _ in found])
            if not isinstance(answer, Answer):
                print(f"  {question.text}: no answer ({answer})")
                with_problems += 1
                continue
            problems = answer_problems(answer, incidents)
            relevant = set(question.relevant)
            hits = len(relevant & set(answer.citations))
            cited += len(answer.citations)
            cited_relevant += hits
            with_problems += bool(problems)
            empty_right += not relevant and not answer.found
            print(
                f"{'found' if answer.found else 'none ':>5} cites {len(answer.citations)} "
                f"({hits} relevant of {len(relevant)})  {question.text}"
            )
            for problem in problems:
                print(f"        problem: {problem}")
    empty = sum(not question.relevant for question in questions)
    print(
        f"\nnot in the data, said so: {empty_right}/{empty}; "
        f"relevant citations: {cited_relevant}/{cited}; "
        f"answers with problems: {with_problems}/{len(questions)}"
    )


if __name__ == "__main__":
    asyncio.run(main())
