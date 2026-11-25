"""The whole assistant evaluated against labels, every question asked several times (lesson 8.5).

Usage: uv run python scripts/evaluate_assistant.py --runs 3

The questions about incidents (history/questions.jsonl) go through retrieval and the answer
with citations; the questions with a figure (history/figure_questions.jsonl), through the
tools. Every answer is graded by the labels, never by a model. For each question, how many runs
were right; then the overall score with its interval, and the unstable questions.
"""

import argparse
import asyncio
from datetime import date
from pathlib import Path

import httpx2
import psycopg

from docket.assistant_eval import (
    QuestionScore,
    grade_figure,
    grade_incidents,
    overall,
    unstable,
)
from docket.catalog_store import CatalogStore
from docket.history import History
from docket.history_store import HistoryStore
from docket.incident_index import IncidentIndex
from docket.llm import ToolAnswer, answer_with_tools, create_client
from docket.matching import CatalogMatcher
from docket.ollama import OllamaAnswerer, OllamaEmbedder
from docket.rag import Answer, answer_problems
from docket.retrieval import parse_questions, retrieve
from docket.settings import Settings
from docket.tools import HistoryTools, figure_problems, parse_figure_questions

ROOT = Path(__file__).parent.parent / "history"
TODAY = date(2026, 11, 24)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    settings = Settings()
    incidents = {
        item.id: item
        for item in History.model_validate_json(
            (ROOT / "history.json").read_text(encoding="utf-8")
        ).incidents
    }
    about_incidents = parse_questions((ROOT / "questions.jsonl").read_text(encoding="utf-8"))
    with_figures = parse_figure_questions(
        (ROOT / "figure_questions.jsonl").read_text(encoding="utf-8")
    )
    client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=300, retries=0
    )
    scores: list[QuestionScore] = []
    async with (
        httpx2.AsyncClient(base_url=settings.model_url, timeout=300) as http,
        await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True) as connection,
    ):
        embedder = OllamaEmbedder(http, settings.embedding_model)
        index = IncidentIndex(connection)
        answerer = OllamaAnswerer(http, settings.model)
        catalog = CatalogStore(connection)
        skus = frozenset(await catalog.digests(model=settings.embedding_model))
        tools = HistoryTools(
            HistoryStore(connection),
            CatalogMatcher(embedder, catalog, skus, settings.embedding_model),
            frozenset({2026}),
        )
        for question in about_incidents:
            passes = 0
            found = await retrieve(
                question.text, embedder, index, model=settings.embedding_model, k=5
            )
            if not isinstance(found, list):
                raise SystemExit(f"nothing retrieved: {found}")
            given = [incidents[incident] for incident, _ in found]
            for _ in range(args.runs):
                answer = await answerer(question.text, given)
                problems = answer_problems(answer, incidents) if isinstance(answer, Answer) else ()
                passes += grade_incidents(answer, question.relevant, problems)
            scores.append(QuestionScore(question=question.text, passes=passes, runs=args.runs))
            print(f"{passes}/{args.runs}  {question.text}", flush=True)
        for question in with_figures:
            passes = 0
            for _ in range(args.runs):
                answer = await answer_with_tools(
                    client, settings.model, question.text, TODAY, tools.run
                )
                problems = (
                    figure_problems(answer.text, answer.results, question.text)
                    if isinstance(answer, ToolAnswer)
                    else ()
                )
                passes += grade_figure(answer, question.expected, problems)
            scores.append(QuestionScore(question=question.text, passes=passes, runs=args.runs))
            print(f"{passes}/{args.runs}  {question.text}", flush=True)
    score = overall(scores)
    print(
        f"\noverall: {score.hits}/{score.total} right "
        f"[{score.low:.0%}, {score.high:.0%}]; unstable: {len(unstable(scores))} questions"
    )


if __name__ == "__main__":
    asyncio.run(main())
