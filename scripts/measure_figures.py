"""Questions whose answer is a figure, answered by a model that asks the tools (lesson 8.4).

Usage: uv run python scripts/measure_figures.py

The tools are the real ones: the history in Postgres, the catalog matcher of chapter 7 and the
years of the history. For each question of history/figure_questions.jsonl, the answer, whether
it carries the expected figure, and the figures that came from nowhere.
"""

import asyncio
from datetime import date
from pathlib import Path

import httpx2
import psycopg

from docket.catalog_store import CatalogStore
from docket.history_store import HistoryStore
from docket.llm import ToolAnswer, answer_with_tools, create_client
from docket.matching import CatalogMatcher
from docket.ollama import OllamaEmbedder
from docket.rag import figures
from docket.settings import Settings
from docket.tools import HistoryTools, figure_problems, parse_figure_questions

QUESTIONS = Path(__file__).parent.parent / "history" / "figure_questions.jsonl"
TODAY = date(2026, 11, 24)


async def main() -> None:
    settings = Settings()
    questions = parse_figure_questions(QUESTIONS.read_text(encoding="utf-8"))
    client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=300, retries=0
    )
    right = 0
    async with (
        httpx2.AsyncClient(base_url=settings.model_url, timeout=300) as http,
        await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True) as connection,
    ):
        catalog = CatalogStore(connection)
        skus = frozenset(await catalog.digests(model=settings.embedding_model))
        matcher = CatalogMatcher(
            OllamaEmbedder(http, settings.embedding_model), catalog, skus, settings.embedding_model
        )
        tools = HistoryTools(HistoryStore(connection), matcher, frozenset({2026}))
        for question in questions:
            answer = await answer_with_tools(
                client, settings.model, question.text, TODAY, tools.run
            )
            if not isinstance(answer, ToolAnswer):
                print(f"NO  {question.text}\n      no answer: {answer}")
                continue
            problems = figure_problems(answer.text, answer.results, question.text)
            ok = str(question.expected) in figures(answer.text) and not problems
            right += ok
            print(f"{'ok' if ok else 'NO':<3} {question.text}  (expected {question.expected})")
            print(f"      {answer.text}")
            for problem in problems:
                print(f"      problem: {problem}")
    print(f"\n{right}/{len(questions)} answered with the right figure")


if __name__ == "__main__":
    asyncio.run(main())
