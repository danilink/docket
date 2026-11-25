"""The whole assistant evaluated against labels, every question asked several times (lesson 8.5).

Usage: uv run python scripts/evaluate_assistant.py --runs 3 [--route] [--save FILE] [--compare FILE]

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

from docket.assistant import AssistantReply, ask
from docket.assistant_eval import (
    AssistantEvaluation,
    QuestionScore,
    compare_scores,
    grade_figure,
    grade_incidents,
    overall,
    unstable,
)
from docket.catalog_store import CatalogStore
from docket.history import History
from docket.history_store import HistoryStore
from docket.incident_index import IncidentIndex
from docket.llm import CallFailure, ToolAnswer, answer_with_tools, create_client
from docket.matching import CatalogMatcher
from docket.ollama import OllamaAnswerer, OllamaEmbedder
from docket.rag import Answer, answer_problems
from docket.retrieval import parse_questions, retrieve
from docket.routing import Route, Router, build_router, parse_route_examples, route_question
from docket.settings import Settings
from docket.tools import HistoryTools, figure_problems, parse_figure_questions

ROOT = Path(__file__).parent.parent / "history"
TODAY = date(2026, 11, 24)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--route", action="store_true", help="let the router choose the way")
    parser.add_argument("--save", type=Path, help="keep this evaluation in a JSON file")
    parser.add_argument("--compare", type=Path, help="compare with an evaluation kept before")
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

        async def by_incidents(question: str) -> Answer | CallFailure:
            found = await retrieve(question, embedder, index, model=settings.embedding_model, k=5)
            if not isinstance(found, list):
                return found
            return await answerer(question, [incidents[incident] for incident, _ in found])

        async def by_figures(question: str) -> ToolAnswer | CallFailure:
            return await answer_with_tools(client, settings.model, question, TODAY, tools.run)

        router = await build_router(
            parse_route_examples((ROOT / "routes.jsonl").read_text(encoding="utf-8")), embedder
        )
        if not isinstance(router, Router):
            raise SystemExit(f"no router: {router}")

        async def route(question: str) -> Route | CallFailure:
            if not args.route:
                return "incidents" if question in incident_labels else "figures"
            return await route_question(question, router, embedder)

        incident_labels = {question.text: question.relevant for question in about_incidents}
        figure_labels = {question.text: question.expected for question in with_figures}
        misrouted = 0
        for text in [*incident_labels, *figure_labels]:
            passes = 0
            for _ in range(args.runs):
                reply = await ask(text, route, by_incidents, by_figures)
                if not isinstance(reply, AssistantReply):
                    continue
                answer = reply.answer
                if text in incident_labels and isinstance(answer, Answer):
                    problems = answer_problems(answer, incidents)
                    passes += grade_incidents(answer, incident_labels[text], problems)
                elif text in figure_labels and isinstance(answer, ToolAnswer):
                    problems = figure_problems(answer.text, answer.results, text)
                    passes += grade_figure(answer, figure_labels[text], problems)
            chosen = await route(text)
            wrong_way = (chosen == "incidents") != (text in incident_labels)
            misrouted += wrong_way
            scores.append(QuestionScore(question=text, passes=passes, runs=args.runs))
            print(f"{passes}/{args.runs}  {text}{'  (wrong way)' if wrong_way else ''}", flush=True)
    if args.route:
        print(f"\nrouted the wrong way: {misrouted} of {len(scores)} questions")
    score = overall(scores)
    print(
        f"\noverall: {score.hits}/{score.total} right "
        f"[{score.low:.0%}, {score.high:.0%}]; unstable: {len(unstable(scores))} questions"
    )
    evaluation = AssistantEvaluation(model=settings.model, runs=args.runs, scores=tuple(scores))
    if args.save is not None:
        args.save.write_text(evaluation.model_dump_json(indent=1) + "\n", encoding="utf-8")
        print(f"saved {args.save}")
    if args.compare is not None:
        before = AssistantEvaluation.model_validate_json(args.compare.read_text(encoding="utf-8"))
        changes = compare_scores(before.scores, evaluation.scores)
        for question, was, now in changes.better:
            print(f"better {was}->{now}/{args.runs}  {question}")
        for question, was, now in changes.worse:
            print(f"worse  {was}->{now}/{args.runs}  {question}")
        for question in changes.missing:
            print(f"not asked: {question}")


if __name__ == "__main__":
    asyncio.run(main())
