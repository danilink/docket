"""One retrieval, a reranked retrieval and an agent that searches, on the same questions
(lesson 9.7); and a retrieval by words alone, with no embeddings, to see what each layer adds
(lesson 12.4).

Usage: uv run python scripts/compare_search.py --runs 3 [--way oneshot|rerank|agent|words ...]

The questions about incidents of history/questions.jsonl, graded by their labels as in lesson
8.5: an answer is right if it passes the checks and cites only relevant incidents, or says
nothing was found when nothing is relevant. For each way, the score with its interval, the
unstable questions, the seconds per answer and the calls to the chat model.
"""

import argparse
import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx2
import psycopg

from docket.assistant_eval import QuestionScore, grade_incidents, overall, unstable
from docket.history import History, Incident
from docket.incident_index import IncidentIndex
from docket.llm import CallFailure, create_client
from docket.ollama import OllamaAnswerer, OllamaEmbedder, OllamaReranker
from docket.rag import Answer, answer_problems
from docket.retrieval import keyword_hits, keywords, merge_hits, parse_questions, retrieve
from docket.search import SearchAnswer, SearchTools, answer_reranked, search_answer
from docket.settings import Settings

ROOT = Path(__file__).parent.parent / "history"
WAYS = ("oneshot", "rerank", "agent", "words")


@dataclass(frozen=True, slots=True)
class Attempt:
    """One answer, the problems code found in it, and the chat calls it took."""

    answer: Answer | CallFailure
    problems: tuple[str, ...]
    calls: int


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--way", choices=WAYS, action="append")
    args = parser.parse_args()
    settings = Settings()
    questions = parse_questions((ROOT / "questions.jsonl").read_text(encoding="utf-8"))
    incidents = History.model_validate_json(
        (ROOT / "history.json").read_text(encoding="utf-8")
    ).incidents
    by_id = {item.id: item for item in incidents}
    client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=300, retries=0
    )
    async with (
        httpx2.AsyncClient(base_url=settings.model_url, timeout=300) as http,
        await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True) as connection,
    ):
        embedder = OllamaEmbedder(http, settings.embedding_model)
        index = IncidentIndex(connection)
        answerer = OllamaAnswerer(http, settings.model)
        reranker = OllamaReranker(http, settings.model)
        tools = SearchTools(embedder, index, by_id, settings.embedding_model)

        async def nearest(question: str, k: int) -> list[str]:
            found = await retrieve(question, embedder, index, model=settings.embedding_model, k=k)
            if not isinstance(found, list):
                raise SystemExit(f"nothing retrieved: {found}")
            return [incident for incident, _ in found]

        def graded(answer: Answer | CallFailure, calls: int) -> Attempt:
            problems = answer_problems(answer, by_id) if isinstance(answer, Answer) else ()
            return Attempt(answer, problems, calls)

        async def oneshot(question: str) -> Attempt:
            found = await nearest(question, 5)
            return graded(await answerer(question, [by_id[item] for item in found]), 1)

        async def words(question: str) -> Attempt:
            found = by_words(question, incidents, 5)
            if not found:
                # No word in common: nothing to answer with, and no call, as in answer_reranked.
                return graded(Answer(found=False, text="", citations=()), 0)
            return graded(await answerer(question, [by_id[item] for item in found]), 1)

        async def rerank(question: str) -> Attempt:
            pool = merge_hits(await nearest(question, 10), keyword_hits(question, incidents))
            answer = await answer_reranked(
                question, [by_id[item] for item in pool], reranker, answerer
            )
            calls = 1 if isinstance(answer, Answer) and not answer.found else 2
            return graded(answer, calls)

        async def agent(question: str) -> Attempt:
            done = await search_answer(client, settings.model, question, tools)
            if not isinstance(done, SearchAnswer):
                return Attempt(done, (), 0)
            return Attempt(done.answer, done.problems, len(done.steps) + 1)

        ways: dict[str, Callable[[str], Awaitable[Attempt]]] = {
            "oneshot": oneshot,
            "rerank": rerank,
            "agent": agent,
            "words": words,
        }
        for name in args.way or WAYS:
            scores: list[QuestionScore] = []
            calls = 0
            started = time.monotonic()
            print(f"\n== {name}", flush=True)
            for question in questions:
                passes = 0
                notes: list[str] = []
                for _ in range(args.runs):
                    attempt = await ways[name](question.text)
                    calls += attempt.calls
                    right = grade_incidents(attempt.answer, question.relevant, attempt.problems)
                    passes += right
                    if not right:
                        notes.append(describe(attempt, question.relevant))
                scores.append(QuestionScore(question=question.text, passes=passes, runs=args.runs))
                print(f"{passes}/{args.runs}  {question.text}", flush=True)
                for note in notes:
                    print(f"      {note}", flush=True)
            answers = len(questions) * args.runs
            seconds = (time.monotonic() - started) / answers
            score = overall(scores)
            print(
                f"{name}: {score.hits}/{score.total} right [{score.low:.0%}, {score.high:.0%}]; "
                f"unstable: {len(unstable(scores))}; {seconds:.1f} s and "
                f"{calls / answers:.1f} chat calls an answer",
                flush=True,
            )


def by_words(question: str, incidents: Sequence[Incident], k: int) -> list[str]:
    """The `k` incidents that share the most keywords with the question, like a grep: no
    embeddings and no index, only the letters of the text."""
    wanted = keywords(question)
    counts = {
        incident.id: sum(word in incident.text.lower() for word in wanted) for incident in incidents
    }
    hits = [incident for incident, count in counts.items() if count > 0]
    return sorted(hits, key=lambda incident: -counts[incident])[:k]


def describe(attempt: Attempt, relevant: tuple[str, ...]) -> str:
    """Why an answer failed, in one line, to read the failures and not only count them."""
    match attempt.answer:
        case Answer(found=found, citations=citations):
            if attempt.problems:
                return f"problems: {'; '.join(attempt.problems)}"
            if not relevant:
                return "answered when nothing is relevant"
            if not found:
                return "said nothing was found"
            return f"cited not relevant: {sorted(set(citations) - set(relevant))}"
        case failure:
            return f"failed: {failure.reason}"


if __name__ == "__main__":
    asyncio.run(main())
