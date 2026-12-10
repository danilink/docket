"""One question about incidents, answered by an agent that searches; each search is shown
(lesson 9.7).

Usage: uv run python scripts/search_question.py "¿Nos han mandado alguna vez un artículo distinto?"
"""

import argparse
import asyncio
import json
from pathlib import Path

import httpx2
import psycopg

from docket.history import History
from docket.incident_index import IncidentIndex
from docket.llm import create_client
from docket.ollama import OllamaEmbedder
from docket.rag import present
from docket.search import INCIDENT_ID, SearchAnswer, SearchTools, search_answer
from docket.settings import Settings

ROOT = Path(__file__).parent.parent / "history"


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    args = parser.parse_args()
    settings = Settings()
    incidents = History.model_validate_json(
        (ROOT / "history.json").read_text(encoding="utf-8")
    ).incidents
    client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=300, retries=0
    )
    async with (
        httpx2.AsyncClient(base_url=settings.model_url, timeout=300) as http,
        await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True) as connection,
    ):
        tools = SearchTools(
            OllamaEmbedder(http, settings.embedding_model),
            IncidentIndex(connection),
            {item.id: item for item in incidents},
            settings.embedding_model,
        )
        done = await search_answer(client, settings.model, args.question, tools)
    if not isinstance(done, SearchAnswer):
        raise SystemExit(f"no answer: {done}")
    for step in done.steps:
        found = INCIDENT_ID.findall(step.result.content)
        shown = ", ".join(found) if found else step.result.content[:80]
        print(f"{step.name} {json.dumps(dict(step.arguments), ensure_ascii=False)}")
        print(f"  -> {shown}")
    print(f"\n{present(done.answer, done.problems)}")


if __name__ == "__main__":
    asyncio.run(main())
