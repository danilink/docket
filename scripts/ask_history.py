"""A question about the history, answered with the incidents retrieved for it (lesson 8.3).

Usage: uv run python scripts/ask_history.py "¿Algún palé llegó dañado?"
"""

import argparse
import asyncio
from pathlib import Path

import httpx2
import psycopg

from docket.history import History
from docket.incident_index import IncidentIndex
from docket.ollama import OllamaAnswerer, OllamaEmbedder
from docket.rag import Answer, answer_problems
from docket.retrieval import retrieve
from docket.settings import Settings

FROZEN = Path(__file__).parent.parent / "history" / "history.json"


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    settings = Settings()
    incidents = {
        item.id: item
        for item in History.model_validate_json(FROZEN.read_text(encoding="utf-8")).incidents
    }
    async with (
        httpx2.AsyncClient(base_url=settings.model_url, timeout=300) as client,
        await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True) as connection,
    ):
        found = await retrieve(
            args.question,
            OllamaEmbedder(client, settings.embedding_model),
            IncidentIndex(connection),
            model=settings.embedding_model,
            k=args.k,
        )
        if not isinstance(found, list):
            raise SystemExit(f"nothing retrieved: {found}")
        given = [incidents[incident] for incident, _ in found]
        answer = await OllamaAnswerer(client, settings.model)(args.question, given)
    if not isinstance(answer, Answer):
        raise SystemExit(f"no answer: {answer}")
    print(f"retrieved: {', '.join(item.id for item in given)}")
    print(f"found: {answer.found}")
    print(f"answer: {answer.text or 'No está en los datos.'}")
    print(f"cites: {', '.join(answer.citations) or '-'}")
    print(f"problems: {'; '.join(answer_problems(answer, incidents)) or '-'}")


if __name__ == "__main__":
    asyncio.run(main())
