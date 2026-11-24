"""The incidents nearest to a question, from Docket's Postgres (lesson 8.2).

Usage: uv run python scripts/retrieve.py "¿Hemos tenido problemas con el transporte?" --k 5
"""

import argparse
import asyncio
from pathlib import Path

import httpx2
import psycopg

from docket.history import History
from docket.incident_index import IncidentIndex
from docket.ollama import OllamaEmbedder
from docket.retrieval import retrieve
from docket.settings import Settings

FROZEN = Path(__file__).parent.parent / "history" / "history.json"


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    settings = Settings()
    history = History.model_validate_json(FROZEN.read_text(encoding="utf-8"))
    texts = {incident.id: incident.text for incident in history.incidents}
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
    for incident, similarity in found:
        print(f"{similarity:.3f}  {incident}  {texts[incident]}")


if __name__ == "__main__":
    asyncio.run(main())
