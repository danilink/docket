"""Loads the frozen purchase history into Docket's Postgres (lesson 8.1).

Usage: docker compose -f infra/docker-compose.yml up -d --wait
       uv run python scripts/load_history.py
"""

import asyncio
from pathlib import Path

import psycopg

from docket.history import History
from docket.history_store import HistoryStore
from docket.settings import Settings

FROZEN = Path(__file__).parent.parent / "history" / "history.json"


async def main() -> None:
    history = History.model_validate_json(FROZEN.read_text(encoding="utf-8"))
    settings = Settings()
    async with await psycopg.AsyncConnection.connect(
        settings.database_url, autocommit=True
    ) as connection:
        store = HistoryStore(connection)
        await store.ensure_schema()
        await store.load(history)
        counts = await store.counts()
    print(", ".join(f"{count} {table}" for table, count in counts.items()))


if __name__ == "__main__":
    asyncio.run(main())
