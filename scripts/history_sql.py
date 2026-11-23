"""Three questions about the purchase history, answered with plain SQL (lesson 8.1).

Usage: uv run python scripts/history_sql.py [--sku washer-8]

Two are sums and counts, and SQL answers them exactly. The third asks about what the incidents
say, and searching their words is not searching their meaning.
"""

import argparse
import asyncio

import psycopg

from docket.history_store import HistoryStore
from docket.settings import Settings


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sku", default="washer-8")
    args = parser.parse_args()
    settings = Settings()
    async with await psycopg.AsyncConnection.connect(settings.database_url) as connection:
        store = HistoryStore(connection)
        print(f"Units of {args.sku} served by each supplier in 2026:")
        for name, units in sorted((await store.served_units(args.sku, 2026)).items()):
            print(f"  {name}: {units}")

        print("Incidents by supplier:")
        cursor = await connection.execute(
            """
            SELECT s.name, count(*) FROM incidents i JOIN suppliers s ON s.id = i.supplier
            GROUP BY s.name ORDER BY count(*) DESC, s.name
            """
        )
        for name, count in await cursor.fetchall():
            print(f"  {name}: {count}")

        print("Have we had problems with transport? (text ILIKE '%transporte%')")
        cursor = await connection.execute(
            "SELECT id, text FROM incidents WHERE text ILIKE '%transporte%' ORDER BY id"
        )
        rows = await cursor.fetchall()
        for id_, text in rows:
            print(f"  {id_}: {text}")
        print(f"  {len(rows)} incidents")


if __name__ == "__main__":
    asyncio.run(main())
