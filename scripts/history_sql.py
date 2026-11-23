"""Three questions about the purchase history, answered with plain SQL (lesson 8.1).

Usage: uv run python scripts/history_sql.py

Two are sums and counts, and SQL answers them exactly. The third asks about what the incidents
say, and searching their words is not searching their meaning.
"""

import asyncio

import psycopg

from docket.settings import Settings


async def main() -> None:
    settings = Settings()
    async with await psycopg.AsyncConnection.connect(settings.database_url) as connection:
        print("Units of washer-8 served by each supplier in 2026:")
        cursor = await connection.execute(
            """
            SELECT s.name, sum(l.quantity)
            FROM delivery_lines l
            JOIN deliveries d ON d.id = l.delivery_id
            JOIN orders o ON o.id = d.order_id
            JOIN suppliers s ON s.id = o.supplier
            WHERE l.sku = 'washer-8' AND extract(year FROM d.day) = 2026
            GROUP BY s.name ORDER BY s.name
            """
        )
        for name, units in await cursor.fetchall():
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
