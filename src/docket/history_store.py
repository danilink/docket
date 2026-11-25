"""The purchase history in Docket's Postgres (lesson 8.1).

One table for each kind of record, with the lines of orders and delivery notes in their own
tables, so that a question about units is a SQL sum. Loading empties the tables and fills them
again in one transaction: the frozen file is the truth, and loading it twice gives the same.
"""

import psycopg
from psycopg.rows import TupleRow

from docket.history import History, Incident

SCHEMA = """
CREATE TABLE IF NOT EXISTS suppliers (
    id text PRIMARY KEY,
    name text NOT NULL
);
CREATE TABLE IF NOT EXISTS orders (
    id text PRIMARY KEY,
    supplier text NOT NULL REFERENCES suppliers (id),
    day date NOT NULL
);
CREATE TABLE IF NOT EXISTS order_lines (
    order_id text NOT NULL REFERENCES orders (id),
    sku text NOT NULL,
    quantity integer NOT NULL CHECK (quantity > 0),
    PRIMARY KEY (order_id, sku)
);
CREATE TABLE IF NOT EXISTS deliveries (
    id text PRIMARY KEY,
    order_id text NOT NULL REFERENCES orders (id),
    day date NOT NULL
);
CREATE TABLE IF NOT EXISTS delivery_lines (
    delivery_id text NOT NULL REFERENCES deliveries (id),
    sku text NOT NULL,
    quantity integer NOT NULL CHECK (quantity > 0),
    PRIMARY KEY (delivery_id, sku)
);
CREATE TABLE IF NOT EXISTS incidents (
    id text PRIMARY KEY,
    day date NOT NULL,
    supplier text NOT NULL REFERENCES suppliers (id),
    order_id text NOT NULL REFERENCES orders (id),
    delivery_id text NOT NULL REFERENCES deliveries (id),
    text text NOT NULL
);
"""


class HistoryStore:
    """The purchase history, in one Postgres connection."""

    def __init__(self, connection: psycopg.AsyncConnection[TupleRow]) -> None:
        self.connection = connection

    async def ensure_schema(self) -> None:
        await self.connection.execute(SCHEMA)

    async def load(self, history: History) -> None:
        """Replaces whatever history there was with this one, in one transaction."""
        async with self.connection.transaction(), self.connection.cursor() as cursor:
            await cursor.execute(
                "TRUNCATE incidents, delivery_lines, deliveries, order_lines, orders, suppliers"
            )
            await cursor.executemany(
                "INSERT INTO suppliers (id, name) VALUES (%s, %s)",
                [(supplier.id, supplier.name) for supplier in history.suppliers],
            )
            await cursor.executemany(
                "INSERT INTO orders (id, supplier, day) VALUES (%s, %s, %s)",
                [(order.id, order.supplier, order.day) for order in history.orders],
            )
            await cursor.executemany(
                "INSERT INTO order_lines (order_id, sku, quantity) VALUES (%s, %s, %s)",
                [
                    (order.id, line.sku, line.quantity)
                    for order in history.orders
                    for line in order.lines
                ],
            )
            await cursor.executemany(
                "INSERT INTO deliveries (id, order_id, day) VALUES (%s, %s, %s)",
                [(note.id, note.order, note.day) for note in history.deliveries],
            )
            await cursor.executemany(
                "INSERT INTO delivery_lines (delivery_id, sku, quantity) VALUES (%s, %s, %s)",
                [
                    (note.id, line.sku, line.quantity)
                    for note in history.deliveries
                    for line in note.lines
                ],
            )
            await cursor.executemany(
                """
                INSERT INTO incidents (id, day, supplier, order_id, delivery_id, text)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                [
                    (item.id, item.day, item.supplier, item.order, item.delivery, item.text)
                    for item in history.incidents
                ],
            )

    async def counts(self) -> dict[str, int]:
        """How many suppliers, orders, delivery notes and incidents there are."""
        cursor = await self.connection.execute(
            """
            SELECT (SELECT count(*) FROM suppliers), (SELECT count(*) FROM orders),
                   (SELECT count(*) FROM deliveries), (SELECT count(*) FROM incidents)
            """
        )
        row = await cursor.fetchone()
        if row is None:
            return {}
        suppliers, orders, deliveries, incidents = row
        return {
            "suppliers": int(suppliers),
            "orders": int(orders),
            "deliveries": int(deliveries),
            "incidents": int(incidents),
        }

    async def served_units(self, sku: str, year: int) -> dict[str, int]:
        """The units of an article each supplier served in a year, by the supplier's name
        (lesson 8.1 exercise). The values go as parameters, never in the SQL."""
        cursor = await self.connection.execute(
            """
            SELECT s.name, sum(l.quantity)
            FROM delivery_lines l
            JOIN deliveries d ON d.id = l.delivery_id
            JOIN orders o ON o.id = d.order_id
            JOIN suppliers s ON s.id = o.supplier
            WHERE l.sku = %s AND extract(year FROM d.day) = %s
            GROUP BY s.name
            """,
            (sku, year),
        )
        return {str(name): int(units) for name, units in await cursor.fetchall()}

    async def substitutions(self, year: int) -> dict[str, int]:
        """How many delivery notes of each supplier carried an article their order did not have,
        in a year (lesson 8.4 exercise): "sent something else" counted from the structure, not
        searched for in the incidents' words."""
        cursor = await self.connection.execute(
            """
            SELECT s.name, count(DISTINCT d.id)
            FROM delivery_lines l
            JOIN deliveries d ON d.id = l.delivery_id
            JOIN orders o ON o.id = d.order_id
            JOIN suppliers s ON s.id = o.supplier
            LEFT JOIN order_lines ol ON ol.order_id = o.id AND ol.sku = l.sku
            WHERE ol.sku IS NULL AND extract(year FROM d.day) = %s
            GROUP BY s.name
            """,
            (year,),
        )
        return {str(name): int(count) for name, count in await cursor.fetchall()}

    async def incidents(self) -> tuple[Incident, ...]:
        """Every incident, to show the ones an answer cites (lesson 8.6 exercise)."""
        cursor = await self.connection.execute(
            "SELECT id, day, supplier, order_id, delivery_id, text FROM incidents ORDER BY id"
        )
        return tuple(
            Incident(
                id=str(id_),
                day=day,
                supplier=str(supplier),
                order=str(order),
                delivery=str(delivery),
                text=str(text),
            )
            for id_, day, supplier, order, delivery, text in await cursor.fetchall()
        )

    async def delivery(self, delivery_id: str) -> dict[str, object] | None:
        """A delivery note with its order, its supplier's name, its day and its lines; None if
        there is no such note (lesson 9.1)."""
        cursor = await self.connection.execute(
            """
            SELECT d.id, d.order_id, s.name, d.day
            FROM deliveries d
            JOIN orders o ON o.id = d.order_id
            JOIN suppliers s ON s.id = o.supplier
            WHERE d.id = %s
            """,
            (delivery_id,),
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        id_, order, supplier, day = row
        lines = await self.connection.execute(
            "SELECT sku, quantity FROM delivery_lines WHERE delivery_id = %s ORDER BY sku",
            (delivery_id,),
        )
        return {
            "id": str(id_),
            "order": str(order),
            "supplier": str(supplier),
            "day": day.isoformat(),
            "lines": {str(sku): int(quantity) for sku, quantity in await lines.fetchall()},
        }

    async def order(self, order_id: str) -> dict[str, object] | None:
        """A purchase order with its day and its lines; None if there is no such order."""
        cursor = await self.connection.execute(
            "SELECT id, day FROM orders WHERE id = %s", (order_id,)
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        id_, day = row
        lines = await self.connection.execute(
            "SELECT sku, quantity FROM order_lines WHERE order_id = %s ORDER BY sku",
            (order_id,),
        )
        return {
            "id": str(id_),
            "day": day.isoformat(),
            "lines": {str(sku): int(quantity) for sku, quantity in await lines.fetchall()},
        }

    async def incidents_of(self, delivery_id: str) -> list[str]:
        """What people wrote about a delivery note."""
        cursor = await self.connection.execute(
            "SELECT text FROM incidents WHERE delivery_id = %s ORDER BY id", (delivery_id,)
        )
        return [str(text) for (text,) in await cursor.fetchall()]
