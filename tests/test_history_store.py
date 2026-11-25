"""Integration tests: they need Docket's Postgres up (infra/docker-compose.yml)."""

from collections.abc import AsyncIterator

import psycopg
import pytest
from psycopg.rows import TupleRow

from docket.history import generate_history
from docket.history_store import HistoryStore

pytestmark = pytest.mark.integration

TEST_DATABASE = "postgresql://docket:docket@localhost:5434/docket_test"
HISTORY = generate_history(7, 2026, ("screw-m6", "nut-m6", "washer-8", "bracket-l"))


@pytest.fixture
async def connection() -> AsyncIterator[psycopg.AsyncConnection[TupleRow]]:
    async with await psycopg.AsyncConnection.connect(TEST_DATABASE, autocommit=True) as opened:
        yield opened


async def test_loading_keeps_every_record(connection: psycopg.AsyncConnection[TupleRow]) -> None:
    store = HistoryStore(connection)
    await store.ensure_schema()

    await store.load(HISTORY)

    assert await store.counts() == {
        "suppliers": len(HISTORY.suppliers),
        "orders": len(HISTORY.orders),
        "deliveries": len(HISTORY.deliveries),
        "incidents": len(HISTORY.incidents),
    }


async def test_loading_twice_gives_the_same(connection: psycopg.AsyncConnection[TupleRow]) -> None:
    store = HistoryStore(connection)
    await store.ensure_schema()

    await store.load(HISTORY)
    await store.load(HISTORY)

    assert (await store.counts())["orders"] == len(HISTORY.orders)


async def test_the_units_served_are_summed_by_supplier(
    connection: psycopg.AsyncConnection[TupleRow],
) -> None:
    store = HistoryStore(connection)
    await store.ensure_schema()
    await store.load(HISTORY)
    names = {supplier.id: supplier.name for supplier in HISTORY.suppliers}
    orders = {order.id: order for order in HISTORY.orders}
    expected: dict[str, int] = {}
    for note in HISTORY.deliveries:
        for line in note.lines:
            if line.sku == "washer-8":
                name = names[orders[note.order].supplier]
                expected[name] = expected.get(name, 0) + line.quantity

    assert await store.served_units("washer-8", 2026) == expected


async def test_an_article_never_served_has_no_units(
    connection: psycopg.AsyncConnection[TupleRow],
) -> None:
    store = HistoryStore(connection)
    await store.ensure_schema()
    await store.load(HISTORY)

    assert await store.served_units("hinge-60", 2026) == {}


async def test_substitutions_count_deliveries_with_an_article_not_ordered(
    connection: psycopg.AsyncConnection[TupleRow],
) -> None:
    store = HistoryStore(connection)
    await store.ensure_schema()
    await store.load(HISTORY)
    names = {supplier.id: supplier.name for supplier in HISTORY.suppliers}
    orders = {order.id: order for order in HISTORY.orders}
    expected: dict[str, int] = {}
    for note in HISTORY.deliveries:
        ordered = {line.sku for line in orders[note.order].lines}
        if any(line.sku not in ordered for line in note.lines):
            name = names[orders[note.order].supplier]
            expected[name] = expected.get(name, 0) + 1

    assert await store.substitutions(2026) == expected


async def test_a_delivery_comes_with_its_lines_its_order_and_its_supplier(
    connection: psycopg.AsyncConnection[TupleRow],
) -> None:
    store = HistoryStore(connection)
    await store.ensure_schema()
    await store.load(HISTORY)
    note = HISTORY.deliveries[0]
    order = next(order for order in HISTORY.orders if order.id == note.order)
    supplier = next(item.name for item in HISTORY.suppliers if item.id == order.supplier)

    assert await store.delivery(note.id) == {
        "id": note.id,
        "order": order.id,
        "supplier": supplier,
        "day": note.day.isoformat(),
        "lines": {line.sku: line.quantity for line in note.lines},
    }
    assert await store.order(order.id) == {
        "id": order.id,
        "day": order.day.isoformat(),
        "lines": {line.sku: line.quantity for line in order.lines},
    }


async def test_what_does_not_exist_is_none(connection: psycopg.AsyncConnection[TupleRow]) -> None:
    store = HistoryStore(connection)
    await store.ensure_schema()
    await store.load(HISTORY)

    assert await store.delivery("ALB-0000-0000") is None
    assert await store.order("PED-0000-0000") is None


async def test_the_incidents_of_a_delivery_are_their_texts(
    connection: psycopg.AsyncConnection[TupleRow],
) -> None:
    store = HistoryStore(connection)
    await store.ensure_schema()
    await store.load(HISTORY)
    incident = HISTORY.incidents[0]

    assert await store.incidents_of(incident.delivery) == [incident.text]
