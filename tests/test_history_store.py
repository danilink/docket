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
