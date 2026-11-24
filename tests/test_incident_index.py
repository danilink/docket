"""Integration tests: they need Docket's Postgres up (infra/docker-compose.yml)."""

import math
from collections.abc import AsyncIterator

import psycopg
import pytest

from docket.incident_index import IncidentIndex

pytestmark = pytest.mark.integration

TEST_DATABASE = "postgresql://docket:docket@localhost:5434/docket_test"


def unit(angle: float) -> tuple[float, ...]:
    return (math.cos(angle), math.sin(angle), *([0.0] * 766))


@pytest.fixture
async def index() -> AsyncIterator[IncidentIndex]:
    async with await psycopg.AsyncConnection.connect(TEST_DATABASE, autocommit=True) as connection:
        opened = IncidentIndex(connection)
        await opened.ensure_schema()
        await connection.execute("TRUNCATE incident_vectors")
        yield opened


async def test_the_nearest_incidents_come_first(index: IncidentIndex) -> None:
    await index.save(
        ["far", "close", "closer"], [unit(1.5), unit(0.2), unit(0.1)], model="m", digests=["a"] * 3
    )

    ranked = await index.nearest(unit(0.0), model="m", k=2)

    assert [incident for incident, _ in ranked] == ["closer", "close"]


async def test_the_index_says_what_each_vector_was_made_from(index: IncidentIndex) -> None:
    await index.save(["INC-1"], [unit(0.0)], model="m", digests=["a"])
    await index.save(["INC-1"], [unit(0.5)], model="m", digests=["b"])

    assert await index.digests(model="m") == {"INC-1": "b"}
