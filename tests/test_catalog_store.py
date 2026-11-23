"""Integration tests: they need Docket's Postgres up (infra/docker-compose.yml)."""

import math
from collections.abc import AsyncIterator

import psycopg
import pytest

from docket.catalog import CatalogItem
from docket.catalog_store import DIMENSIONS, SCHEMA, CatalogStore, to_literal
from docket.documents import Sku

pytestmark = pytest.mark.integration

TEST_DATABASE = "postgresql://docket:docket@localhost:5434/docket_test"


def item(sku: str) -> CatalogItem:
    return CatalogItem(sku=Sku(sku), description=f"description of {sku}")


def unit(angle: float) -> tuple[float, ...]:
    """A unit vector of the store's length, pointing `angle` radians away from the first axis."""
    return (math.cos(angle), math.sin(angle), *([0.0] * 766))


@pytest.fixture
async def store() -> AsyncIterator[CatalogStore]:
    async with await psycopg.AsyncConnection.connect(TEST_DATABASE, autocommit=True) as connection:
        catalog = CatalogStore(connection)
        await catalog.ensure_schema()
        await connection.execute("TRUNCATE catalog_items")
        yield catalog


def test_a_vector_becomes_a_pgvector_literal() -> None:
    assert to_literal((0.5, -1.0, 0.25)) == "[0.5,-1.0,0.25]"


async def test_the_nearest_articles_come_first(store: CatalogStore) -> None:
    await store.save(
        [item("far"), item("close"), item("closer")],
        [unit(1.5), unit(0.2), unit(0.1)],
        model="m",
        digests=["a", "b", "c"],
    )

    ranked = await store.nearest(unit(0.0), model="m", k=2)

    assert [sku for sku, _ in ranked] == ["closer", "close"]
    assert ranked[0][1] == pytest.approx(math.cos(0.1))


async def test_saving_an_article_again_replaces_it(store: CatalogStore) -> None:
    await store.save([item("nut-m6")], [unit(1.5)], model="m", digests=["a"])
    await store.save([item("nut-m6")], [unit(0.0)], model="m", digests=["b"])

    assert await store.nearest(unit(0.0), model="m", k=5) == [(Sku("nut-m6"), pytest.approx(1.0))]


async def test_vectors_of_another_model_are_not_compared(store: CatalogStore) -> None:
    await store.save([item("nut-m6")], [unit(0.0)], model="old", digests=["a"])

    assert await store.nearest(unit(0.0), model="new", k=5) == []


def test_the_schema_declares_the_vectors_with_the_model_length() -> None:
    assert f"vector({DIMENSIONS})" in SCHEMA


async def test_the_store_says_the_digest_each_article_was_embedded_from(
    store: CatalogStore,
) -> None:
    await store.save(
        [item("nut-m6"), item("screw-m6")], [unit(0.0), unit(1.0)], model="m", digests=["a", "b"]
    )
    await store.save([item("nut-m6")], [unit(0.0)], model="other", digests=["c"])

    assert await store.digests(model="m") == {"nut-m6": "a", "screw-m6": "b"}
