from collections.abc import Sequence

from docket.catalog import CatalogItem, embedding_text
from docket.documents import Sku
from docket.llm import CallFailure, Unavailable
from docket.matching import index_catalog, match_text
from tests.doubles import MemoryStore, TableEmbedder

NUT = CatalogItem(sku=Sku("nut-m6"), description="Tuerca hexagonal M6")
SCREW = CatalogItem(sku=Sku("screw-m6"), description="Tornillo hexagonal M6")
TABLE = {
    embedding_text(NUT): (1.0, 0.0),
    embedding_text(SCREW): (0.0, 1.0),
    "tuerca M6": (0.9, 0.1),
}


async def test_indexing_embeds_the_text_of_every_article_in_one_call() -> None:
    embedder = TableEmbedder(TABLE)
    store = MemoryStore()

    assert await index_catalog([NUT, SCREW], embedder, store, model="m") is None
    assert embedder.calls == [(embedding_text(NUT), embedding_text(SCREW))]
    assert set(store.rows) == {("nut-m6", "m"), ("screw-m6", "m")}


async def test_a_text_is_matched_with_the_nearest_articles() -> None:
    embedder = TableEmbedder(TABLE)
    store = MemoryStore()
    await index_catalog([NUT, SCREW], embedder, store, model="m")

    ranked = await match_text("tuerca M6", embedder, store, model="m", k=2)

    assert isinstance(ranked, list)
    assert [sku for sku, _ in ranked] == ["nut-m6", "screw-m6"]


class DownEmbedder:
    async def embed(self, texts: Sequence[str]) -> CallFailure:
        return Unavailable("connection: refused")


async def test_an_embedder_that_is_down_indexes_nothing() -> None:
    store = MemoryStore()

    assert await index_catalog([NUT], DownEmbedder(), store, model="m") == Unavailable(
        "connection: refused"
    )
    assert store.rows == {}


async def test_an_embedder_that_is_down_matches_nothing() -> None:
    result = await match_text("tuerca M6", DownEmbedder(), MemoryStore(), model="m")

    assert result == Unavailable("connection: refused")
