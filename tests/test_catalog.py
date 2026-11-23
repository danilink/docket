from pathlib import Path

from docket.catalog import CatalogItem, embedding_text, parse_catalog, parse_queries
from docket.documents import Sku

CATALOG = Path(__file__).parent.parent / "catalog"


def test_the_text_of_an_item_carries_its_sku_and_its_description() -> None:
    item = CatalogItem(sku=Sku("nut-m6"), description="Tuerca hexagonal M6, acero zincado")

    assert embedding_text(item) == "nut-m6: Tuerca hexagonal M6, acero zincado"


def test_the_catalog_and_its_queries_parse() -> None:
    items = parse_catalog((CATALOG / "items.jsonl").read_text(encoding="utf-8"))
    queries = parse_queries((CATALOG / "queries.jsonl").read_text(encoding="utf-8"))

    assert len(items) == 24
    known = {query.sku for query in queries if query.sku is not None}
    assert known <= {item.sku for item in items}
    assert sum(query.sku is None for query in queries) == 5


def test_the_held_out_queries_were_not_used_to_tune() -> None:
    tuning = parse_queries((CATALOG / "queries.jsonl").read_text(encoding="utf-8"))
    held_out = parse_queries((CATALOG / "heldout.jsonl").read_text(encoding="utf-8"))

    assert {query.text for query in held_out}.isdisjoint({query.text for query in tuning})
    assert len(held_out) == 15
