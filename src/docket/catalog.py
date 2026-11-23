"""The catalog of articles Docket knows, as text to compare with (lesson 7.2).

Each article has its SKU and a description in Spanish, the words a supplier may write instead
of the SKU. What gets turned into a vector is both together: with the SKU alone, a description
like "tuerca M6" landed on a screw; with the description alone, a misread SKU like "washer-b"
landed anywhere. Both together put the right article first more often than either (10 of 14
queries, lesson 7.2).
"""

from pydantic import BaseModel, TypeAdapter

from docket.documents import Sku


class CatalogItem(BaseModel, frozen=True, extra="forbid"):
    sku: Sku
    description: str


class CatalogQuery(BaseModel, frozen=True, extra="forbid"):
    """A text a delivery note may carry, and the article it means: a person's answer. None when
    the text is not in the catalog, and the right answer is "I don't know" (lesson 7.3)."""

    text: str
    sku: Sku | None


def embedding_text(item: CatalogItem) -> str:
    """What is turned into a vector for an article: its SKU and its description."""
    return f"{item.sku}: {item.description}"


def parse_catalog(text: str) -> tuple[CatalogItem, ...]:
    """The articles of a JSON Lines catalog, one per line."""
    adapter = TypeAdapter(CatalogItem)
    return tuple(adapter.validate_json(line) for line in text.splitlines() if line.strip())


def parse_queries(text: str) -> tuple[CatalogQuery, ...]:
    """The labelled queries of a JSON Lines file, one per line."""
    adapter = TypeAdapter(CatalogQuery)
    return tuple(adapter.validate_json(line) for line in text.splitlines() if line.strip())
