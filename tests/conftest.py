"""Shared fixtures. pytest discovers them just by being in conftest.py."""

from collections.abc import AsyncIterator, Callable
from decimal import Decimal

import pytest
from httpx import ASGITransport, AsyncClient

from docket.api.app import create_app
from docket.documents import DeliveryNote, Invoice, InvoiceLine, Line, PurchaseOrder, Sku
from docket.extraction import Extractor
from docket.settings import Settings
from tests.doubles import InstantExtractor

type MakeDeliveryNote = Callable[..., DeliveryNote]
type MakeClient = Callable[[Extractor], AsyncClient]


def lines(quantities: dict[str, int]) -> tuple[Line, ...]:
    return tuple(Line(sku=Sku(sku), quantity=quantity) for sku, quantity in quantities.items())


@pytest.fixture
def order() -> PurchaseOrder:
    """The reference order: 20 screws and 50 washers."""
    return PurchaseOrder(reference="PED-1042", lines=lines({"screw-m6": 20, "washer-8": 50}))


@pytest.fixture
def invoice() -> Invoice:
    """The reference order with prices: 20 screws at 0.35 and 50 washers at 0.25."""
    return Invoice(
        reference="FAC-2291",
        lines=(
            InvoiceLine(sku=Sku("screw-m6"), quantity=20, unit_price=Decimal("0.35")),
            InvoiceLine(sku=Sku("washer-8"), quantity=50, unit_price=Decimal("0.25")),
        ),
        total=Decimal("19.50"),
    )


@pytest.fixture
def make_delivery_note() -> MakeDeliveryNote:
    """Delivery note factory: `make_delivery_note(screw_m6=20)` → a note with that line."""

    def make(**quantities: int) -> DeliveryNote:
        by_sku = {name.replace("_", "-"): n for name, n in quantities.items()}
        return DeliveryNote(reference="ALB-7731", lines=lines(by_sku))

    return make


@pytest.fixture
def settings() -> Settings:
    """Test settings: they read no .env and do not wait.

    `_env_file` is a special pydantic-settings parameter that pyright does not know.
    """
    return Settings(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        timeout=0.01,
        concurrency=2,
        attempts=1,
        backoff=0,
        max_documents=3,
    )


@pytest.fixture
async def make_client(settings: Settings) -> AsyncIterator[MakeClient]:
    """Factory of HTTP clients that talk to the application without starting a server."""
    clients: list[AsyncClient] = []

    def make(extractor: Extractor) -> AsyncClient:
        app = create_app(settings, extractor)
        client = AsyncClient(transport=ASGITransport(app=app), base_url="http://docket")
        clients.append(client)
        return client

    yield make

    for client in clients:
        await client.aclose()


@pytest.fixture
def client(make_client: MakeClient) -> AsyncClient:
    """Application client with an extractor that answers instantly."""
    return make_client(InstantExtractor())
