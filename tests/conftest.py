"""Fixtures compartidos. pytest los descubre solo por estar en conftest.py."""

from collections.abc import AsyncIterator, Callable

import pytest
from httpx import ASGITransport, AsyncClient

from docket.ajustes import Ajustes
from docket.api.app import crear_app
from docket.extraccion import Extractor
from docket.modelo import Albaran, Articulo, Linea, Pedido
from tests.dobles import ExtractorInmediato

type CrearAlbaran = Callable[..., Albaran]
type CrearCliente = Callable[[Extractor], AsyncClient]


def lineas(cantidades: dict[str, int]) -> tuple[Linea, ...]:
    return tuple(
        Linea(articulo=Articulo(articulo), cantidad=cantidad)
        for articulo, cantidad in cantidades.items()
    )


@pytest.fixture
def pedido() -> Pedido:
    """El pedido de referencia: 20 tornillos y 50 arandelas."""
    return Pedido(referencia="PED-1042", lineas=lineas({"tornillo-m6": 20, "arandela-8": 50}))


@pytest.fixture
def crear_albaran() -> CrearAlbaran:
    """Fábrica de albaranes: `crear_albaran(tornillo_m6=20)` → un albarán con esa línea."""

    def crear(**cantidades: int) -> Albaran:
        por_articulo = {nombre.replace("_", "-"): n for nombre, n in cantidades.items()}
        return Albaran(referencia="ALB-7731", lineas=lineas(por_articulo))

    return crear


@pytest.fixture
def ajustes() -> Ajustes:
    """Ajustes de prueba: no leen ningún .env y no esperan.

    `_env_file` es un parámetro especial de pydantic-settings que pyright no conoce.
    """
    return Ajustes(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        plazo=0.01,
        concurrencia=2,
        intentos=1,
        espera=0,
        max_documentos=3,
    )


@pytest.fixture
async def crear_cliente(ajustes: Ajustes) -> AsyncIterator[CrearCliente]:
    """Fábrica de clientes HTTP que hablan con la aplicación sin arrancar un servidor."""
    clientes: list[AsyncClient] = []

    def crear(extractor: Extractor) -> AsyncClient:
        app = crear_app(ajustes, extractor)
        cliente = AsyncClient(transport=ASGITransport(app=app), base_url="http://docket")
        clientes.append(cliente)
        return cliente

    yield crear

    for cliente in clientes:
        await cliente.aclose()


@pytest.fixture
def cliente(crear_cliente: CrearCliente) -> AsyncClient:
    """Cliente de la aplicación con un extractor que responde al instante."""
    return crear_cliente(ExtractorInmediato())
