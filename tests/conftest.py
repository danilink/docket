"""Fixtures compartidos. pytest los descubre solo por estar en conftest.py."""

from collections.abc import Callable

import pytest

from docket.modelo import Albaran, Articulo, Linea, Pedido

type CrearAlbaran = Callable[..., Albaran]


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
