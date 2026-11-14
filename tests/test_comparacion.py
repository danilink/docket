import pytest

from docket.comparacion import (
    Cuadra,
    Faltan,
    NoPedido,
    Resultado,
    Sobran,
    articulos_pendientes,
    comparar,
    comparar_linea,
    describir,
)
from docket.modelo import Articulo, Pedido
from tests.conftest import CrearAlbaran

TORNILLO = Articulo("tornillo-m6")
ARANDELA = Articulo("arandela-8")
TUERCA = Articulo("tuerca-m6")


@pytest.mark.parametrize(
    ("pedida", "recibida", "esperado"),
    [
        pytest.param(50, 50, Cuadra(ARANDELA), id="llega lo pedido"),
        pytest.param(50, 48, Faltan(ARANDELA, 2), id="llega de menos"),
        pytest.param(50, 55, Sobran(ARANDELA, 5), id="llega de sobra"),
    ],
)
def test_comparar_linea(pedida: int, recibida: int, esperado: Resultado) -> None:
    assert comparar_linea(ARANDELA, pedida, recibida) == esperado


def test_describir_cubre_todos_los_resultados() -> None:
    assert describir(Cuadra(ARANDELA)) == "arandela-8: cuadra"
    assert describir(Faltan(ARANDELA, 2)) == "arandela-8: faltan 2"
    assert describir(Sobran(ARANDELA, 5)) == "arandela-8: sobran 5"
    assert describir(NoPedido(TUERCA, 30)) == "tuerca-m6: 30 sin pedir"


def test_articulos_pendientes_cuenta_lo_ausente_como_cero(
    pedido: Pedido, crear_albaran: CrearAlbaran
) -> None:
    albaran = crear_albaran(tornillo_m6=20)

    assert articulos_pendientes(pedido, albaran) == [ARANDELA]


def test_comparar_incluye_lo_que_falta_y_lo_que_nadie_pidio(
    pedido: Pedido, crear_albaran: CrearAlbaran
) -> None:
    albaran = crear_albaran(tornillo_m6=20, tuerca_m6=30)

    assert comparar(pedido, albaran) == [
        Cuadra(TORNILLO),
        Faltan(ARANDELA, 50),
        NoPedido(TUERCA, 30),
    ]
