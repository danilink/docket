from docket.comparacion import (
    Cuadra,
    Faltan,
    NoPedido,
    Sobran,
    articulos_pendientes,
    comparar,
    comparar_linea,
    describir,
)
from docket.modelo import Albaran, Articulo, Linea, Pedido

TORNILLO = Articulo("tornillo-m6")
ARANDELA = Articulo("arandela-8")
TUERCA = Articulo("tuerca-m6")

PEDIDO = Pedido(
    referencia="PED-1042",
    lineas=(Linea(articulo=TORNILLO, cantidad=20), Linea(articulo=ARANDELA, cantidad=50)),
)


def test_comparar_linea_da_un_resultado_por_caso() -> None:
    assert comparar_linea(ARANDELA, 50, 50) == Cuadra(ARANDELA)
    assert comparar_linea(ARANDELA, 50, 48) == Faltan(ARANDELA, 2)
    assert comparar_linea(ARANDELA, 50, 55) == Sobran(ARANDELA, 5)


def test_describir_cubre_todos_los_resultados() -> None:
    assert describir(Cuadra(ARANDELA)) == "arandela-8: cuadra"
    assert describir(Faltan(ARANDELA, 2)) == "arandela-8: faltan 2"
    assert describir(Sobran(ARANDELA, 5)) == "arandela-8: sobran 5"
    assert describir(NoPedido(TUERCA, 30)) == "tuerca-m6: 30 sin pedir"


def test_articulos_pendientes_cuenta_lo_ausente_como_cero() -> None:
    albaran = Albaran(referencia="ALB-7731", lineas=(Linea(articulo=TORNILLO, cantidad=20),))

    assert articulos_pendientes(PEDIDO, albaran) == [ARANDELA]


def test_comparar_incluye_lo_que_falta_y_lo_que_nadie_pidio() -> None:
    albaran = Albaran(
        referencia="ALB-7731",
        lineas=(Linea(articulo=TORNILLO, cantidad=20), Linea(articulo=TUERCA, cantidad=30)),
    )

    assert comparar(PEDIDO, albaran) == [
        Cuadra(TORNILLO),
        Faltan(ARANDELA, 50),
        NoPedido(TUERCA, 30),
    ]
