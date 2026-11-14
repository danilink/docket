from dataclasses import FrozenInstanceError, replace

import pytest

from docket.modelo import Albaran, Articulo, Linea, Pedido, primero, total_unidades

TORNILLO = Linea(Articulo("tornillo-m6"), 20)
ARANDELA = Linea(Articulo("arandela-8"), 50)


def test_dos_lineas_con_los_mismos_datos_son_iguales() -> None:
    assert Linea(Articulo("tornillo-m6"), 20) == TORNILLO


def test_una_linea_no_se_puede_modificar() -> None:
    with pytest.raises(FrozenInstanceError):
        TORNILLO.cantidad = 0  # pyright: ignore[reportAttributeAccessIssue]


def test_replace_devuelve_una_linea_nueva() -> None:
    parcial = replace(ARANDELA, cantidad=48)

    assert parcial == Linea(Articulo("arandela-8"), 48)
    assert ARANDELA.cantidad == 50


def test_total_unidades_vale_para_pedidos_y_albaranes() -> None:
    assert total_unidades(Pedido("PED-1042", (TORNILLO, ARANDELA))) == 70
    assert total_unidades(Albaran("ALB-7731", (TORNILLO,))) == 20


def test_primero_devuelve_none_si_nadie_cumple() -> None:
    lineas = (TORNILLO, ARANDELA)

    assert primero(lineas, lambda linea: linea.cantidad > 30) == ARANDELA
    assert primero(lineas, lambda linea: linea.cantidad > 99) is None
