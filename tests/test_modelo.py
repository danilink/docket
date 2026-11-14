from decimal import Decimal

import pytest
from pydantic import ValidationError

from docket.modelo import (
    Albaran,
    Articulo,
    Factura,
    Linea,
    LineaFactura,
    Pedido,
    primero,
    total_unidades,
)

TORNILLO = Linea(articulo=Articulo("tornillo-m6"), cantidad=20)
ARANDELA = Linea(articulo=Articulo("arandela-8"), cantidad=50)


def test_dos_lineas_con_los_mismos_datos_son_iguales() -> None:
    assert Linea(articulo=Articulo("tornillo-m6"), cantidad=20) == TORNILLO


def test_una_linea_no_se_puede_modificar() -> None:
    with pytest.raises(ValidationError):
        TORNILLO.cantidad = 0  # pyright: ignore[reportAttributeAccessIssue]


def test_model_copy_devuelve_una_linea_nueva() -> None:
    parcial = ARANDELA.model_copy(update={"cantidad": 48})

    assert parcial == Linea(articulo=Articulo("arandela-8"), cantidad=48)
    assert ARANDELA.cantidad == 50


def test_total_unidades_vale_para_pedidos_y_albaranes() -> None:
    assert total_unidades(Pedido(referencia="PED-1042", lineas=(TORNILLO, ARANDELA))) == 70
    assert total_unidades(Albaran(referencia="ALB-7731", lineas=(TORNILLO,))) == 20


def test_primero_devuelve_none_si_nadie_cumple() -> None:
    lineas = (TORNILLO, ARANDELA)

    assert primero(lineas, lambda linea: linea.cantidad > 30) == ARANDELA
    assert primero(lineas, lambda linea: linea.cantidad > 99) is None


def test_una_linea_valida_se_construye_desde_un_diccionario() -> None:
    assert Linea.model_validate({"articulo": "tornillo-m6", "cantidad": 20}) == TORNILLO


@pytest.mark.parametrize(
    "datos",
    [
        pytest.param({"articulo": "tornillo-m6", "cantidad": "veinte"}, id="cantidad con letras"),
        pytest.param({"articulo": "tornillo-m6", "cantidad": -1}, id="cantidad negativa"),
        pytest.param({"articulo": "Tornillo M6", "cantidad": 20}, id="articulo con espacios"),
        pytest.param(
            {"articulo": "tornillo-m6", "cantidad": 20, "precio": 3}, id="campo desconocido"
        ),
    ],
)
def test_una_linea_invalida_se_rechaza(datos: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Linea.model_validate(datos)


@pytest.mark.parametrize("escrita", ["  ped-1042 ", "PED-1042", "Ped-1042"])
def test_la_referencia_se_normaliza(escrita: str) -> None:
    pedido = Pedido.model_validate({"referencia": escrita, "lineas": []})

    assert pedido.referencia == "PED-1042"


def test_la_referencia_debe_tener_el_prefijo_del_documento() -> None:
    with pytest.raises(ValidationError):
        Pedido.model_validate({"referencia": "ALB-7731", "lineas": []})


def test_un_pedido_no_admite_articulos_repetidos() -> None:
    with pytest.raises(ValidationError, match="hay artículos repetidos"):
        Pedido(referencia="PED-1042", lineas=(TORNILLO, TORNILLO))


def test_un_pedido_se_lee_de_json_y_se_vuelve_a_escribir() -> None:
    texto = '{"referencia":"PED-1042","lineas":[{"articulo":"tornillo-m6","cantidad":20}]}'

    pedido = Pedido.model_validate_json(texto)

    assert pedido == Pedido(referencia="PED-1042", lineas=(TORNILLO,))
    assert pedido.model_dump_json() == texto


def test_el_error_dice_donde_esta_el_fallo() -> None:
    texto = """
    {"referencia": "PED-1042",
     "lineas": [{"articulo": "tornillo-m6", "cantidad": 20},
                {"articulo": "arandela-8", "cantidad": "cincuenta"}]}
    """

    with pytest.raises(ValidationError) as capturado:
        Pedido.model_validate_json(texto)

    (error,) = capturado.value.errors()
    assert error["loc"] == ("lineas", 1, "cantidad")
    assert error["type"] == "int_parsing"


def test_el_esquema_declara_las_restricciones() -> None:
    esquema = Linea.model_json_schema()

    assert esquema["properties"]["cantidad"] == {
        "minimum": 0,
        "title": "Cantidad",
        "type": "integer",
    }
    assert esquema["required"] == ["articulo", "cantidad"]
    assert esquema["additionalProperties"] is False


FACTURA = {
    "referencia": "FAC-2291",
    "lineas": [{"articulo": "tornillo-m6", "cantidad": 20, "precioUnitario": "0.35"}],
    "total": "7.00",
}


def test_una_factura_se_lee_con_los_nombres_del_proveedor() -> None:
    factura = Factura.model_validate(FACTURA)

    assert factura.lineas == (
        LineaFactura(
            articulo=Articulo("tornillo-m6"), cantidad=20, precio_unitario=Decimal("0.35")
        ),
    )
    assert factura.total == Decimal("7.00")


def test_una_factura_cuyo_total_no_cuadra_se_rechaza() -> None:
    with pytest.raises(ValidationError, match="las líneas suman"):
        Factura.model_validate({**FACTURA, "total": "7.50"})


def test_un_importe_no_admite_mas_de_dos_decimales() -> None:
    linea = {"articulo": "tornillo-m6", "cantidad": 20, "precioUnitario": "0.355"}

    with pytest.raises(ValidationError):
        Factura.model_validate({**FACTURA, "lineas": [linea]})
