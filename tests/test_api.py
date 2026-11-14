import pytest
from httpx import AsyncClient

from docket.api.esquemas import LineaComparada, a_linea_comparada
from docket.comparacion import Cuadra, Faltan, NoPedido, Resultado, Sobran
from docket.modelo import Articulo
from tests.conftest import CrearCliente
from tests.dobles import ExtractorQueNoResponde

PEDIDO = {
    "referencia": "ped-1042",
    "lineas": [
        {"articulo": "tornillo-m6", "cantidad": 20},
        {"articulo": "arandela-8", "cantidad": 50},
    ],
}
ALBARAN = {
    "referencia": "alb-7731",
    "lineas": [
        {"articulo": "tornillo-m6", "cantidad": 20},
        {"articulo": "arandela-8", "cantidad": 48},
    ],
}
DOCUMENTO = '{"referencia": "alb-1", "lineas": [{"articulo": "tornillo-m6", "cantidad": 20}]}'


TUERCA = Articulo("tuerca-m6")


@pytest.mark.parametrize(
    ("resultado", "tipo", "unidades"),
    [
        pytest.param(Cuadra(TUERCA), "cuadra", 0, id="cuadra"),
        pytest.param(Faltan(TUERCA, 2), "faltan", 2, id="faltan"),
        pytest.param(Sobran(TUERCA, 5), "sobran", 5, id="sobran"),
        pytest.param(NoPedido(TUERCA, 30), "no_pedido", 30, id="no pedido"),
    ],
)
def test_cada_resultado_tiene_su_forma_publica(
    resultado: Resultado, tipo: str, unidades: int
) -> None:
    assert a_linea_comparada(resultado) == LineaComparada.model_validate(
        {"articulo": "tuerca-m6", "resultado": tipo, "unidades": unidades}
    )


async def test_comparar_devuelve_un_resultado_por_articulo(cliente: AsyncClient) -> None:
    respuesta = await cliente.post("/comparaciones", json={"pedido": PEDIDO, "albaran": ALBARAN})

    assert respuesta.status_code == 200
    assert respuesta.json() == [
        {"articulo": "tornillo-m6", "resultado": "cuadra", "unidades": 0},
        {"articulo": "arandela-8", "resultado": "faltan", "unidades": 2},
    ]


async def test_un_albaran_invalido_es_un_422_que_dice_donde_esta_el_fallo(
    cliente: AsyncClient,
) -> None:
    albaran = {**ALBARAN, "lineas": [{"articulo": "tornillo-m6", "cantidad": "veinte"}]}

    respuesta = await cliente.post("/comparaciones", json={"pedido": PEDIDO, "albaran": albaran})

    assert respuesta.status_code == 422
    (error,) = respuesta.json()["detail"]
    assert error["loc"] == ["body", "albaran", "lineas", 0, "cantidad"]


async def test_extraer_separa_los_albaranes_de_los_documentos_fallidos(
    cliente: AsyncClient,
) -> None:
    documentos = [DOCUMENTO, "esto no es JSON", DOCUMENTO]

    respuesta = await cliente.post("/albaranes/extraccion", json={"documentos": documentos})

    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert [albaran["referencia"] for albaran in cuerpo["albaranes"]] == ["ALB-1", "ALB-1"]
    assert [fallido["posicion"] for fallido in cuerpo["fallidos"]] == [2]


async def test_si_el_extractor_no_responde_el_documento_falla_y_la_peticion_no(
    crear_cliente: CrearCliente,
) -> None:
    cliente = crear_cliente(ExtractorQueNoResponde(fallos=1))

    respuesta = await cliente.post("/albaranes/extraccion", json={"documentos": [DOCUMENTO]})

    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert cuerpo["albaranes"] == []
    assert "sin respuesta" in cuerpo["fallidos"][0]["errores"][0]


async def test_salud_dice_la_version(cliente: AsyncClient) -> None:
    respuesta = await cliente.get("/salud")

    assert respuesta.status_code == 200
    assert respuesta.json() == {"estado": "ok", "version": "0.1.0"}


async def test_mas_documentos_de_los_permitidos_es_un_422(cliente: AsyncClient) -> None:
    respuesta = await cliente.post("/albaranes/extraccion", json={"documentos": [DOCUMENTO] * 4})

    assert respuesta.status_code == 422
    assert "como máximo 3 documentos" in respuesta.json()["detail"]
