from collections.abc import Iterator

import pytest

from docket.extraccion import extraer_albaran, extraer_lote
from docket.lote import ErrorLectura, resumir_async
from docket.modelo import Albaran, Articulo
from tests.dobles import DormirFalso, ExtractorInmediato, ExtractorQueCuenta, ExtractorQueNoResponde

TORNILLO = Articulo("tornillo-m6")
PLAZO = 0.01


def albaran(numero: int) -> str:
    return (
        f'{{"referencia": "alb-{numero}", '
        f'"lineas": [{{"articulo": "tornillo-m6", "cantidad": {numero}}}]}}'
    )


async def test_extraer_albaran_devuelve_el_albaran() -> None:
    lectura = await extraer_albaran(ExtractorInmediato(), 1, albaran(20), plazo=PLAZO)

    assert isinstance(lectura, Albaran)
    assert lectura.referencia == "ALB-20"


async def test_si_el_extractor_no_responde_en_el_plazo_es_un_error() -> None:
    extractor = ExtractorQueNoResponde(fallos=1)

    lectura = await extraer_albaran(extractor, 7, albaran(20), plazo=PLAZO)

    assert isinstance(lectura, ErrorLectura)
    assert lectura.numero_linea == 7
    assert "sin respuesta" in lectura.errores[0]
    assert extractor.llamadas == 1


async def test_con_dos_intentos_se_recupera_de_un_plazo_agotado() -> None:
    extractor = ExtractorQueNoResponde(fallos=1)

    lectura = await extraer_albaran(extractor, 1, albaran(20), plazo=PLAZO, intentos=2)

    assert isinstance(lectura, Albaran)
    assert extractor.llamadas == 2


@pytest.mark.parametrize(
    ("fallos", "esperas"),
    [
        pytest.param(0, [], id="responde a la primera"),
        pytest.param(1, [1.0], id="un fallo"),
        pytest.param(3, [1.0, 2.0, 4.0], id="tres fallos"),
        pytest.param(4, [1.0, 2.0, 4.0], id="todos fallan"),
    ],
)
async def test_entre_intentos_se_espera_cada_vez_el_doble(
    fallos: int, esperas: list[float]
) -> None:
    dormir = DormirFalso()

    await extraer_albaran(
        ExtractorQueNoResponde(fallos),
        1,
        albaran(20),
        plazo=PLAZO,
        intentos=4,
        espera=1.0,
        dormir=dormir,
    )

    assert dormir.esperas == esperas


async def test_extraer_lote_conserva_el_orden_y_el_numero_de_linea() -> None:
    lineas = [albaran(1), "esto no es JSON", albaran(3)]

    lecturas = [
        lectura
        async for lectura in extraer_lote(ExtractorInmediato(), lineas, concurrencia=2, plazo=PLAZO)
    ]

    assert isinstance(lecturas[0], Albaran)
    assert isinstance(lecturas[1], ErrorLectura)
    assert isinstance(lecturas[2], Albaran)
    assert lecturas[0].referencia == "ALB-1"
    assert lecturas[1].numero_linea == 2
    assert lecturas[2].referencia == "ALB-3"


async def test_extraer_lote_no_supera_la_concurrencia_indicada() -> None:
    extractor = ExtractorQueCuenta()
    lineas = [albaran(numero) for numero in range(1, 11)]

    lecturas = [
        lectura async for lectura in extraer_lote(extractor, lineas, concurrencia=3, plazo=PLAZO)
    ]

    assert len(lecturas) == 10
    assert extractor.maximo == 3


async def test_extraer_lote_solo_lee_las_lineas_que_necesita() -> None:
    extractor = ExtractorInmediato()

    def lineas_que_explotan() -> Iterator[str]:
        yield albaran(1)
        yield albaran(2)
        raise AssertionError("se ha leído una línea de más")

    lecturas = extraer_lote(extractor, lineas_que_explotan(), concurrencia=2, plazo=PLAZO)
    primera = await anext(lecturas)
    await lecturas.aclose()

    assert isinstance(primera, Albaran)
    assert len(extractor.llamadas) == 2


async def test_resumir_async_acumula_como_resumir() -> None:
    lineas = [albaran(20), "esto no es JSON", albaran(5)]

    resumen = await resumir_async(
        extraer_lote(ExtractorInmediato(), lineas, concurrencia=2, plazo=PLAZO)
    )

    assert resumen.validos == 2
    assert [error.numero_linea for error in resumen.errores] == [2]
    assert resumen.unidades == {TORNILLO: 25}
