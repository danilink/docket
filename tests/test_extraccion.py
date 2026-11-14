import asyncio
from collections.abc import Iterator
from dataclasses import dataclass, field

from docket.extraccion import ExtractorSimulado, extraer_albaran, extraer_lote
from docket.lote import ErrorLectura, resumir_async
from docket.modelo import Albaran, Articulo

TORNILLO = Articulo("tornillo-m6")


def albaran(numero: int) -> str:
    return (
        f'{{"referencia": "alb-{numero}", '
        f'"lineas": [{{"articulo": "tornillo-m6", "cantidad": {numero}}}]}}'
    )


RAPIDO = ExtractorSimulado(latencia=0.01)


@dataclass
class ExtractorQueCuenta:
    """Doble de pruebas: apunta cuántas llamadas ha tenido en curso a la vez."""

    en_curso: int = 0
    maximo: int = 0
    llamadas: list[str] = field(default_factory=list[str])

    async def __call__(self, texto: str) -> str:
        self.llamadas.append(texto)
        self.en_curso += 1
        self.maximo = max(self.maximo, self.en_curso)
        await asyncio.sleep(0.01)
        self.en_curso -= 1
        return texto


@dataclass
class ExtractorLentoLaPrimeraVez:
    """Doble de pruebas: la primera llamada no responde a tiempo; las siguientes, sí."""

    llamadas: int = 0

    async def __call__(self, texto: str) -> str:
        self.llamadas += 1
        await asyncio.sleep(1 if self.llamadas == 1 else 0.001)
        return texto


async def test_extraer_albaran_devuelve_el_albaran() -> None:
    lectura = await extraer_albaran(RAPIDO, 1, albaran(20), plazo=1)

    assert isinstance(lectura, Albaran)
    assert lectura.referencia == "ALB-20"


async def test_si_el_extractor_tarda_mas_que_el_plazo_es_un_error() -> None:
    lento = ExtractorSimulado(latencia=1)

    lectura = await extraer_albaran(lento, 7, albaran(20), plazo=0.01)

    assert isinstance(lectura, ErrorLectura)
    assert lectura.numero_linea == 7
    assert "sin respuesta" in lectura.errores[0]


async def test_extraer_lote_conserva_el_orden_y_el_numero_de_linea() -> None:
    lineas = [albaran(1), "esto no es JSON", albaran(3)]

    lecturas = [lectura async for lectura in extraer_lote(RAPIDO, lineas, concurrencia=2, plazo=1)]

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
        lectura async for lectura in extraer_lote(extractor, lineas, concurrencia=3, plazo=1)
    ]

    assert len(lecturas) == 10
    assert extractor.maximo == 3


async def test_extraer_lote_solo_lee_las_lineas_que_necesita() -> None:
    extractor = ExtractorQueCuenta()

    def lineas_que_explotan() -> Iterator[str]:
        yield albaran(1)
        yield albaran(2)
        raise AssertionError("se ha leído una línea de más")

    lecturas = extraer_lote(extractor, lineas_que_explotan(), concurrencia=2, plazo=1)
    primera = await anext(lecturas)
    await lecturas.aclose()

    assert isinstance(primera, Albaran)
    assert len(extractor.llamadas) == 2


async def test_resumir_async_acumula_como_resumir() -> None:
    lineas = [albaran(20), "esto no es JSON", albaran(5)]

    resumen = await resumir_async(extraer_lote(RAPIDO, lineas, concurrencia=2, plazo=1))

    assert resumen.validos == 2
    assert [error.numero_linea for error in resumen.errores] == [2]
    assert resumen.unidades == {TORNILLO: 25}


async def test_con_un_solo_intento_un_plazo_agotado_es_un_error() -> None:
    extractor = ExtractorLentoLaPrimeraVez()

    lectura = await extraer_albaran(extractor, 1, albaran(20), plazo=0.05)

    assert isinstance(lectura, ErrorLectura)
    assert extractor.llamadas == 1


async def test_con_dos_intentos_se_recupera_de_un_plazo_agotado() -> None:
    extractor = ExtractorLentoLaPrimeraVez()

    lectura = await extraer_albaran(extractor, 1, albaran(20), plazo=0.05, intentos=2)

    assert isinstance(lectura, Albaran)
    assert extractor.llamadas == 2
