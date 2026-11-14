from collections.abc import Iterator
from itertools import islice
from pathlib import Path

import pytest

from docket.lote import (
    ErrorLectura,
    Resumen,
    articulos_mas_recibidos,
    leer_albaran,
    leer_albaranes,
    leer_documentos,
    leer_lineas,
    resumir,
)
from docket.modelo import Albaran, Articulo, Linea, Pedido

TORNILLO = Articulo("tornillo-m6")
ARANDELA = Articulo("arandela-8")

VALIDO = '{"referencia": "alb-1", "lineas": [{"articulo": "tornillo-m6", "cantidad": 20}]}'
INVALIDO = '{"referencia": "alb-2", "lineas": [{"articulo": "tornillo-m6", "cantidad": "muchas"}]}'
CORTADO = '{"referencia": "alb-3", "lineas": ['


def test_leer_albaran_devuelve_el_albaran() -> None:
    assert leer_albaran(1, VALIDO) == Albaran(
        referencia="ALB-1", lineas=(Linea(articulo=TORNILLO, cantidad=20),)
    )


def test_leer_albaran_devuelve_el_error_como_valor() -> None:
    lectura = leer_albaran(7, INVALIDO)

    assert isinstance(lectura, ErrorLectura)
    assert lectura.numero_linea == 7
    assert lectura.errores[0].startswith("lineas.0.cantidad: ")


def test_un_json_cortado_tambien_es_un_valor_y_no_una_excepcion() -> None:
    lectura = leer_albaran(3, CORTADO)

    assert isinstance(lectura, ErrorLectura)
    assert lectura.errores[0].startswith("documento: Invalid JSON")


def test_leer_lineas_salta_las_vacias(tmp_path: Path) -> None:
    ruta = tmp_path / "lote.jsonl"
    ruta.write_text(f"{VALIDO}\n\n{INVALIDO}\n", encoding="utf-8")

    assert [linea.strip() for linea in leer_lineas(ruta)] == [VALIDO, INVALIDO]


def test_leer_albaranes_solo_lee_lo_que_se_le_pide() -> None:
    def lineas_que_explotan() -> Iterator[str]:
        yield VALIDO
        yield INVALIDO
        raise AssertionError("se ha leído una línea de más")

    dos_primeras = list(islice(leer_albaranes(lineas_que_explotan()), 2))

    assert isinstance(dos_primeras[0], Albaran)
    assert isinstance(dos_primeras[1], ErrorLectura)
    assert dos_primeras[1].numero_linea == 2


def test_resumir_cuenta_validos_errores_y_unidades() -> None:
    otro = (
        '{"referencia": "alb-4", "lineas": ['
        '{"articulo": "tornillo-m6", "cantidad": 5}, {"articulo": "arandela-8", "cantidad": 48}]}'
    )

    resumen = resumir(leer_albaranes([VALIDO, INVALIDO, CORTADO, otro]))

    assert resumen.validos == 2
    assert [error.numero_linea for error in resumen.errores] == [2, 3]
    assert resumen.unidades == {TORNILLO: 25, ARANDELA: 48}


def test_leer_documentos_vale_para_cualquier_modelo() -> None:
    pedido = '{"referencia": "ped-1042", "lineas": []}'

    lecturas = list(leer_documentos(Pedido, [pedido, VALIDO]))

    assert lecturas[0] == Pedido(referencia="PED-1042", lineas=())
    assert isinstance(lecturas[1], ErrorLectura)


def test_articulos_mas_recibidos_ordena_de_mayor_a_menor() -> None:
    resumen = Resumen(validos=2, errores=(), unidades={TORNILLO: 25, ARANDELA: 48})

    assert articulos_mas_recibidos(resumen, 1) == [(ARANDELA, 48)]
    assert articulos_mas_recibidos(resumen, 5) == [(ARANDELA, 48), (TORNILLO, 25)]


@pytest.mark.lento
def test_un_lote_grande_se_procesa_entero(tmp_path: Path) -> None:
    ruta = tmp_path / "lote.jsonl"
    cada = {0: INVALIDO, 1: CORTADO}
    ruta.write_text(
        "\n".join(cada.get(numero % 1000, VALIDO) for numero in range(200_000)), encoding="utf-8"
    )

    resumen = resumir(leer_albaranes(leer_lineas(ruta)))

    assert resumen.validos == 199_600
    assert len(resumen.errores) == 400
