"""Tests basados en propiedades: afirmaciones que deben cumplirse para cualquier dato."""

from decimal import Decimal

from hypothesis import given
from hypothesis import strategies as st

from docket.comparacion import Cuadra, comparar
from docket.importes import con_iva
from docket.lote import leer_albaranes, resumir
from docket.modelo import Albaran, Articulo, Linea, Pedido

importes = st.decimals(min_value=0, max_value=1_000_000, places=2)
tipos = st.sampled_from([Decimal("0"), Decimal("0.04"), Decimal("0.10"), Decimal("0.21")])

ARTICULOS = ["tornillo-m6", "arandela-8", "tuerca-m6", "perno-m8", "remache-4"]
cantidades_por_articulo = st.dictionaries(
    keys=st.sampled_from(ARTICULOS), values=st.integers(min_value=0, max_value=1000)
)


def lineas(cantidades: dict[str, int]) -> tuple[Linea, ...]:
    return tuple(
        Linea(articulo=Articulo(articulo), cantidad=cantidad)
        for articulo, cantidad in cantidades.items()
    )


@given(base=importes)
def test_con_iva_al_cero_no_cambia_el_importe(base: Decimal) -> None:
    assert con_iva(base, Decimal("0")) == base


@given(base=importes, tipo=tipos)
def test_con_iva_nunca_baja_el_importe_y_tiene_dos_decimales(base: Decimal, tipo: Decimal) -> None:
    resultado = con_iva(base, tipo)

    assert resultado >= base
    assert resultado == resultado.quantize(Decimal("0.01"))


@given(cantidades=cantidades_por_articulo)
def test_un_albaran_identico_al_pedido_cuadra_entero(cantidades: dict[str, int]) -> None:
    pedido = Pedido(referencia="PED-1", lineas=lineas(cantidades))
    albaran = Albaran(referencia="ALB-1", lineas=lineas(cantidades))

    assert comparar(pedido, albaran) == [Cuadra(linea.articulo) for linea in pedido.lineas]


@given(pedidas=cantidades_por_articulo, recibidas=cantidades_por_articulo)
def test_comparar_da_un_resultado_por_articulo(
    pedidas: dict[str, int], recibidas: dict[str, int]
) -> None:
    pedido = Pedido(referencia="PED-1", lineas=lineas(pedidas))
    albaran = Albaran(referencia="ALB-1", lineas=lineas(recibidas))

    resultados = comparar(pedido, albaran)

    assert sorted(resultado.articulo for resultado in resultados) == sorted(pedidas | recibidas)


VALIDO = '{"referencia": "alb-1", "lineas": [{"articulo": "tornillo-m6", "cantidad": 20}]}'
textos = st.lists(st.one_of(st.just(VALIDO), st.text(max_size=30)))


@given(lote=textos)
def test_resumir_no_pierde_ni_inventa_lecturas(lote: list[str]) -> None:
    resumen = resumir(leer_albaranes(lote))

    assert resumen.validos + len(resumen.errores) == len(lote)
