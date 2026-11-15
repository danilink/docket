from decimal import Decimal

from hypothesis import given
from hypothesis import strategies as st

from docket.coste import TARIFAS, Consumo, Tarifa, coste, tarifa_de, total

OPUS = TARIFAS["claude-opus-5-5"]


def test_coste_suma_la_entrada_y_la_salida_a_su_precio() -> None:
    # 113 x 4 $ + 87 x 20 $ = 2.192 $ por millón de tokens
    assert coste(Consumo(113, 87), OPUS) == Decimal("0.002192")


def test_un_modelo_local_no_cuesta_dinero() -> None:
    assert coste(Consumo(113, 87), TARIFAS["lfm3:1.7b-q4_K_M"]) == 0


def test_tarifa_de_un_modelo_conocido() -> None:
    assert tarifa_de("claude-opus-5-5") == OPUS


def test_tarifa_de_un_modelo_desconocido_es_none() -> None:
    assert tarifa_de("un-modelo-que-no-existe") is None


def test_total_suma_los_consumos() -> None:
    assert total([Consumo(48, 40), Consumo(113, 40), Consumo(178, 38)]) == Consumo(339, 118)


def test_total_de_nada_es_cero() -> None:
    assert total([]) == Consumo(0, 0)


tokens = st.integers(min_value=0, max_value=1_000_000)
consumos = st.builds(Consumo, tokens, tokens)
precios = st.decimals(min_value=0, max_value=100, places=2)
tarifas = st.builds(Tarifa, precios, precios)


@given(primero=consumos, segundo=consumos, tarifa=tarifas)
def test_el_coste_de_dos_llamadas_es_la_suma_de_sus_costes(
    primero: Consumo, segundo: Consumo, tarifa: Tarifa
) -> None:
    assert coste(primero + segundo, tarifa) == coste(primero, tarifa) + coste(segundo, tarifa)


@given(consumo=consumos, tarifa=tarifas)
def test_el_coste_nunca_es_negativo(consumo: Consumo, tarifa: Tarifa) -> None:
    assert coste(consumo, tarifa) >= 0
