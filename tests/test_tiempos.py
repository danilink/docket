from collections.abc import AsyncIterator, Iterator

import pytest
from anthropic.lib.streaming import TextEvent
from anthropic.types import RawContentBlockDeltaEvent, TextDelta, ThinkingDelta

from docket.ajustes import Ajustes
from docket.coste import Consumo
from docket.llm import (
    Cronometro,
    Evento,
    Tiempos,
    conversar_en_directo,
    crear_cliente,
    recibir,
    texto_de,
    velocidad,
)


def reloj_falso(*instantes: float) -> Iterator[float]:
    """Un reloj que devuelve los instantes indicados, uno por llamada."""
    return iter(instantes)


def test_el_cronometro_mide_el_primer_token_el_primer_texto_y_el_total() -> None:
    instantes = reloj_falso(10.0, 10.4, 12.0)
    cronometro = Cronometro(lambda: next(instantes))

    cronometro.fragmento_recibido(es_texto=True)
    tiempos = cronometro.parar()

    assert tiempos.primer_token == pytest.approx(0.4)
    assert tiempos.primer_texto == pytest.approx(0.4)
    assert tiempos.total == pytest.approx(2.0)


def test_razonando_el_primer_texto_llega_despues_del_primer_token() -> None:
    instantes = reloj_falso(0.0, 0.3, 4.7, 5.0)
    cronometro = Cronometro(lambda: next(instantes))

    cronometro.fragmento_recibido(es_texto=False)
    cronometro.fragmento_recibido(es_texto=False)
    cronometro.fragmento_recibido(es_texto=True)
    cronometro.fragmento_recibido(es_texto=True)
    tiempos = cronometro.parar()

    assert tiempos.primer_token == pytest.approx(0.3)
    assert tiempos.primer_texto == pytest.approx(4.7)
    assert tiempos.total == pytest.approx(5.0)


def test_sin_fragmentos_no_hay_primer_token_ni_texto() -> None:
    instantes = reloj_falso(0.0, 3.0)
    cronometro = Cronometro(lambda: next(instantes))

    tiempos = cronometro.parar()

    assert tiempos.primer_token is None
    assert tiempos.primer_texto is None


async def flujo_falso(*eventos: Evento) -> AsyncIterator[Evento]:
    """Un flujo que entrega los eventos indicados al instante."""
    for evento in eventos:
        yield evento


def texto(fragmento: str) -> RawContentBlockDeltaEvent:
    return RawContentBlockDeltaEvent(
        type="content_block_delta", index=1, delta=TextDelta(type="text_delta", text=fragmento)
    )


def razonamiento(fragmento: str) -> RawContentBlockDeltaEvent:
    return RawContentBlockDeltaEvent(
        type="content_block_delta",
        index=0,
        delta=ThinkingDelta(type="thinking_delta", thinking=fragmento),
    )


async def test_recibir_entrega_el_texto_y_anota_los_tiempos() -> None:
    instantes = reloj_falso(0.0, 0.3, 4.7, 5.0)
    cronometro = Cronometro(lambda: next(instantes))
    fragmentos: list[str] = []

    await recibir(
        flujo_falso(
            razonamiento("Restar"),
            razonamiento(" 48 de 50."),
            texto("Faltan"),
            TextEvent(type="text", text="Faltan", snapshot="Faltan"),
            texto(" 2."),
            TextEvent(type="text", text=" 2.", snapshot="Faltan 2."),
        ),
        cronometro,
        fragmentos.append,
    )
    tiempos = cronometro.parar()

    assert fragmentos == ["Faltan", " 2."]
    assert tiempos.primer_token == pytest.approx(0.3)
    assert tiempos.primer_texto == pytest.approx(4.7)


@pytest.mark.parametrize(
    ("tiempos", "esperada"),
    [
        pytest.param(Tiempos(0.5, 0.5, 4.5), 30.0, id="generacion normal"),
        pytest.param(Tiempos(0.5, 4.0, 4.5), 30.0, id="razonando"),
        pytest.param(Tiempos(None, None, 3.0), None, id="sin fragmentos"),
        pytest.param(Tiempos(2.0, 2.0, 2.0), None, id="todo de golpe"),
    ],
)
def test_velocidad(tiempos: Tiempos, esperada: float | None) -> None:
    assert velocidad(Consumo(entrada=50, salida=120), tiempos) == esperada


@pytest.mark.modelo
async def test_los_fragmentos_forman_la_respuesta_completa(ajustes: Ajustes) -> None:
    cliente = crear_cliente(ajustes.modelo_url, ajustes.modelo_clave.get_secret_value(), plazo=60)
    fragmentos: list[str] = []

    mensaje, tiempos = await conversar_en_directo(
        cliente,
        ajustes.modelo,
        [{"role": "user", "content": "Explica qué es un albarán en dos frases."}],
        max_tokens=100,
        al_recibir=fragmentos.append,
    )

    assert len(fragmentos) > 1
    assert "".join(fragmentos) == texto_de(mensaje)
    assert tiempos.primer_token is not None
    assert tiempos.primer_texto is not None
    assert tiempos.primer_token <= tiempos.primer_texto < tiempos.total


@pytest.mark.modelo
async def test_en_directo_el_plazo_cuenta_entre_fragmentos(ajustes: Ajustes) -> None:
    cliente = crear_cliente(ajustes.modelo_url, ajustes.modelo_clave.get_secret_value(), plazo=2)

    mensaje, tiempos = await conversar_en_directo(
        cliente,
        ajustes.modelo,
        [{"role": "user", "content": "Explica en unas 150 palabras qué es un almacén."}],
        max_tokens=300,
    )

    assert tiempos.total > 2
    assert texto_de(mensaje) != ""
