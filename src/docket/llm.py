"""Acceso al modelo de lenguaje.

Docket habla con el modelo a través del SDK de Anthropic. Por defecto apunta a
un modelo local servido con Ollama, que entiende el mismo formato de peticiones;
cambiando la dirección, el nombre del modelo y la clave, apunta a Claude.
"""

import time
from collections.abc import AsyncIterable, Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise

from anthropic import AsyncAnthropic, omit
from anthropic.lib.streaming import ParsedMessageStreamEvent
from anthropic.types import Message, MessageParam, ThinkingConfigParam

from docket.coste import Consumo


def crear_cliente(url: str, clave: str, *, plazo: float) -> AsyncAnthropic:
    """Construye el cliente. Se crea una vez, en el borde, y se reutiliza."""
    return AsyncAnthropic(base_url=url, api_key=clave, timeout=plazo)


def configurar_razonamiento(razonar: bool) -> ThinkingConfigParam:
    """El parámetro `thinking` de una petición, según se quiera que el modelo razone o no."""
    return {"type": "adaptive"} if razonar else {"type": "disabled"}


def comprobar_turnos(historial: Sequence[MessageParam]) -> None:
    """Exige la forma que piden todos los proveedores: empieza y acaba el usuario, y alternan.

    Ollama acepta otras formas sin avisar; Claude las rechaza. Comprobarlo aquí hace
    que Docket se comporte igual con los dos. Una forma inválida es un error de
    programación, no un fallo esperable: por eso lanza.
    """
    if not historial:
        raise ValueError("la conversación está vacía")
    if historial[0]["role"] != "user":
        raise ValueError("la conversación debe empezar con un mensaje del usuario")
    for anterior, siguiente in pairwise(historial):
        if anterior["role"] == siguiente["role"]:
            raise ValueError(f"hay dos mensajes seguidos con el rol {siguiente['role']!r}")
    if historial[-1]["role"] != "user":
        raise ValueError("el último mensaje debe ser del usuario")


async def conversar(
    cliente: AsyncAnthropic,
    modelo: str,
    historial: Sequence[MessageParam],
    *,
    max_tokens: int,
    sistema: str | None = None,
    razonar: bool = False,
    paradas: Sequence[str] = (),
) -> Message:
    """Envía la conversación entera y devuelve la siguiente respuesta del modelo.

    El modelo no recuerda nada: cada llamada lleva el historial completo.
    """
    comprobar_turnos(historial)
    return await cliente.messages.create(
        model=modelo,
        max_tokens=max_tokens,
        system=sistema if sistema is not None else omit,
        thinking=configurar_razonamiento(razonar),
        stop_sequences=list(paradas) if paradas else omit,
        messages=list(historial),
    )


async def preguntar(
    cliente: AsyncAnthropic,
    modelo: str,
    texto: str,
    *,
    max_tokens: int,
    razonar: bool = False,
) -> Message:
    """Envía un único mensaje de usuario y devuelve la respuesta completa del modelo."""
    return await conversar(
        cliente,
        modelo,
        [{"role": "user", "content": texto}],
        max_tokens=max_tokens,
        razonar=razonar,
    )


def continuar(
    historial: Sequence[MessageParam], respuesta: Message, siguiente: str
) -> list[MessageParam]:
    """Una conversación nueva: la anterior, la respuesta del modelo y el siguiente mensaje."""
    return [
        *historial,
        {"role": "assistant", "content": respuesta.content},
        {"role": "user", "content": siguiente},
    ]


def recortar(historial: Sequence[MessageParam], turnos: int) -> list[MessageParam]:
    """Los últimos `turnos` mensajes del usuario, con las respuestas que hay entre ellos.

    El resultado sigue empezando y acabando con el usuario.
    """
    if turnos < 1:
        raise ValueError("hay que conservar al menos un turno")
    del_usuario = [
        posicion for posicion, mensaje in enumerate(historial) if mensaje["role"] == "user"
    ]
    if len(del_usuario) <= turnos:
        return list(historial)
    return list(historial[del_usuario[-turnos] :])


def texto_de(mensaje: Message) -> str:
    """El texto de una respuesta: la unión de sus bloques de tipo texto."""
    return "".join(bloque.text for bloque in mensaje.content if bloque.type == "text")


def cortada(mensaje: Message) -> bool:
    """Si la respuesta se detuvo por el límite de salida, y no porque el modelo terminara."""
    return mensaje.stop_reason == "max_tokens"


def consumo_de(mensaje: Message) -> Consumo:
    """El consumo de una respuesta, traducido a un tipo de Docket que no depende del SDK."""
    return Consumo(mensaje.usage.input_tokens, mensaje.usage.output_tokens)


type Reloj = Callable[[], float]
"""Una función que devuelve segundos. En producción, `time.perf_counter`."""


@dataclass(frozen=True, slots=True)
class Tiempos:
    """Lo que tardó una llamada, en segundos desde que se envió."""

    primer_token: float | None
    """Hasta el primer fragmento generado, de texto o de razonamiento."""

    primer_texto: float | None
    """Hasta el primer fragmento de texto visible. Razonando, llega después del primer token."""

    total: float
    """Hasta tener la respuesta completa."""


def velocidad(consumo: Consumo, tiempos: Tiempos) -> float | None:
    """Tokens de salida por segundo mientras se generaban, o None si no se puede saber."""
    if tiempos.primer_token is None or tiempos.total <= tiempos.primer_token:
        return None
    return consumo.salida / (tiempos.total - tiempos.primer_token)


class Cronometro:
    """Mide una llamada: cuándo llega el primer token, el primer texto y el final."""

    def __init__(self, reloj: Reloj = time.perf_counter) -> None:
        self._reloj = reloj
        self._inicio = reloj()
        self._primer_token: float | None = None
        self._primer_texto: float | None = None

    def fragmento_recibido(self, *, es_texto: bool) -> None:
        if self._primer_token is not None and (self._primer_texto is not None or not es_texto):
            return
        instante = self._reloj() - self._inicio
        if self._primer_token is None:
            self._primer_token = instante
        if es_texto and self._primer_texto is None:
            self._primer_texto = instante

    def parar(self) -> Tiempos:
        return Tiempos(self._primer_token, self._primer_texto, self._reloj() - self._inicio)


type Evento = ParsedMessageStreamEvent[None]
"""Un evento del flujo, tal como lo entrega el SDK."""


async def recibir(
    eventos: AsyncIterable[Evento],
    cronometro: Cronometro,
    al_recibir: Callable[[str], None],
) -> None:
    """Recorre los eventos de un flujo: anota los tiempos y entrega cada fragmento de texto."""
    async for evento in eventos:
        if evento.type != "content_block_delta":
            continue
        if evento.delta.type == "text_delta":
            cronometro.fragmento_recibido(es_texto=True)
            al_recibir(evento.delta.text)
        else:
            cronometro.fragmento_recibido(es_texto=False)


async def conversar_en_directo(
    cliente: AsyncAnthropic,
    modelo: str,
    historial: Sequence[MessageParam],
    *,
    max_tokens: int,
    sistema: str | None = None,
    razonar: bool = False,
    al_recibir: Callable[[str], None] = lambda _: None,
    reloj: Reloj = time.perf_counter,
) -> tuple[Message, Tiempos]:
    """Como `conversar`, pero recibe la respuesta en fragmentos según se genera.

    Cada fragmento de texto se entrega a `al_recibir` en cuanto llega. Devuelve la
    respuesta completa, igual que `conversar`, y lo que tardó.
    """
    comprobar_turnos(historial)
    cronometro = Cronometro(reloj)
    async with cliente.messages.stream(
        model=modelo,
        max_tokens=max_tokens,
        system=sistema if sistema is not None else omit,
        thinking=configurar_razonamiento(razonar),
        messages=list(historial),
    ) as flujo:
        await recibir(flujo, cronometro, al_recibir)
        mensaje = await flujo.get_final_message()
    return mensaje, cronometro.parar()
