"""Acceso al modelo de lenguaje.

Docket habla con el modelo a través del SDK de Anthropic. Por defecto apunta a
un modelo local servido con Ollama, que entiende el mismo formato de peticiones;
cambiando la dirección, el nombre del modelo y la clave, apunta a Claude.
"""

from collections.abc import Sequence
from itertools import pairwise

from anthropic import AsyncAnthropic, omit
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
