"""Acceso al modelo de lenguaje.

Docket habla con el modelo a través del SDK de Anthropic. Por defecto apunta a
un modelo local servido con Ollama, que entiende el mismo formato de peticiones;
cambiando la dirección, el nombre del modelo y la clave, apunta a Claude.
"""

from anthropic import AsyncAnthropic
from anthropic.types import Message, ThinkingConfigParam


def crear_cliente(url: str, clave: str, *, plazo: float) -> AsyncAnthropic:
    """Construye el cliente. Se crea una vez, en el borde, y se reutiliza."""
    return AsyncAnthropic(base_url=url, api_key=clave, timeout=plazo)


def configurar_razonamiento(razonar: bool) -> ThinkingConfigParam:
    """El parámetro `thinking` de una petición, según se quiera que el modelo razone o no."""
    return {"type": "adaptive"} if razonar else {"type": "disabled"}


async def preguntar(
    cliente: AsyncAnthropic,
    modelo: str,
    texto: str,
    *,
    max_tokens: int,
    razonar: bool = False,
) -> Message:
    """Envía un único mensaje de usuario y devuelve la respuesta completa del modelo."""
    return await cliente.messages.create(
        model=modelo,
        max_tokens=max_tokens,
        thinking=configurar_razonamiento(razonar),
        messages=[{"role": "user", "content": texto}],
    )


def texto_de(mensaje: Message) -> str:
    """El texto de una respuesta: la unión de sus bloques de tipo texto."""
    return "".join(bloque.text for bloque in mensaje.content if bloque.type == "text")


def cortada(mensaje: Message) -> bool:
    """Si la respuesta se detuvo por el límite de salida, y no porque el modelo terminara."""
    return mensaje.stop_reason == "max_tokens"
