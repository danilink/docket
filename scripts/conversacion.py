"""Una conversación de tres turnos, con instrucciones de sistema.

Uso: uv run python scripts/conversacion.py
"""

import asyncio

from anthropic.types import MessageParam

from docket.ajustes import Ajustes
from docket.llm import continuar, conversar, crear_cliente, texto_de

SISTEMA = "Eres el asistente de un almacén. Respondes en una sola frase, en español."
PREGUNTAS = [
    "Me llamo Ana y trabajo con albaranes.",
    "Hoy han llegado 48 arandelas de las 50 pedidas.",
    "¿Cómo me llamo y cuántas arandelas faltan?",
]


async def main() -> None:
    ajustes = Ajustes()
    cliente = crear_cliente(
        ajustes.modelo_url, ajustes.modelo_clave.get_secret_value(), plazo=ajustes.plazo
    )

    historial: list[MessageParam] = [{"role": "user", "content": PREGUNTAS[0]}]
    for numero, siguiente in enumerate([*PREGUNTAS[1:], None], start=1):
        respuesta = await conversar(
            cliente, ajustes.modelo, historial, max_tokens=80, sistema=SISTEMA
        )
        uso = respuesta.usage
        print(f"Turno {numero} · entrada {uso.input_tokens} · salida {uso.output_tokens}")
        print(f"  {texto_de(respuesta).strip()}")
        if siguiente is not None:
            historial = continuar(historial, respuesta, siguiente)


if __name__ == "__main__":
    asyncio.run(main())
