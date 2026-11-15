"""La primera llamada al modelo desde Docket.

Uso: uv run python scripts/primera_llamada.py
     uv run python scripts/primera_llamada.py "¿Qué es un albarán?"
"""

import asyncio
import sys

from docket.ajustes import Ajustes
from docket.llm import crear_cliente, preguntar, texto_de


async def main() -> None:
    ajustes = Ajustes()
    cliente = crear_cliente(
        ajustes.modelo_url, ajustes.modelo_clave.get_secret_value(), plazo=ajustes.plazo
    )

    pregunta = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "Se pidieron 50 arandelas y llegaron 48. ¿Cuántas faltan? Responde en una frase."
    )
    mensaje = await preguntar(
        cliente, ajustes.modelo, pregunta, max_tokens=100, razonar=ajustes.razonar
    )

    print(texto_de(mensaje))
    print()
    print(mensaje.model_dump_json(indent=2))


if __name__ == "__main__":
    asyncio.run(main())
