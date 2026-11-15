"""Una respuesta que se escribe según llega, y lo que tardó.

Uso: uv run python scripts/en_directo.py
     uv run python scripts/en_directo.py "Explica qué es una factura."
"""

import asyncio
import sys

from docket.ajustes import Ajustes
from docket.llm import consumo_de, conversar_en_directo, crear_cliente, velocidad


def escribir(fragmento: str) -> None:
    print(fragmento, end="", flush=True)


async def main() -> None:
    ajustes = Ajustes()
    cliente = crear_cliente(
        ajustes.modelo_url, ajustes.modelo_clave.get_secret_value(), plazo=ajustes.plazo
    )
    pregunta = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "Explica en unas 100 palabras qué es un albarán y para qué sirve en un almacén."
    )

    mensaje, tiempos = await conversar_en_directo(
        cliente,
        ajustes.modelo,
        [{"role": "user", "content": pregunta}],
        max_tokens=400,
        razonar=ajustes.razonar,
        al_recibir=escribir,
    )

    def segundos(valor: float | None) -> str:
        return "nunca" if valor is None else f"{valor:.2f} s"

    ritmo = velocidad(consumo_de(mensaje), tiempos)
    print()
    print()
    print(
        f"primer token: {segundos(tiempos.primer_token)} · "
        f"primer texto: {segundos(tiempos.primer_texto)} · total: {tiempos.total:.1f} s"
    )
    print(
        f"salida: {consumo_de(mensaje).salida} tokens"
        f"{'' if ritmo is None else f' a {ritmo:.0f} tokens/s'} · fin: {mensaje.stop_reason}"
    )


if __name__ == "__main__":
    asyncio.run(main())
