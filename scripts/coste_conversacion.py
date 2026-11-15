"""Cómo crece el coste de una conversación, con y sin recortar el historial.

Uso: uv run python scripts/coste_conversacion.py
"""

import asyncio

from anthropic.types import MessageParam

from docket.ajustes import Ajustes
from docket.coste import TARIFAS, Consumo, coste, total
from docket.llm import consumo_de, continuar, conversar, crear_cliente, recortar

SISTEMA = "Eres el asistente de un almacén. Respondes en una sola frase."
TURNOS = 10
TARIFA = TARIFAS["claude-opus-5-5"]


async def conversacion(turnos_conservados: int | None) -> list[Consumo]:
    ajustes = Ajustes()
    cliente = crear_cliente(
        ajustes.modelo_url, ajustes.modelo_clave.get_secret_value(), plazo=ajustes.plazo
    )
    historial: list[MessageParam] = [{"role": "user", "content": "Pregunta 1: ¿qué es un albarán?"}]
    consumos: list[Consumo] = []
    for numero in range(2, TURNOS + 2):
        enviado = (
            historial if turnos_conservados is None else recortar(historial, turnos_conservados)
        )
        respuesta = await conversar(
            cliente, ajustes.modelo, enviado, max_tokens=40, sistema=SISTEMA
        )
        consumos.append(consumo_de(respuesta))
        historial = continuar(
            historial, respuesta, f"Pregunta {numero}: ¿y otro documento de compra?"
        )
    return consumos


async def main() -> None:
    for nombre, conservados in (("Historial completo", None), ("Recortado a 2 turnos", 2)):
        consumos = await conversacion(conservados)
        print(nombre)
        acumulado: list[Consumo] = []
        for numero, consumo in enumerate(consumos, start=1):
            acumulado.append(consumo)
            gastado = coste(total(acumulado), TARIFA)
            print(f"  turno {numero:>2}: entrada {consumo.entrada:>4} · acumulado {gastado:.6f} $")
        print()


if __name__ == "__main__":
    asyncio.run(main())
