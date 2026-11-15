"""Cuánto costaría extraer un albarán con cada modelo, a partir del consumo real.

Uso: uv run python scripts/coste_por_albaran.py
"""

import asyncio

from docket.ajustes import Ajustes
from docket.coste import TARIFAS, coste
from docket.llm import consumo_de, crear_cliente, preguntar, texto_de

ALBARAN = """Extrae los datos de este albarán como JSON con las claves "referencia" (texto) y
"lineas" (lista de objetos con "articulo" y "cantidad"). Responde solo con el JSON.

ALBARÁN N.º ALB-7731
Suministros Industriales del Norte, S.L.
- 20 unidades de tornillo-m6
- 48 unidades de arandela-8
- 30 unidades de tuerca-m6"""

LOTE = 10_000


async def main() -> None:
    ajustes = Ajustes()
    cliente = crear_cliente(
        ajustes.modelo_url, ajustes.modelo_clave.get_secret_value(), plazo=ajustes.plazo
    )
    respuesta = await preguntar(
        cliente, ajustes.modelo, ALBARAN, max_tokens=1500, razonar=ajustes.razonar
    )
    consumo = consumo_de(respuesta)

    print(texto_de(respuesta).strip())
    print()
    print(f"Consumo medido: {consumo.entrada} tokens de entrada y {consumo.salida} de salida")
    print()
    print(f"{'Modelo':<20} {'Por albarán':>14} {f'Por {LOTE:,} albaranes'.replace(',', '.'):>24}")
    for modelo, tarifa in TARIFAS.items():
        uno = coste(consumo, tarifa)
        print(f"{modelo:<20} {uno:>14.6f} $ {uno * LOTE:>22.2f} $")
    print()
    parte_salida = consumo.salida * TARIFAS["claude-opus-5-5"].salida
    parte_total = parte_salida + consumo.entrada * TARIFAS["claude-opus-5-5"].entrada
    print(f"Con Claude Opus 5.5, la salida es el {parte_salida / parte_total:.0%} del coste.")


if __name__ == "__main__":
    asyncio.run(main())
