"""Extrae los primeros albaranes de albaranes.jsonl con un modelo simulado.

Uso: uv run python scripts/extraer_lote.py
"""

import asyncio
import time
from itertools import islice
from pathlib import Path

from docket.extraccion import ExtractorSimulado, extraer_lote
from docket.lote import leer_lineas, resumir_async

ALBARANES = 1000
LATENCIA = 0.05  # segundos por llamada; un modelo real tarda unas cuarenta veces más


async def main() -> None:
    extractor = ExtractorSimulado(latencia=LATENCIA)
    print(f"En serie serían {ALBARANES * LATENCIA:.0f} s")

    for concurrencia in (10, 100):
        lineas = islice(leer_lineas(Path("albaranes.jsonl")), ALBARANES)
        inicio = time.perf_counter()
        resumen = await resumir_async(
            extraer_lote(extractor, lineas, concurrencia=concurrencia, plazo=5)
        )
        tiempo = time.perf_counter() - inicio
        print(
            f"{concurrencia:>3} a la vez: {tiempo:.2f} s · "
            f"{resumen.validos} válidos, {len(resumen.errores)} con errores"
        )


if __name__ == "__main__":
    asyncio.run(main())
