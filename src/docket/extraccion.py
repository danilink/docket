"""Extracción concurrente de albaranes.

Leer un albarán de verdad exigirá una llamada a un modelo de lenguaje: lenta, y
casi toda de espera. Aquí está la maquinaria para atender muchas a la vez con un
límite, un plazo por llamada y sin perder el orden ni el número de línea.
"""

import asyncio
from collections.abc import AsyncGenerator, Iterable
from dataclasses import dataclass
from itertools import batched
from typing import Protocol

from docket.lote import ErrorLectura, Lectura, leer_albaran


class Extractor(Protocol):
    """Algo que convierte un documento en el JSON de un albarán, tardando lo que tarde."""

    async def __call__(self, texto: str) -> str: ...


@dataclass(frozen=True, slots=True)
class ExtractorSimulado:
    """Sustituto del modelo de lenguaje: espera `latencia` segundos y devuelve el texto."""

    latencia: float

    async def __call__(self, texto: str) -> str:
        await asyncio.sleep(self.latencia)
        return texto


async def extraer_albaran(
    extractor: Extractor, numero_linea: int, texto: str, *, plazo: float, intentos: int = 1
) -> Lectura:
    """Extrae y valida un albarán.

    Cada intento tiene `plazo` segundos. Si ninguno responde a tiempo, es un error.
    """
    for _ in range(intentos):
        try:
            async with asyncio.timeout(plazo):
                respuesta = await extractor(texto)
        except TimeoutError:
            continue
        return leer_albaran(numero_linea, respuesta)

    motivo = f"documento: sin respuesta en {plazo:g} s ({intentos} intentos)"
    return ErrorLectura(numero_linea, (motivo,))


async def extraer_lote(
    extractor: Extractor,
    lineas: Iterable[str],
    *,
    concurrencia: int,
    plazo: float,
    intentos: int = 1,
) -> AsyncGenerator[Lectura]:
    """Una lectura por línea, en el mismo orden, con `concurrencia` llamadas a la vez."""
    numeradas = enumerate(lineas, start=1)
    for tanda in batched(numeradas, concurrencia, strict=False):
        async with asyncio.TaskGroup() as grupo:
            tareas = [
                grupo.create_task(
                    extraer_albaran(extractor, numero, texto, plazo=plazo, intentos=intentos)
                )
                for numero, texto in tanda
            ]
        for tarea in tareas:
            yield tarea.result()
