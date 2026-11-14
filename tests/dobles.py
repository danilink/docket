"""Dobles de pruebas del extractor. Ninguno espera de verdad: responden ya o nunca."""

import asyncio
from dataclasses import dataclass, field


async def nunca() -> None:
    """Espera que no termina. Solo sale de aquí si la cancelan."""
    await asyncio.Event().wait()


@dataclass
class ExtractorInmediato:
    """Devuelve el texto tal cual, cediendo el turno una vez."""

    llamadas: list[str] = field(default_factory=list[str])

    async def __call__(self, texto: str) -> str:
        self.llamadas.append(texto)
        await asyncio.sleep(0)
        return texto


@dataclass
class ExtractorQueNoResponde:
    """Las primeras `fallos` llamadas no responden nunca; las siguientes, al instante."""

    fallos: int
    llamadas: int = 0

    async def __call__(self, texto: str) -> str:
        self.llamadas += 1
        if self.llamadas <= self.fallos:
            await nunca()
        return texto


@dataclass
class ExtractorQueCuenta:
    """Apunta cuántas llamadas ha tenido en curso a la vez."""

    en_curso: int = 0
    maximo: int = 0

    async def __call__(self, texto: str) -> str:
        self.en_curso += 1
        self.maximo = max(self.maximo, self.en_curso)
        await asyncio.sleep(0)
        self.en_curso -= 1
        return texto


@dataclass
class DormirFalso:
    """Sustituye a `asyncio.sleep`: apunta cuánto le piden esperar y no espera."""

    esperas: list[float] = field(default_factory=list[float])

    async def __call__(self, segundos: float) -> None:
        self.esperas.append(segundos)
