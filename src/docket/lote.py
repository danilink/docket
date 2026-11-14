"""Lectura de un lote de albaranes: un JSON por línea de texto.

Todo es perezoso: se lee, se valida y se resume albarán a albarán, sin cargar
el lote en memoria. Un albarán inválido no detiene a los demás.
"""

from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ValidationError

from docket.modelo import Albaran, Articulo


@dataclass(frozen=True, slots=True)
class ErrorLectura:
    """Un albarán que no se ha podido leer: dónde estaba y qué tenía mal."""

    numero_linea: int
    errores: tuple[str, ...]


type Lectura = Albaran | ErrorLectura


def leer_lineas(ruta: Path) -> Iterator[str]:
    """Las líneas no vacías de un fichero, de una en una."""
    with ruta.open(encoding="utf-8") as fichero:
        for linea in fichero:
            if linea.strip():
                yield linea


def leer_documento[T: BaseModel](
    modelo: type[T], numero_linea: int, texto: str
) -> T | ErrorLectura:
    """Convierte un texto JSON en un documento, o en el motivo por el que no lo es."""
    try:
        return modelo.model_validate_json(texto)
    except ValidationError as error:
        errores = tuple(
            f"{'.'.join(str(parte) for parte in fallo['loc']) or 'documento'}: {fallo['msg']}"
            for fallo in error.errors()
        )
        return ErrorLectura(numero_linea, errores)


def leer_documentos[T: BaseModel](
    modelo: type[T], lineas: Iterable[str]
) -> Iterator[T | ErrorLectura]:
    """Una lectura por cada línea, en el mismo orden."""
    for numero_linea, texto in enumerate(lineas, start=1):
        yield leer_documento(modelo, numero_linea, texto)


def leer_albaran(numero_linea: int, texto: str) -> Lectura:
    """Convierte un texto JSON en un albarán, o en el motivo por el que no lo es."""
    return leer_documento(Albaran, numero_linea, texto)


def leer_albaranes(lineas: Iterable[str]) -> Iterator[Lectura]:
    """Una lectura por cada línea, en el mismo orden."""
    return leer_documentos(Albaran, lineas)


@dataclass(frozen=True, slots=True)
class Resumen:
    validos: int
    errores: tuple[ErrorLectura, ...]
    unidades: dict[Articulo, int]


def resumir(lecturas: Iterable[Lectura]) -> Resumen:
    """Recorre las lecturas una sola vez y acumula el resumen del lote."""
    validos = 0
    errores: list[ErrorLectura] = []
    unidades: Counter[Articulo] = Counter()

    for lectura in lecturas:
        match lectura:
            case Albaran():
                validos += 1
                for linea in lectura.lineas:
                    unidades[linea.articulo] += linea.cantidad
            case ErrorLectura():
                errores.append(lectura)

    return Resumen(validos, tuple(errores), dict(unidades))


def articulos_mas_recibidos(resumen: Resumen, cuantos: int) -> list[tuple[Articulo, int]]:
    """Los `cuantos` artículos con más unidades recibidas, de mayor a menor."""
    return Counter(resumen.unidades).most_common(cuantos)
