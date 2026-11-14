"""Los documentos del dominio: pedido y albarán."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import NewType, Protocol

Articulo = NewType("Articulo", str)


@dataclass(frozen=True, slots=True)
class Linea:
    articulo: Articulo
    cantidad: int


@dataclass(frozen=True, slots=True)
class Pedido:
    referencia: str
    lineas: tuple[Linea, ...]


@dataclass(frozen=True, slots=True)
class Albaran:
    referencia: str
    lineas: tuple[Linea, ...]


class ConLineas(Protocol):
    """Cualquier documento que tenga líneas: un pedido, un albarán, una factura."""

    @property
    def lineas(self) -> tuple[Linea, ...]: ...


def total_unidades(documento: ConLineas) -> int:
    return sum(linea.cantidad for linea in documento.lineas)


def primero[T](elementos: Iterable[T], cumple: Callable[[T], bool]) -> T | None:
    """Primer elemento que cumple la condición, o None si no hay ninguno."""
    for elemento in elementos:
        if cumple(elemento):
            return elemento
    return None
