"""Los documentos del dominio: pedido, albarán y factura.

Son modelos de Pydantic: los datos llegan de fuera (JSON de un proveedor, la
salida de un modelo de lenguaje) y se validan al construirlos.
"""

from collections.abc import Callable, Iterable
from decimal import Decimal
from typing import Annotated, NewType, Protocol, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    Field,
    StringConstraints,
    model_validator,
)
from pydantic.alias_generators import to_camel

Articulo = NewType("Articulo", str)

# Tipos con restricciones: se definen una vez y se reutilizan en los modelos.
CodigoArticulo = Annotated[Articulo, StringConstraints(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")]
Cantidad = Annotated[int, Field(ge=0)]
Importe = Annotated[Decimal, Field(ge=0, max_digits=12, decimal_places=2)]


def _normalizar_referencia(valor: object) -> object:
    """Quita espacios y pasa a mayúsculas antes de validar: " ped-1042 " → "PED-1042"."""
    return valor.strip().upper() if isinstance(valor, str) else valor


RefPedido = Annotated[
    str, BeforeValidator(_normalizar_referencia), StringConstraints(pattern=r"^PED-\d+$")
]
RefAlbaran = Annotated[
    str, BeforeValidator(_normalizar_referencia), StringConstraints(pattern=r"^ALB-\d+$")
]
RefFactura = Annotated[
    str, BeforeValidator(_normalizar_referencia), StringConstraints(pattern=r"^FAC-\d+$")
]


class Linea(BaseModel, frozen=True, extra="forbid"):
    articulo: CodigoArticulo
    cantidad: Cantidad


def _sin_articulos_repetidos(lineas: tuple[Linea, ...]) -> tuple[Linea, ...]:
    articulos = [linea.articulo for linea in lineas]
    if len(articulos) != len(set(articulos)):
        raise ValueError("hay artículos repetidos")
    return lineas


Lineas = Annotated[tuple[Linea, ...], AfterValidator(_sin_articulos_repetidos)]


class Pedido(BaseModel, frozen=True, extra="forbid"):
    referencia: RefPedido
    lineas: Lineas


class Albaran(BaseModel, frozen=True, extra="forbid"):
    referencia: RefAlbaran
    lineas: Lineas


class LineaFactura(
    BaseModel, frozen=True, extra="forbid", alias_generator=to_camel, populate_by_name=True
):
    articulo: CodigoArticulo
    cantidad: Cantidad
    precio_unitario: Importe


class Factura(BaseModel, frozen=True, extra="forbid"):
    referencia: RefFactura
    lineas: tuple[LineaFactura, ...]
    total: Importe

    @model_validator(mode="after")
    def _el_total_cuadra(self) -> Self:
        suma = sum((linea.cantidad * linea.precio_unitario for linea in self.lineas), Decimal("0"))
        if suma != self.total:
            raise ValueError(f"el total declarado es {self.total} y las líneas suman {suma}")
        return self


class ConLineas(Protocol):
    """Cualquier documento que tenga líneas: un pedido o un albarán."""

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
