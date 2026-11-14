"""Lo que entra y sale por HTTP. Son modelos del borde, no del dominio."""

from typing import Literal

from pydantic import BaseModel, Field

from docket.comparacion import Cuadra, Faltan, NoPedido, Resultado, Sobran
from docket.modelo import Albaran, Articulo, Pedido


class ComparacionEntrada(BaseModel, frozen=True, extra="forbid"):
    pedido: Pedido
    albaran: Albaran


class LineaComparada(BaseModel, frozen=True):
    articulo: Articulo
    resultado: Literal["cuadra", "faltan", "sobran", "no_pedido"]
    unidades: int


def a_linea_comparada(resultado: Resultado) -> LineaComparada:
    """Convierte un resultado del dominio en su forma pública."""
    match resultado:
        case Cuadra(articulo=articulo):
            return LineaComparada(articulo=articulo, resultado="cuadra", unidades=0)
        case Faltan(articulo=articulo, unidades=unidades):
            return LineaComparada(articulo=articulo, resultado="faltan", unidades=unidades)
        case Sobran(articulo=articulo, unidades=unidades):
            return LineaComparada(articulo=articulo, resultado="sobran", unidades=unidades)
        case NoPedido(articulo=articulo, unidades=unidades):
            return LineaComparada(articulo=articulo, resultado="no_pedido", unidades=unidades)


class Salud(BaseModel, frozen=True):
    estado: Literal["ok"]
    version: str


class ExtraccionEntrada(BaseModel, frozen=True, extra="forbid"):
    documentos: tuple[str, ...] = Field(min_length=1)


class DocumentoFallido(BaseModel, frozen=True):
    posicion: int
    """Posición del documento en la petición, empezando en 1."""
    errores: tuple[str, ...]


class ExtraccionSalida(BaseModel, frozen=True):
    albaranes: tuple[Albaran, ...]
    fallidos: tuple[DocumentoFallido, ...]
