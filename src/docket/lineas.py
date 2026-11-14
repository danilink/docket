"""Operaciones sobre las cantidades de un pedido y de un albarán."""

from collections.abc import Mapping, Sequence


def registrar_entrega(pendiente: Mapping[str, int], articulo: str, cantidad: int) -> dict[str, int]:
    """Devuelve lo que queda pendiente tras recibir `cantidad` unidades de `articulo`."""
    return {**pendiente, articulo: pendiente[articulo] - cantidad}


def anotar_discrepancia(articulo: str, discrepancias: Sequence[str] = ()) -> list[str]:
    """Devuelve las discrepancias con `articulo` añadido al final."""
    return [*discrepancias, articulo]


def cantidad_recibida(albaran: Mapping[str, int], articulo: str) -> int | None:
    """Unidades de `articulo` que figuran en el albarán, o None si no figura."""
    return albaran.get(articulo)


def estado_entrega(albaran: Mapping[str, int], articulo: str) -> str:
    recibido = cantidad_recibida(albaran, articulo)
    if recibido is None:
        return "no figura en el albarán"
    return f"recibidas {recibido} unidades"


def fusionar_albaranes(primero: Mapping[str, int], segundo: Mapping[str, int]) -> dict[str, int]:
    """Suma las cantidades de dos entregas parciales del mismo pedido."""
    total = dict(primero)
    for articulo, cantidad in segundo.items():
        total[articulo] = total.get(articulo, 0) + cantidad
    return total


def articulos_pendientes(pedido: Mapping[str, int], albaran: Mapping[str, int]) -> list[str]:
    """Artículos de los que se ha recibido menos de lo pedido."""
    return [articulo for articulo, pedida in pedido.items() if albaran.get(articulo, 0) < pedida]
