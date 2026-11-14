"""Comparación de un pedido con su albarán."""

from dataclasses import dataclass

from docket.modelo import Albaran, Articulo, Pedido


@dataclass(frozen=True, slots=True)
class Cuadra:
    articulo: Articulo


@dataclass(frozen=True, slots=True)
class Faltan:
    articulo: Articulo
    unidades: int


@dataclass(frozen=True, slots=True)
class Sobran:
    articulo: Articulo
    unidades: int


@dataclass(frozen=True, slots=True)
class NoPedido:
    """Ha llegado un artículo que no estaba en el pedido."""

    articulo: Articulo
    unidades: int


type Resultado = Cuadra | Faltan | Sobran | NoPedido


def comparar_linea(articulo: Articulo, pedida: int, recibida: int) -> Resultado:
    """Compara las unidades pedidas de un artículo con las recibidas."""
    if recibida < pedida:
        return Faltan(articulo, pedida - recibida)
    if recibida > pedida:
        return Sobran(articulo, recibida - pedida)
    return Cuadra(articulo)


def describir(resultado: Resultado) -> str:
    match resultado:
        case Cuadra(articulo=articulo):
            return f"{articulo}: cuadra"
        case Faltan(articulo=articulo, unidades=unidades):
            return f"{articulo}: faltan {unidades}"
        case Sobran(articulo=articulo, unidades=unidades):
            return f"{articulo}: sobran {unidades}"
        case NoPedido(articulo=articulo, unidades=unidades):
            return f"{articulo}: {unidades} sin pedir"


def articulos_pendientes(pedido: Pedido, albaran: Albaran) -> list[Articulo]:
    """Artículos de los que se ha recibido menos de lo pedido."""
    recibido = {linea.articulo: linea.cantidad for linea in albaran.lineas}
    return [
        linea.articulo
        for linea in pedido.lineas
        if recibido.get(linea.articulo, 0) < linea.cantidad
    ]


def comparar(pedido: Pedido, albaran: Albaran) -> list[Resultado]:
    """Un resultado por artículo: primero los del pedido, después los que nadie pidió."""
    recibido = {linea.articulo: linea.cantidad for linea in albaran.lineas}
    pedidos = {linea.articulo for linea in pedido.lineas}

    del_pedido = [
        comparar_linea(linea.articulo, linea.cantidad, recibido.get(linea.articulo, 0))
        for linea in pedido.lineas
    ]
    sin_pedir = [
        NoPedido(linea.articulo, linea.cantidad)
        for linea in albaran.lineas
        if linea.articulo not in pedidos
    ]
    return [*del_pedido, *sin_pedir]
