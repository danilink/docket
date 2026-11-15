"""Lo que cuesta una llamada a un modelo de lenguaje.

Los proveedores de pago cobran por token de entrada y por token de salida, con
precios distintos. Aquí se calcula ese coste con Decimal, como cualquier importe.
Este módulo no sabe nada del SDK: recibe el consumo ya traducido.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal

UN_MILLON = Decimal(1_000_000)


@dataclass(frozen=True, slots=True)
class Consumo:
    """Tokens que gastó una llamada."""

    entrada: int
    salida: int

    def __add__(self, otro: "Consumo") -> "Consumo":
        return Consumo(self.entrada + otro.entrada, self.salida + otro.salida)


@dataclass(frozen=True, slots=True)
class Tarifa:
    """Precio en dólares por millón de tokens, como lo publican los proveedores."""

    entrada: Decimal
    salida: Decimal


# Precios publicados por Anthropic, en dólares por millón de tokens, a 2026-11-15.
# Cambian: compruébalos en la página de precios del proveedor antes de usarlos.
TARIFAS: Mapping[str, Tarifa] = {
    "lfm3:1.7b-q4_K_M": Tarifa(Decimal("0"), Decimal("0")),
    "claude-haiku-5-5": Tarifa(Decimal("0.10"), Decimal("0.50")),
    "claude-sonnet-5-5": Tarifa(Decimal("2"), Decimal("10")),
    "claude-opus-5-5": Tarifa(Decimal("4"), Decimal("20")),
}


def tarifa_de(modelo: str) -> Tarifa | None:
    """La tarifa de un modelo, o None si no está en la tabla."""
    return TARIFAS.get(modelo)


def coste(consumo: Consumo, tarifa: Tarifa) -> Decimal:
    """Dólares que cuesta un consumo, sin redondear."""
    return (consumo.entrada * tarifa.entrada + consumo.salida * tarifa.salida) / UN_MILLON


def total(consumos: Iterable[Consumo]) -> Consumo:
    """La suma de varios consumos, por ejemplo los turnos de una conversación."""
    acumulado = Consumo(0, 0)
    for consumo in consumos:
        acumulado += consumo
    return acumulado
