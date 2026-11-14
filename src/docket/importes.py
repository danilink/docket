"""Cálculos con importes. Los importes son Decimal, nunca float."""

from decimal import ROUND_HALF_UP, Decimal

CENTIMO = Decimal("0.01")


def con_iva(base: Decimal, tipo: Decimal) -> Decimal:
    """Importe con IVA, redondeado al céntimo. `tipo` es una fracción: 0.21 para el 21 %."""
    return (base * (1 + tipo)).quantize(CENTIMO, rounding=ROUND_HALF_UP)
