"""Cálculos con importes."""


def con_iva(base: float, tipo: float) -> float:
    """Importe con IVA. `tipo` es una fracción: 0.21 para el 21 %."""
    return base * (1 + tipo)
