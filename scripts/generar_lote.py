"""Genera albaranes.jsonl: 10.000 albaranes, uno por línea, con algunos inválidos.

Uso: uv run python scripts/generar_lote.py
"""

import json
from pathlib import Path

ARTICULOS = ("tornillo-m6", "arandela-8", "tuerca-m6")


def albaran(numero: int) -> str:
    if numero % 2500 == 0:
        return f'{{"referencia": "ALB-{numero}", "lineas": ['  # JSON cortado

    lineas: list[dict[str, object]] = [
        {"articulo": articulo, "cantidad": (numero * (posicion + 1)) % 60}
        for posicion, articulo in enumerate(ARTICULOS)
    ]
    if numero % 1000 == 0:
        lineas[1] = {**lineas[1], "cantidad": "muchas"}  # cantidad que no es un número
    return json.dumps({"referencia": f"alb-{numero}", "lineas": lineas})


def main() -> None:
    contenido = "\n".join(albaran(numero) for numero in range(1, 10_001))
    Path("albaranes.jsonl").write_text(contenido + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
