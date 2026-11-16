"""Measures an extraction prompt against the real local model.

Usage: uv run python scripts/measure_prompt.py                      # the prompt in llm.py
       uv run python scripts/measure_prompt.py --prompt-file new.txt --runs 5

It runs the extractor on the same seven delivery notes, several times, and counts how
many replies validate and why the others fail. The documents are data: they stay in Spanish.
"""

import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

import docket.llm as llm
from docket.batch import ReadError, read_delivery_note
from docket.documents import DeliveryNote
from docket.llm import LlmExtractor, create_client
from docket.settings import Settings

DOCUMENTS: list[str] = [
    """FERRETERÍA DEL NORTE, S.L.
ALBARÁN N.º ALB-7731
Fecha: 12/03/2026
Cliente: Talleres Vega (PED-1042)

Cant.  Artículo
20     screw-m6
50     washer-8

Recibido conforme. Firma del transportista.""",
    """Albarán de entrega núm. ALB-0042 (copia para el cliente)
Proveedor: Suministros Ibéricos
Referencia de pedido del cliente: PED-9001

- 12 uds. de nut-m6
- 3 uds. de bracket-l

Observaciones: faltan 2 unidades de bracket-l, se servirán en el próximo envío.""",
    """DELIVERY NOTE / ALBARÁN
N.º: ALB-512        Pedido: PED-77
Transportista: SEUR

SKU          CANTIDAD   PRECIO
washer-8     100        0,12 €
screw-m6     40         0,35 €

Total mercancía: 26,00 €
Página 1 de 1""",
    """Albarán ALB-3
Almacén central, muelle 4.
Entregado a: Industrias Nova, S.A.

Se entregan cuarenta (40) unidades de nut-m6 y cinco (5) unidades de screw-m6.

Este documento no tiene valor de factura.""",
    """ALBARÁN DE SALIDA
Número de albarán: ALB-88215
Factura asociada: FAC-2201

Líneas:
  1. bracket-l ....... 7
  2. washer-8 ........ 7
  3. screw-m6 ....... 14

Gracias por su confianza.""",
    """Suministros Ibéricos, S.A.            ALBARÁN N.º   ALB-4410
---------------------------------------------------------------
Les adjuntamos el ALBARÁN N.º ALB-4410 correspondiente al pedido PED-22.

Artículos servidos:
screw-m6 ........ 15
nut-m6 .......... 15

Atentamente, el departamento de expediciones.""",
    """albarán de entrega
ref. albarán: alb-9 / ped-3

2 x bracket-l
6 x washer-8

* Mercancía revisada en el muelle. Cualquier incidencia, comuníquela en 48 h.""",
]


def diagnosis(text: str, reading: DeliveryNote | ReadError) -> str:
    """Why a reply failed, in the terms this task cares about."""
    if isinstance(reading, DeliveryNote):
        return "valid"
    stripped = text.strip()
    if not stripped.startswith("{"):
        return "text before the JSON"
    try:
        json.loads(stripped)
    except ValueError:
        decoder = json.JSONDecoder()
        try:
            _, end = decoder.raw_decode(stripped)
        except ValueError:
            return "not JSON"
        return f"text after the JSON {stripped[end:].strip()[:40]!r}"
    if any(error.startswith("reference") for error in reading.errors):
        return "bad reference"
    return "; ".join(reading.errors)[:60]


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-file", type=Path, help="a candidate prompt instead of llm.py's")
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()

    label = "llm.py"
    if args.prompt_file is not None:
        llm.EXTRACTION_PROMPT = args.prompt_file.read_text(encoding="utf-8").strip()
        label = str(args.prompt_file)

    settings = Settings()
    client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=150, retries=0
    )
    extractor = LlmExtractor(client, settings.model, think=settings.think)

    counts: Counter[str] = Counter()
    for run in range(1, args.runs + 1):
        for position, document in enumerate(DOCUMENTS, start=1):
            reply = await extractor(document)
            if not isinstance(reply, str):
                counts["call failed"] += 1
                print(f"run {run} doc {position}: call failed: {reply}", flush=True)
                continue
            reading = read_delivery_note(position, reply)
            verdict = diagnosis(reply, reading)
            counts[verdict] += 1
            shown = reply.strip().replace("\n", " ")[:110]
            print(f"run {run} doc {position}: {verdict:>18} | {shown}", flush=True)
            if run == 1:
                print(f"--- full reply doc {position} ---\n{reply}\n---", flush=True)

    total = sum(counts.values())
    print(f"\n{label}: {counts['valid']}/{total} valid", file=sys.stderr)
    for verdict, count in counts.most_common():
        print(f"  {verdict}: {count}", file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(main())
