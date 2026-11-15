"""What extracting a delivery note would cost with each model, from the real usage.

Usage: uv run python scripts/cost_per_delivery_note.py
"""

import asyncio

from docket.cost import PRICES, cost
from docket.llm import ask, create_client, text_of, usage_of
from docket.settings import Settings

DELIVERY_NOTE = """Extrae los datos de este albarán como JSON con las claves "reference" (texto) y
"lines" (lista de objetos con "sku" y "quantity"). Responde solo con el JSON.

ALBARÁN N.º ALB-7731
Suministros Industriales del Norte, S.L.
- 20 unidades de screw-m6
- 48 unidades de washer-8
- 30 unidades de nut-m6"""

BATCH = 10_000


async def main() -> None:
    settings = Settings()
    client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=settings.timeout
    )
    reply = await ask(client, settings.model, DELIVERY_NOTE, max_tokens=1500, think=settings.think)
    usage = usage_of(reply)

    print(text_of(reply).strip())
    print()
    print(f"Measured usage: {usage.input} input tokens and {usage.output} output tokens")
    print()
    print(f"{'Model':<20} {'Per note':>14} {f'Per {BATCH:,} notes':>24}")
    for model, pricing in PRICES.items():
        one = cost(usage, pricing)
        print(f"{model:<20} {one:>14.6f} $ {one * BATCH:>22.2f} $")
    print()
    output_share = usage.output * PRICES["claude-opus-5-5"].output
    total_share = output_share + usage.input * PRICES["claude-opus-5-5"].input
    print(f"With Claude Opus 5.5, output is {output_share / total_share:.0%} of the cost.")


if __name__ == "__main__":
    asyncio.run(main())
