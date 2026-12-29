"""The first call to the model from Docket.

Usage: uv run python scripts/first_call.py
       uv run python scripts/first_call.py "¿Qué es un albarán?"
"""

import asyncio
import sys

from docket.llm import ask, create_client, text_of
from docket.settings import Settings


async def main() -> None:
    settings = Settings()
    client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=settings.timeout
    )

    question = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "Se pidieron 50 arandelas y llegaron 48. ¿Cuántas faltan? Responde en una frase."
    )
    message = await ask(client, settings.model, question, max_tokens=100, think=settings.think)

    print(text_of(message))
    print()
    print(message.model_dump_json(indent=2))


if __name__ == "__main__":
    asyncio.run(main())
