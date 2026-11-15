"""A three-turn conversation, with system instructions.

Usage: uv run python scripts/conversation.py
"""

import asyncio

from anthropic.types import MessageParam

from docket.llm import continue_conversation, converse, create_client, text_of
from docket.settings import Settings

SYSTEM_PROMPT = "Eres el asistente de un almacén. Respondes en una sola frase, en español."
QUESTIONS = [
    "Me llamo Ana y trabajo con albaranes.",
    "Hoy han llegado 48 arandelas de las 50 pedidas.",
    "¿Cómo me llamo y cuántas arandelas faltan?",
]


async def main() -> None:
    settings = Settings()
    client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=settings.timeout
    )

    history: list[MessageParam] = [{"role": "user", "content": QUESTIONS[0]}]
    for number, following in enumerate([*QUESTIONS[1:], None], start=1):
        reply = await converse(
            client, settings.model, history, max_tokens=80, system_prompt=SYSTEM_PROMPT
        )
        usage = reply.usage
        print(f"Turn {number} · input {usage.input_tokens} · output {usage.output_tokens}")
        print(f"  {text_of(reply).strip()}")
        if following is not None:
            history = continue_conversation(history, reply, following)


if __name__ == "__main__":
    asyncio.run(main())
