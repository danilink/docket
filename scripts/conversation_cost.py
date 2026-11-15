"""How the cost of a conversation grows, with and without trimming the history.

Usage: uv run python scripts/conversation_cost.py
"""

import asyncio

from anthropic.types import MessageParam

from docket.cost import PRICES, Usage, cost, total
from docket.llm import continue_conversation, converse, create_client, trim, usage_of
from docket.settings import Settings

SYSTEM_PROMPT = "Eres el asistente de un almacén. Respondes en una sola frase."
TURNS = 10
PRICING = PRICES["claude-opus-5-5"]


async def conversation(kept_turns: int | None) -> list[Usage]:
    settings = Settings()
    client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=settings.timeout
    )
    history: list[MessageParam] = [{"role": "user", "content": "Pregunta 1: ¿qué es un albarán?"}]
    usages: list[Usage] = []
    for number in range(2, TURNS + 2):
        sent = history if kept_turns is None else trim(history, kept_turns)
        reply = await converse(
            client, settings.model, sent, max_tokens=40, system_prompt=SYSTEM_PROMPT
        )
        usages.append(usage_of(reply))
        history = continue_conversation(
            history, reply, f"Pregunta {number}: ¿y otro documento de compra?"
        )
    return usages


async def main() -> None:
    for name, kept in (("Full history", None), ("Trimmed to 2 turns", 2)):
        usages = await conversation(kept)
        print(name)
        accumulated: list[Usage] = []
        for number, usage in enumerate(usages, start=1):
            accumulated.append(usage)
            spent = cost(total(accumulated), PRICING)
            print(f"  turn {number:>2}: input {usage.input:>4} · accumulated {spent:.6f} $")
        print()


if __name__ == "__main__":
    asyncio.run(main())
