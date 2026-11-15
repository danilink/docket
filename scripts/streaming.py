"""A reply written as it arrives, and how long it took.

Usage: uv run python scripts/streaming.py
       uv run python scripts/streaming.py "Explica qué es una factura."
"""

import asyncio
import sys

from docket.llm import converse_streaming, create_client, output_speed, usage_of
from docket.settings import Settings


def write(chunk: str) -> None:
    print(chunk, end="", flush=True)


async def main() -> None:
    settings = Settings()
    client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=settings.timeout
    )
    question = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "Explica en unas 100 palabras qué es un albarán y para qué sirve en un almacén."
    )

    message, timings = await converse_streaming(
        client,
        settings.model,
        [{"role": "user", "content": question}],
        max_tokens=400,
        think=settings.think,
        on_text=write,
    )

    def seconds(value: float | None) -> str:
        return "never" if value is None else f"{value:.2f} s"

    speed = output_speed(usage_of(message), timings)
    print()
    print()
    print(
        f"first token: {seconds(timings.first_token)} · "
        f"first text: {seconds(timings.first_text)} · total: {timings.total:.1f} s"
    )
    print(
        f"output: {usage_of(message).output} tokens"
        f"{'' if speed is None else f' at {speed:.0f} tokens/s'} · reason: {message.stop_reason}"
    )


if __name__ == "__main__":
    asyncio.run(main())
