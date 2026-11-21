"""Checks that the model really receives an image, with a question it cannot answer otherwise.

Usage: uv run python scripts/image_probe.py images/clean/table-with-signature.png

It sends only the image, without the document's text, through the Anthropic-compatible endpoint
and through Ollama's own /api/chat, and asks for the delivery note number. If both answer with
the number in the image, the image reached the model. The question is data: Spanish.
"""

import asyncio
import base64
import sys
import time
from pathlib import Path

import httpx2

from docket.images import load_image
from docket.llm import create_client, image_block, text_of, usage_of
from docket.settings import Settings

QUESTION = (
    "¿Qué número de albarán aparece en la imagen y qué artículo hay en la segunda línea de la "
    "tabla? Responde en una línea."
)


async def main() -> None:
    image = load_image(Path(sys.argv[1]))
    settings = Settings()
    client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=300, retries=0
    )

    start = time.perf_counter()
    reply = await client.messages.create(
        model=settings.vision_model,
        max_tokens=100,
        thinking={"type": "disabled"},
        messages=[
            {"role": "user", "content": [image_block(image), {"type": "text", "text": QUESTION}]}
        ],
    )
    seconds = time.perf_counter() - start
    print(f"anthropic endpoint {seconds:.1f}s {usage_of(reply)} | {text_of(reply)}")

    start = time.perf_counter()
    async with httpx2.AsyncClient(base_url=settings.model_url, timeout=300) as ollama:
        response = await ollama.post(
            "/api/chat",
            json={
                "model": settings.vision_model,
                "stream": False,
                "think": False,
                "options": {"num_predict": 100},
                "messages": [
                    {
                        "role": "user",
                        "content": QUESTION,
                        "images": [base64.b64encode(image.data).decode("ascii")],
                    }
                ],
            },
        )
    body = response.json()
    seconds = time.perf_counter() - start
    print(
        f"native {seconds:.1f}s prompt={body['prompt_eval_count']} out={body['eval_count']}"
        f" | {body['message']['content']}"
    )


if __name__ == "__main__":
    asyncio.run(main())
