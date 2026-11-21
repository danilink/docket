"""Reads a delivery note from an image with the vision model, and says what it cost in time.

Usage: uv run python scripts/read_image.py images/clean/table-with-signature.png
       uv run python scripts/read_image.py images/clean/table-with-signature.png --max-width 450
"""

import argparse
import asyncio
import time
from pathlib import Path

from docket.batch import ReadError, read_delivery_note
from docket.images import fit_width, load_image, size_of
from docket.llm import (
    DELIVERY_NOTE_TOOL,
    LlmToolExtractor,
    Rejected,
    Unavailable,
    create_client,
    tool_input_of,
    usage_of,
)
from docket.settings import Settings


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--max-width", type=int, help="scale the image down before sending it")
    args = parser.parse_args()

    image = load_image(args.image)
    if args.max_width is not None:
        image = fit_width(image, args.max_width)
    settings = Settings()
    client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=300, retries=0
    )
    extractor = LlmToolExtractor(client, settings.vision_model)

    width, height = size_of(image)
    start = time.perf_counter()
    message = await extractor.ask_image(image)
    seconds = time.perf_counter() - start
    if isinstance(message, Unavailable | Rejected):
        print(f"call failed: {message}")
        return
    usage = usage_of(message)
    print(f"{width}x{height}: {usage.input} tokens in, {usage.output} out, {seconds:.1f} s")
    reply = tool_input_of(message, DELIVERY_NOTE_TOOL["name"])
    print(" ".join(reply.split()))
    reading = read_delivery_note(1, reply)
    print(f"invalid: {reading.errors}" if isinstance(reading, ReadError) else "valid")


if __name__ == "__main__":
    asyncio.run(main())
