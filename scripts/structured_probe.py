"""Checks which ways of asking for structured output the model server really honors.

Usage: uv run python scripts/structured_probe.py

It sends one delivery note three times with a schema no honest reply can match by chance
(the only SKU allowed is "zzz", the only quantity 999), and prints what comes back:

1. `output_config` on the Messages API, asking for a one-sentence summary instead of JSON.
2. A `strict` tool with that schema.
3. Ollama's own /api/chat with that schema in `format`.

If the reply follows the schema, the server enforces it; if it carries the real data, the
option was accepted and ignored. The document and the instruction are data: Spanish.
"""

import asyncio
import copy
import json
from pathlib import Path

import httpx2

from docket.documents import DeliveryNote
from docket.llm import create_client, text_of
from docket.settings import Settings

BENCH = Path(__file__).parent.parent / "bench" / "delivery-notes.json"
SUMMARY = "Resume el documento en una frase en español."


def impossible_schema() -> dict[str, object]:
    """The delivery note schema, with SKU and quantity narrowed to values no document has."""
    schema = copy.deepcopy(DeliveryNote.model_json_schema())
    line = schema["$defs"]["Line"]["properties"]
    line["sku"] = {"type": "string", "enum": ["zzz"]}
    line["quantity"] = {"type": "integer", "enum": [999]}
    return schema


async def main() -> None:
    settings = Settings()
    document = json.loads(BENCH.read_text(encoding="utf-8"))[1]["document"]
    schema = impossible_schema()
    client = create_client(
        settings.model_url, settings.model_key.get_secret_value(), timeout=150, retries=0
    )

    reply = await client.messages.create(
        model=settings.model,
        max_tokens=200,
        thinking={"type": "disabled"},
        system=SUMMARY,
        output_config={"format": {"type": "json_schema", "schema": schema}},
        messages=[{"role": "user", "content": document}],
    )
    print("1. output_config:", text_of(reply).strip()[:160], "\n")

    reply = await client.messages.create(
        model=settings.model,
        max_tokens=200,
        thinking={"type": "disabled"},
        tools=[
            {
                "name": "record_delivery_note",
                "description": "Records the delivery note read from the document.",
                "input_schema": schema,
                "strict": True,
            }
        ],
        messages=[{"role": "user", "content": document}],
    )
    calls = [block.input for block in reply.content if block.type == "tool_use"]
    print("2. strict tool:  ", json.dumps(calls, ensure_ascii=False)[:160], "\n")

    async with httpx2.AsyncClient(base_url=settings.model_url, timeout=150) as ollama:
        response = await ollama.post(
            "/api/chat",
            json={
                "model": settings.model,
                "messages": [{"role": "user", "content": document}],
                "format": schema,
                "stream": False,
                "think": False,
                "options": {"num_predict": 200},
            },
        )
    content = response.json()["message"]["content"]
    print("3. /api/chat:    ", " ".join(content.split())[:160])


if __name__ == "__main__":
    asyncio.run(main())
