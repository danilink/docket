"""Ollama's own chat API, for the one thing its Anthropic-compatible endpoint does not do:
constraining the reply to a JSON schema while it is generated (lesson 3.3).

Ollama 0.40.16 ignores `output_config` on /v1/messages without an error, and accepts `strict`
tools without enforcing them. On /api/chat, `format` takes a JSON schema and the model can only
write text that matches it. This module is specific to Ollama; with Claude, the equivalent is
`output_config` on the Messages API.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import httpx2

from docket.documents import DeliveryNote
from docket.llm import (
    EXTRACTION_EXAMPLES,
    EXTRACTION_PROMPT,
    RETRYABLE_STATUS,
    CallFailure,
    Example,
    Rejected,
    Unavailable,
    few_shot,
)


def chat_request(
    model: str,
    system_prompt: str,
    examples: Sequence[Example],
    text: str,
    *,
    schema: Mapping[str, object],
    max_tokens: int,
) -> dict[str, object]:
    """The body of a /api/chat request: no streaming, no thinking, the reply bound to `schema`."""
    messages: list[Mapping[str, object]] = [{"role": "system", "content": system_prompt}]
    messages.extend(few_shot(examples, text))
    return {
        "model": model,
        "messages": messages,
        "format": dict(schema),
        "stream": False,
        "think": False,
        "options": {"num_predict": max_tokens},
    }


@dataclass(frozen=True, slots=True)
class OllamaStructuredExtractor:
    """Extracts a delivery note with Ollama's schema-constrained generation.

    It meets the `Extractor` protocol. The client's base URL is Ollama's, without a path.
    """

    client: httpx2.AsyncClient
    model: str
    max_tokens: int = 300
    examples: Sequence[Example] = EXTRACTION_EXAMPLES

    async def __call__(self, text: str) -> str | CallFailure:
        body = chat_request(
            self.model,
            EXTRACTION_PROMPT,
            self.examples,
            text,
            schema=DeliveryNote.model_json_schema(),
            max_tokens=self.max_tokens,
        )
        try:
            response = await self.client.post("/api/chat", json=body)
        except httpx2.TimeoutException:
            return Unavailable("timeout")
        except httpx2.TransportError as error:
            return Unavailable(f"connection: {error}")
        if response.status_code in RETRYABLE_STATUS or response.status_code >= 500:
            return Unavailable(f"{response.status_code}: {response.text[:200]}")
        if response.status_code >= 400:
            return Rejected(f"{response.status_code}: {response.text[:200]}")
        data = response.json()
        if data.get("done_reason") == "length":
            return Rejected(f"output truncated at {self.max_tokens} tokens")
        return str(data["message"]["content"])
