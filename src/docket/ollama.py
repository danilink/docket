"""Ollama's own chat API, for the one thing its Anthropic-compatible endpoint does not do:
constraining the reply to a JSON schema while it is generated (lesson 3.3).

Ollama 0.40.16 ignores `output_config` on /v1/messages without an error, and accepts `strict`
tools without enforcing them. On /api/chat, `format` takes a JSON schema and the model can only
write text that matches it. This module is specific to Ollama; with Claude, the equivalent is
`output_config` on the Messages API.
"""

import base64
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import httpx2
from pydantic import BaseModel, ValidationError

from docket.documents import DeliveryNote
from docket.embeddings import Vector
from docket.history import Incident
from docket.images import Image
from docket.letters import Verdict
from docket.llm import (
    ANSWER_PROMPT,
    EXTRACTION_EXAMPLES,
    EXTRACTION_PROMPT,
    IMAGE_REQUEST,
    JUDGE_PROMPT,
    RETRYABLE_STATUS,
    CallFailure,
    Example,
    Rejected,
    Unavailable,
    few_shot,
)
from docket.rag import Answer, answer_schema, incidents_block, parse_answer
from docket.search import (
    RELEVANCE_PROMPT,
    RELEVANCE_SCHEMA,
    RERANK_PROMPT,
    parse_ranking,
    parse_relevance,
    rerank_schema,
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


def image_chat_request(
    model: str,
    system_prompt: str,
    image: Image,
    *,
    schema: Mapping[str, object],
    max_tokens: int,
) -> dict[str, object]:
    """The body of a /api/chat request that reads an image: Ollama takes it in base64 in the
    message's `images`, next to the text that says where the delivery note is."""
    picture = base64.b64encode(image.data).decode("ascii")
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": IMAGE_REQUEST, "images": [picture]},
        ],
        "format": dict(schema),
        "stream": False,
        "think": False,
        "options": {"num_predict": max_tokens},
    }


async def post_chat(
    client: httpx2.AsyncClient, body: Mapping[str, object], max_tokens: int
) -> str | CallFailure:
    """Sends a /api/chat request; HTTP failures become values, like the SDK's (lesson 1.6)."""
    try:
        response = await client.post("/api/chat", json=dict(body))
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
        return Rejected(f"output truncated at {max_tokens} tokens")
    return str(data["message"]["content"])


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
        return await post_chat(self.client, body, self.max_tokens)

    async def read_image(self, image: Image) -> str | CallFailure:
        """Extracts a delivery note from an image, with the reply bound to the schema too.

        The client's model must see images: with Ollama, `lfm3-vl:2b` (lesson 4.2 exercise).
        """
        body = image_chat_request(
            self.model,
            EXTRACTION_PROMPT,
            image,
            schema=DeliveryNote.model_json_schema(),
            max_tokens=self.max_tokens,
        )
        return await post_chat(self.client, body, self.max_tokens)


VERDICT_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["APRUEBA", "SUSPENDE"]},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "reason"],
    "additionalProperties": False,
}
"""The judge's answer, bound by Ollama's constrained generation (lesson 5.4). Asked for a line of
text, the small model echoed the facts it was given; with a tool, it rambled instead of calling
it. With the shape guaranteed, what is left to measure is its judgement."""


def parse_verdict(content: str) -> Verdict:
    """The judge's JSON as a verdict; anything unreadable is a fail, never a pass."""
    try:
        data = json.loads(content)
    except ValueError:
        return Verdict(False, "unreadable verdict")
    passes = data.get("verdict") == "APRUEBA"
    return Verdict(passes, "" if passes else str(data.get("reason", "")))


@dataclass(frozen=True, slots=True)
class OllamaLetterJudge:
    """Judges what code cannot check in a claim letter, with its verdict's shape guaranteed."""

    client: httpx2.AsyncClient
    model: str
    max_tokens: int = 200

    async def __call__(self, facts: str, letter: str) -> Verdict | CallFailure:
        safe = letter.replace("</carta>", "[/carta]")
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": JUDGE_PROMPT},
                {
                    "role": "user",
                    "content": f"Datos del abono: {facts}\n\n<carta>\n{safe}\n</carta>",
                },
            ],
            "format": VERDICT_SCHEMA,
            "stream": False,
            "think": False,
            "options": {"num_predict": self.max_tokens},
        }
        reply = await post_chat(self.client, body, self.max_tokens)
        if not isinstance(reply, str):
            return reply
        return parse_verdict(reply)


async def reachable(client: httpx2.AsyncClient) -> bool:
    """Whether a server answers at the client's base URL, whatever it answers (lesson 5.6
    exercise): a model that cannot be reached is not a change that broke every case."""
    try:
        await client.get("/")
    except httpx2.TransportError:
        return False
    return True


async def server_version(client: httpx2.AsyncClient) -> str | None:
    """The version of the Ollama server at the client's base URL, or None if it cannot be told
    (lesson 9.6 exercise). Between 0.40.16 and 0.40.18, Ollama gained a prefix cache, and the
    input tokens the Messages endpoint reports fell by three quarters: a cost measured on one
    version is not comparable with another."""
    try:
        response = await client.get("/api/version")
        body: object = response.json()
    except (httpx2.TransportError, ValueError):
        return None
    match body:
        case {"version": str(version)}:
            return f"ollama {version}"
        case _:
            return None


@dataclass(frozen=True, slots=True)
class OllamaEmbedder:
    """Turns texts into vectors with an Ollama embedding model, through /api/embed (lesson 7.1).

    It meets the `Embedder` protocol. One request for all the texts: the server embeds them
    together. HTTP failures become values, like every other call to the model.
    """

    client: httpx2.AsyncClient
    model: str

    async def embed(self, texts: Sequence[str]) -> tuple[Vector, ...] | CallFailure:
        try:
            response = await self.client.post(
                "/api/embed", json={"model": self.model, "input": list(texts)}
            )
        except httpx2.TimeoutException:
            return Unavailable("timeout")
        except httpx2.TransportError as error:
            return Unavailable(f"connection: {error}")
        if response.status_code in RETRYABLE_STATUS or response.status_code >= 500:
            return Unavailable(f"{response.status_code}: {response.text[:200]}")
        if response.status_code >= 400:
            return Rejected(f"{response.status_code}: {response.text[:200]}")
        vectors: list[list[float]] = response.json()["embeddings"]
        if len(vectors) != len(texts):
            return Rejected(f"{len(texts)} texts, {len(vectors)} embeddings")
        return tuple(tuple(vector) for vector in vectors)


@dataclass(frozen=True, slots=True)
class OllamaAnswerer:
    """Answers a question with the incidents retrieved for it, in a shape Ollama enforces and
    citing only those incidents (lesson 8.3)."""

    client: httpx2.AsyncClient
    model: str
    max_tokens: int = 400

    async def __call__(self, question: str, incidents: Sequence[Incident]) -> Answer | CallFailure:
        if not incidents:
            # Nothing to cite: the schema would allow no citation at all, and Ollama 0.40.26
            # rejects an empty enum with a 400. Nothing retrieved is "not found", without a call.
            return Answer(found=False, text="", citations=())
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": ANSWER_PROMPT},
                {
                    "role": "user",
                    "content": f"Pregunta: {question}\n\n{incidents_block(incidents)}",
                },
            ],
            "format": answer_schema([item.id for item in incidents]),
            "stream": False,
            "think": False,
            "options": {"num_predict": self.max_tokens},
        }
        reply = await post_chat(self.client, body, self.max_tokens)
        if not isinstance(reply, str):
            return reply
        return parse_answer(reply)


class _Model(BaseModel, frozen=True, extra="ignore"):
    name: str
    digest: str


class _Tags(BaseModel, frozen=True, extra="ignore"):
    models: tuple[_Model, ...] = ()


async def model_digests(client: httpx2.AsyncClient) -> dict[str, str] | None:
    """The digest of the weights behind each model name Ollama serves, or None if it cannot be
    told (lesson 11.3 exercise). A name can point to other weights tomorrow, like a Docker tag;
    the digest cannot. Names without a tag also answer to `name:latest`."""
    try:
        response = await client.get("/api/tags")
        tags = _Tags.model_validate_json(response.content)
    except (httpx2.TransportError, ValidationError):
        return None
    digests: dict[str, str] = {}
    for model in tags.models:
        digests[model.name] = model.digest[:12]
        if model.name.endswith(":latest"):
            digests[model.name.removesuffix(":latest")] = model.digest[:12]
    return digests


@dataclass(frozen=True, slots=True)
class OllamaReranker:
    """Reads the candidates with the question and keeps, in order, at most `keep` of those
    that are about it (lesson 9.7). One call for all of them: a listwise reranker. The reply
    can only name candidates, because Ollama enforces the schema."""

    client: httpx2.AsyncClient
    model: str
    keep: int = 5
    max_tokens: int = 300

    async def __call__(
        self, question: str, incidents: Sequence[Incident]
    ) -> list[str] | CallFailure:
        if not incidents:
            return []
        ids = [item.id for item in incidents]
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": RERANK_PROMPT},
                {
                    "role": "user",
                    "content": f"Pregunta: {question}\n\n{incidents_block(incidents)}",
                },
            ],
            "format": rerank_schema(ids),
            "stream": False,
            "think": False,
            "options": {"num_predict": self.max_tokens},
        }
        reply = await post_chat(self.client, body, self.max_tokens)
        if not isinstance(reply, str):
            return reply
        return parse_ranking(reply, ids, self.keep)


@dataclass(frozen=True, slots=True)
class OllamaRelevance:
    """Whether one incident is about a question: a yes or a no, in a shape Ollama enforces
    (lesson 9.7 exercise)."""

    client: httpx2.AsyncClient
    model: str
    max_tokens: int = 50

    async def __call__(self, question: str, incident: Incident) -> bool | CallFailure:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": RELEVANCE_PROMPT},
                {
                    "role": "user",
                    "content": f"Pregunta: {question}\n\n{incidents_block([incident])}",
                },
            ],
            "format": RELEVANCE_SCHEMA,
            "stream": False,
            "think": False,
            "options": {"num_predict": self.max_tokens},
        }
        reply = await post_chat(self.client, body, self.max_tokens)
        if not isinstance(reply, str):
            return reply
        return parse_relevance(reply)
