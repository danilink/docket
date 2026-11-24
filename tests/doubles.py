"""Test doubles for the extractor. None really waits: they answer now or never."""

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import httpx2
from anthropic import AsyncAnthropic

from docket.catalog import CatalogItem
from docket.documents import Sku
from docket.embeddings import nearest
from docket.images import Image
from docket.llm import CallFailure
from docket.matching import Matched, Unsure


async def never() -> None:
    """A wait that never ends. It only leaves here if it is cancelled."""
    await asyncio.Event().wait()


@dataclass
class InstantExtractor:
    """Returns the text as is, yielding control once."""

    calls: list[str] = field(default_factory=list[str])

    async def __call__(self, text: str) -> str:
        self.calls.append(text)
        await asyncio.sleep(0)
        return text


@dataclass
class UnresponsiveExtractor:
    """The first `failures` calls never answer; the following ones, instantly."""

    failures: int
    calls: int = 0

    async def __call__(self, text: str) -> str:
        self.calls += 1
        if self.calls <= self.failures:
            await never()
        return text


@dataclass
class FailingExtractor:
    """Answers with the given failures, one per call, and then with the text."""

    failures: Sequence[CallFailure]
    calls: int = 0

    async def __call__(self, text: str) -> str | CallFailure:
        self.calls += 1
        if self.calls <= len(self.failures):
            return self.failures[self.calls - 1]
        return text


@dataclass
class CountingExtractor:
    """Records how many calls it has had in flight at once."""

    in_flight: int = 0
    maximum: int = 0

    async def __call__(self, text: str) -> str:
        self.in_flight += 1
        self.maximum = max(self.maximum, self.in_flight)
        await asyncio.sleep(0)
        self.in_flight -= 1
        return text


@dataclass
class FakeSleep:
    """Replaces `asyncio.sleep`: records how long it is asked to wait, and does not wait."""

    waits: list[float] = field(default_factory=list[float])

    async def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)


def fake_model(status: int, body: Mapping[str, object]) -> AsyncAnthropic:
    """A real SDK client whose server answers every request with `status` and `body`, instantly.

    The fake lives at the HTTP edge: the SDK runs its real code, request and parsing included.
    """

    def answer(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status, json=dict(body))

    return AsyncAnthropic(
        base_url="http://model",
        api_key="test",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(answer)),
    )


def model_reply(text: str, stop_reason: str = "end_turn") -> dict[str, object]:
    """The body of a model reply in the Messages API format."""
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "some-model",
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }


@dataclass
class ScriptedRepairer:
    """Answers each repair with the next scripted reply; `None` in the script never answers."""

    replies: Sequence[str | CallFailure | None]
    calls: list[tuple[str, tuple[str, ...]]] = field(
        default_factory=list[tuple[str, tuple[str, ...]]]
    )

    async def repair(self, text: str, reply: str, errors: Sequence[str]) -> str | CallFailure:
        self.calls.append((reply, tuple(errors)))
        answer = self.replies[len(self.calls) - 1]
        if answer is None:
            await never()
            raise AssertionError("unreachable: never() only ends by cancellation")
        return answer


@dataclass
class FixedExtractor:
    """Answers every document with the same reply, whatever it says."""

    reply: str
    calls: list[str] = field(default_factory=list[str])

    async def __call__(self, text: str) -> str:
        self.calls.append(text)
        return self.reply


@dataclass
class ScriptedViewer:
    """Reads images with the next scripted reply, one per call."""

    replies: Sequence[str | CallFailure]
    calls: int = 0
    images: list[Image] = field(default_factory=list[Image])

    async def read_image(self, image: Image) -> str | CallFailure:
        self.calls += 1
        self.images.append(image)
        return self.replies[self.calls - 1]


@dataclass
class TableEmbedder:
    """Embeds each text with the vector its table gives it; a text not in it, with zeros."""

    table: Mapping[str, tuple[float, ...]]
    calls: list[tuple[str, ...]] = field(default_factory=list[tuple[str, ...]])

    async def embed(self, texts: Sequence[str]) -> tuple[tuple[float, ...], ...]:
        self.calls.append(tuple(texts))
        return tuple(self.table.get(text, (0.0, 0.0)) for text in texts)


@dataclass
class MemoryStore:
    """A vector store in a dict, ranked with the same cosine as the real one."""

    rows: dict[tuple[str, str], tuple[tuple[float, ...], str]] = field(
        default_factory=dict[tuple[str, str], tuple[tuple[float, ...], str]]
    )

    async def save(
        self,
        items: Sequence[CatalogItem],
        vectors: Sequence[tuple[float, ...]],
        *,
        model: str,
        digests: Sequence[str],
    ) -> None:
        for item, vector, digest in zip(items, vectors, digests, strict=True):
            self.rows[(item.sku, model)] = (vector, digest)

    async def digests(self, *, model: str) -> dict[Sku, str]:
        return {
            Sku(sku): row[1] for (sku, row_model), row in self.rows.items() if row_model == model
        }

    async def nearest(
        self, vector: tuple[float, ...], *, model: str, k: int
    ) -> list[tuple[Sku, float]]:
        candidates = {
            sku: row[0] for (sku, row_model), row in self.rows.items() if row_model == model
        }
        return [(Sku(sku), similarity) for sku, similarity in nearest(vector, candidates, k)]


@dataclass
class TableMatcher:
    """Knows the SKUs of its catalog and answers each unknown text with its table's decision."""

    catalog: frozenset[str]
    table: Mapping[str, Matched | Unsure | CallFailure]
    asked: list[str] = field(default_factory=list[str])

    def knows(self, sku: Sku) -> bool:
        return sku in self.catalog

    async def match(self, text: str) -> Matched | Unsure | CallFailure:
        self.asked.append(text)
        return self.table[text]


@dataclass
class MemoryIncidents:
    """The incidents' vectors in a dict, ranked with the same cosine as the real index."""

    rows: dict[tuple[str, str], tuple[tuple[float, ...], str]] = field(
        default_factory=dict[tuple[str, str], tuple[tuple[float, ...], str]]
    )

    async def save(
        self,
        incidents: Sequence[str],
        vectors: Sequence[tuple[float, ...]],
        *,
        model: str,
        digests: Sequence[str],
    ) -> None:
        for incident, vector, digest in zip(incidents, vectors, digests, strict=True):
            self.rows[(incident, model)] = (vector, digest)

    async def digests(self, *, model: str) -> dict[str, str]:
        return {
            incident: row[1]
            for (incident, row_model), row in self.rows.items()
            if row_model == model
        }

    async def nearest(
        self, vector: tuple[float, ...], *, model: str, k: int
    ) -> list[tuple[str, float]]:
        candidates = {
            incident: row[0]
            for (incident, row_model), row in self.rows.items()
            if row_model == model
        }
        return nearest(vector, candidates, k)
