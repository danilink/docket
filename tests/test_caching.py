import json

import httpx2
from anthropic import AsyncAnthropic

from docket.caching import CachingExtractor, CachingImageReader, first_difference
from docket.images import Image
from docket.llm import LlmToolExtractor, Unavailable
from tests.doubles import FailingExtractor, InstantExtractor, ScriptedViewer, model_reply


def test_two_bodies_that_differ_in_the_system_prompt_differ_there() -> None:
    first = {"model": "m", "system": "a", "messages": [{"role": "user", "content": "x"}]}
    second = {"model": "m", "system": "b", "messages": [{"role": "user", "content": "x"}]}

    assert first_difference(first, second) == "system"


def test_two_equal_bodies_have_no_difference() -> None:
    body = {"model": "m", "system": "a", "messages": [{"role": "user", "content": "x"}]}

    assert first_difference(body, dict(body)) is None


async def test_two_documents_only_differ_in_the_last_message() -> None:
    bodies: list[dict[str, object]] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(200, json=model_reply("{}"))

    client = AsyncAnthropic(
        base_url="http://model",
        api_key="test",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(answer)),
    )
    extractor = LlmToolExtractor(client, "m")

    await extractor("ALBARÁN ALB-1\n20 x nut-m6")
    await extractor("ALBARÁN ALB-2\n5 x washer-8")

    first, second = bodies
    assert first_difference(first, second) == "messages[0]"
    assert first_difference({**first, "messages": []}, {**second, "messages": []}) is None


async def test_a_text_read_before_is_answered_without_a_call() -> None:
    inner = InstantExtractor()
    cache = CachingExtractor(inner, version="v1")

    assert await cache("ALB-1") == await cache("ALB-1") == "ALB-1"
    assert inner.calls == ["ALB-1"]


async def test_a_failure_is_not_kept() -> None:
    inner = FailingExtractor([Unavailable("529: Overloaded")])
    cache = CachingExtractor(inner, version="v1")

    assert await cache("ALB-1") == Unavailable("529: Overloaded")
    assert await cache("ALB-1") == "ALB-1"
    assert inner.calls == 2


async def test_another_version_does_not_read_the_replies_of_the_old_one() -> None:
    inner = InstantExtractor()
    old = CachingExtractor(inner, version="v1")
    await old("ALB-1")

    new = CachingExtractor(inner, version="v2", replies=old.replies)
    await new("ALB-1")

    assert inner.calls == ["ALB-1", "ALB-1"]


async def test_the_oldest_reply_goes_when_the_cache_is_full() -> None:
    inner = InstantExtractor()
    cache = CachingExtractor(inner, version="v1", capacity=2)

    for text in ("a", "b", "c", "a"):
        await cache(text)

    assert inner.calls == ["a", "b", "c", "a"]


async def test_an_image_read_before_is_answered_without_a_call() -> None:
    viewer = ScriptedViewer(["ALB-1", "ALB-2"])
    cache = CachingImageReader(viewer, version="v1")
    photo, other = Image(b"photo", "image/png"), Image(b"other", "image/png")

    assert await cache.read_image(photo) == "ALB-1"
    assert await cache.read_image(photo) == "ALB-1"
    assert await cache.read_image(other) == "ALB-2"
    assert viewer.calls == 2


async def test_the_same_bytes_as_another_type_are_another_image() -> None:
    viewer = ScriptedViewer(["ALB-1", "ALB-2"])
    cache = CachingImageReader(viewer, version="v1")

    await cache.read_image(Image(b"same", "image/png"))
    await cache.read_image(Image(b"same", "image/jpeg"))

    assert viewer.calls == 2
