import httpx2

from docket.cost import NOTHING, Spend, Usage
from docket.metering import Meter, usage_in

REPLY: dict[str, object] = {
    "type": "message",
    "usage": {"input_tokens": 120, "output_tokens": 30},
}


def test_the_usage_of_a_reply() -> None:
    assert usage_in(REPLY) == Usage(120, 30)


def test_the_tokens_read_from_the_cache_are_counted_apart() -> None:
    reply = {"usage": {"input_tokens": 455, "output_tokens": 40, "cache_read_input_tokens": 220}}

    assert usage_in(reply) == Usage(455, 40, cached=220)


def test_a_body_without_usage_has_none() -> None:
    assert usage_in({"type": "error", "error": {"message": "overloaded"}}) is None


async def test_the_meter_adds_up_every_reply_and_starts_again() -> None:
    meter = Meter()
    replies = iter([httpx2.Response(200, json=REPLY), httpx2.Response(529, text="overloaded")])
    transport = httpx2.MockTransport(lambda request: next(replies))
    async with meter.client(transport=transport) as client:
        await client.post("http://model/v1/messages")
        await client.post("http://model/v1/messages")

    assert meter.take() == Spend(calls=2, usage=Usage(120, 30))
    assert meter.take() == NOTHING
