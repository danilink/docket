import asyncio
from datetime import UTC, datetime
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from docket.api.app import create_app
from docket.batch import ReadError
from docket.documents import PurchaseOrder
from docket.extraction import extract_delivery_note
from docket.llm import Rejected, Unavailable
from docket.pending import PendingQueue
from docket.reliability import Breaker, GuardedExtractor
from docket.settings import Settings
from tests.doubles import FailingExtractor, FakeSleep, ScriptedViewer, UnresponsiveExtractor

AT = datetime(2026, 11, 27, 9, 0, tzinfo=UTC)
NOTE = '{"reference": "ALB-1", "lines": [{"sku": "screw-m6", "quantity": 20}]}'
ORDER = {"reference": "PED-1", "lines": [{"sku": "screw-m6", "quantity": 20}]}


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_the_breaker_opens_after_its_failures_and_tries_again_after_the_cooldown() -> None:
    clock = FakeClock()
    breaker = Breaker(failures_to_open=2, cooldown=30, clock=clock)

    breaker.failed()
    assert breaker.state == "closed"
    breaker.failed()
    assert breaker.state == "open"
    assert not breaker.allows()
    clock.now = 30
    assert breaker.state == "half_open"
    assert breaker.allows()


def test_a_failed_try_opens_it_again_and_a_good_one_closes_it() -> None:
    clock = FakeClock()
    breaker = Breaker(failures_to_open=1, cooldown=30, clock=clock)
    breaker.failed()
    clock.now = 30

    breaker.failed()
    assert breaker.state == "open"
    clock.now = 60
    breaker.succeeded()
    assert breaker.state == "closed"


async def test_while_open_the_model_is_not_called() -> None:
    model = FailingExtractor([Unavailable("down"), Unavailable("down")])
    guarded = GuardedExtractor(model, Breaker(2, 30, FakeClock()))

    await guarded("x")
    await guarded("x")
    reply = await guarded("x")

    assert model.calls == 2
    assert isinstance(reply, Unavailable)
    assert "circuit open" in reply.reason


async def test_a_model_that_answers_badly_has_answered() -> None:
    breaker = Breaker(1, 30, FakeClock())
    guarded = GuardedExtractor(FailingExtractor([Rejected("bad")]), breaker)

    await guarded("x")

    assert breaker.state == "closed"


async def test_a_call_cut_by_its_timeout_counts_and_its_cancellation_goes_on() -> None:
    breaker = Breaker(1, 30, FakeClock())
    guarded = GuardedExtractor(UnresponsiveExtractor(failures=1), breaker)

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.01):
            await guarded("x")

    assert breaker.state == "open"


async def test_a_note_the_model_never_read_is_retryable_and_a_rejected_one_is_not() -> None:
    model = FailingExtractor([Unavailable("down")] * 2)
    down = await extract_delivery_note(model, 1, NOTE, timeout=1, attempts=2, sleep=FakeSleep())
    bad = await extract_delivery_note(FailingExtractor([Rejected("bad")]), 1, NOTE, timeout=1)

    assert isinstance(down, ReadError)
    assert down.retryable
    assert isinstance(bad, ReadError)
    assert not bad.retryable


async def test_the_queue_keeps_a_note_until_it_is_resolved(tmp_path: Path) -> None:
    queue = PendingQueue(tmp_path / "pending.jsonl")
    order = PurchaseOrder.model_validate(ORDER)

    first = await queue.add("ALBARÁN ALB-1", order, AT)
    second = await queue.add("ALBARÁN ALB-2", order, AT)
    await queue.resolve(first, "accepted", AT)

    assert [note.id for note in await queue.waiting()] == [second]
    assert (await queue.waiting())[0].document == "ALBARÁN ALB-2"


async def test_a_note_the_model_did_not_read_is_queued_not_refused(
    settings: Settings, tmp_path: Path
) -> None:
    queue = PendingQueue(tmp_path / "pending.jsonl")
    app = create_app(
        settings, UnresponsiveExtractor(failures=99), viewer=ScriptedViewer([]), pending=queue
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://docket") as client:
        reply = await client.post("/delivery-notes/check", json={"document": NOTE, "order": ORDER})

    assert reply.status_code == 202
    body = reply.json()
    assert body["decision"] == "queued"
    (waiting,) = await queue.waiting()
    assert body["pending_id"] == waiting.id
    assert waiting.document == NOTE


async def test_without_a_queue_it_is_refused_as_before(settings: Settings) -> None:
    app = create_app(settings, UnresponsiveExtractor(failures=99), viewer=ScriptedViewer([]))

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://docket") as client:
        reply = await client.post("/delivery-notes/check", json={"document": NOTE, "order": ORDER})

    assert reply.status_code == 200
    assert reply.json()["decision"] == "refused"


async def test_an_open_circuit_gives_up_at_once_without_waiting_between_attempts() -> None:
    breaker = Breaker(1, 30, FakeClock())
    breaker.failed()
    sleep = FakeSleep()

    reading = await extract_delivery_note(
        GuardedExtractor(FailingExtractor([]), breaker), 1, NOTE, timeout=1, attempts=3, sleep=sleep
    )

    assert isinstance(reading, ReadError)
    assert reading.retryable
    assert sleep.waits == []


async def test_a_note_sent_again_while_it_waits_is_not_queued_twice(tmp_path: Path) -> None:
    queue = PendingQueue(tmp_path / "pending.jsonl")
    order = PurchaseOrder.model_validate(ORDER)

    first = await queue.add("ALBARÁN ALB-1", order, AT)
    again = await queue.add("ALBARÁN ALB-1", order, AT.replace(hour=10))

    assert again == first
    assert len(await queue.waiting()) == 1


async def test_once_resolved_the_same_note_may_wait_again(tmp_path: Path) -> None:
    queue = PendingQueue(tmp_path / "pending.jsonl")
    order = PurchaseOrder.model_validate(ORDER)
    first = await queue.add("ALBARÁN ALB-1", order, AT)
    await queue.resolve(first, "accepted", AT)

    await queue.add("ALBARÁN ALB-1", order, AT)

    assert len(await queue.waiting()) == 1
