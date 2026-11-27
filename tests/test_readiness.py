import asyncio
from pathlib import Path

import httpx2
import pytest
from httpx import ASGITransport, AsyncClient

from docket.api.app import create_app
from docket.readiness import (
    CANARY_READING,
    Check,
    ConfigurationError,
    canary,
    collector,
    keep_checking,
    production_problems,
    ready,
    weights_check,
    writable,
)
from docket.settings import Settings
from docket.versions import ExtractorVersion
from tests.doubles import FixedExtractor, ScriptedViewer, never

RIGHT = CANARY_READING.model_dump_json()
WRONG = '{"reference": "ALB-1000", "lines": [{"sku": "screw-m6", "quantity": 2}]}'


def production(settings: Settings, tmp_path: Path) -> Settings:
    return settings.model_copy(
        update={
            "profile": "production",
            "extractor": "tool",
            "check_log": tmp_path / "checks.jsonl",
            "pending_queue": tmp_path / "pending.jsonl",
            "otlp_endpoint": "http://127.0.0.1:4318",
            "breaker_failures": 5,
        }
    )


def test_production_asks_for_every_piece_of_the_chapter(settings: Settings) -> None:
    problems = production_problems(settings.model_copy(update={"breaker_failures": 0}))

    assert len(problems) == 5
    assert any("DOCKET_PENDING_QUEUE" in problem for problem in problems)


def test_a_complete_production_setting_has_no_problems(settings: Settings, tmp_path: Path) -> None:
    assert production_problems(production(settings, tmp_path)) == ()


def test_production_keeps_content_out_of_traces_and_wants_a_whole_shadow(
    settings: Settings, tmp_path: Path
) -> None:
    risky = production(settings, tmp_path).model_copy(
        update={"capture_content": "SPAN_ONLY", "shadow_model": "candidate"}
    )

    assert len(production_problems(risky)) == 2


def test_an_unfit_production_does_not_start(settings: Settings) -> None:
    with pytest.raises(ConfigurationError, match="not fit for production"):
        create_app(settings.model_copy(update={"profile": "production"}))


async def test_the_canary_must_be_read_right_and_accepted() -> None:
    assert (await canary(FixedExtractor(RIGHT), timeout=1, attempts=1)).ok
    wrong = await canary(FixedExtractor(WRONG), timeout=1, attempts=1)

    assert not wrong.ok
    assert wrong.detail == "to_review, not read right"


async def test_a_file_that_cannot_be_written_is_not_ready(tmp_path: Path) -> None:
    blocker = tmp_path / "a-file"
    blocker.write_text("")

    assert (await writable("check log", tmp_path / "logs" / "checks.jsonl")).ok
    assert not (await writable("check log", blocker / "checks.jsonl")).ok
    assert not (await writable("check log", None)).required


async def test_any_reply_from_the_collector_will_do() -> None:
    answering = httpx2.AsyncClient(transport=httpx2.MockTransport(lambda _: httpx2.Response(404)))

    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    silent = httpx2.AsyncClient(transport=httpx2.MockTransport(refuse))

    assert (await collector(answering, "http://127.0.0.1:4318")).ok
    assert not (await collector(silent, "http://127.0.0.1:4318")).ok


def test_unknown_weights_fail_and_no_weights_only_inform() -> None:
    version = ExtractorVersion("tool", "lfm3", {})

    assert weights_check(ExtractorVersion("tool", "lfm3", {}, "b36a103fe2f8")).ok
    assert not weights_check(ExtractorVersion("tool", "lfm3", {}, "unknown")).ok
    assert not weights_check(version).required


def test_ready_needs_every_required_check() -> None:
    assert ready([Check("a", True, ""), Check("b", False, "", required=False)])
    assert not ready([Check("a", True, ""), Check("b", False, "")])


async def test_before_the_canary_runs_the_installation_is_not_ready(settings: Settings) -> None:
    app = create_app(settings, FixedExtractor(RIGHT), viewer=ScriptedViewer([]))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://docket") as client:
        reply = await client.get("/ready")

    assert reply.status_code == 503
    assert reply.json()["checks"][0]["detail"].startswith("not run yet")


async def test_starting_the_app_reads_the_canary_and_makes_it_ready(settings: Settings) -> None:
    quiet = settings.model_copy(update={"model_provider": "anthropic"})
    app = create_app(quiet, FixedExtractor(RIGHT), viewer=ScriptedViewer([]))

    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://docket") as client,
    ):
        reply = await client.get("/ready")

    assert reply.status_code == 200
    assert reply.json()["ready"] is True


async def test_the_canary_is_read_again_until_cancelled() -> None:
    stored: list[Check] = []
    readings = iter([Check("canary", False, "to_review, not read right")])
    calls = 0

    async def sleep(seconds: float) -> None:
        nonlocal calls
        calls += 1
        if calls > 1:
            await never()

    async def run() -> Check:
        return next(readings)

    task = asyncio.create_task(keep_checking(run, stored.append, 60, sleep=sleep))
    for _ in range(5):
        await asyncio.sleep(0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert [check.ok for check in stored] == [False]


async def test_a_periodic_canary_stops_with_the_app(settings: Settings) -> None:
    quiet = settings.model_copy(update={"model_provider": "anthropic", "canary_every": 3600})
    app = create_app(quiet, FixedExtractor(RIGHT), viewer=ScriptedViewer([]))

    async with app.router.lifespan_context(app):
        assert app.state.canary.ok

    assert app.state.canary.ok
