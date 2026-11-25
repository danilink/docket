import json
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
import pytest
from mcp import Client
from mcp.types import TextContent

from docket.catalog_store import CatalogStore
from docket.claim_queue import ClaimQueue
from docket.history_store import HistoryStore
from docket.llm import ToolResult
from docket.mcp_server import INSTRUCTIONS, DocketTools, Opener, build_server, open_docket, queued
from docket.settings import Settings
from docket.tools import ClaimDesk
from tests.test_claim_desk import Records
from tests.test_history_store import HISTORY, TEST_DATABASE


class Calls:
    """Runners that record what they were asked and answer with it; `fail` answers an error."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, object]]] = []

    async def run(self, name: str, arguments: Mapping[str, object]) -> ToolResult:
        self.calls.append((name, dict(arguments)))
        if arguments.get("delivery_id") == "ALB-9":
            return ToolResult("there is no delivery note ALB-9", is_error=True)
        return ToolResult(json.dumps({"tool": name}), is_error=False)


def opener(calls: Calls, events: list[str] | None = None) -> Opener:
    @asynccontextmanager
    async def opened() -> AsyncGenerator[DocketTools]:
        if events is not None:
            events.append("opened")
        yield DocketTools(delivery=calls.run, history=calls.run, claims=calls.run)
        if events is not None:
            events.append("closed")

    return opened


def text(result: object) -> str:
    content = getattr(result, "content", [])
    return "\n".join(block.text for block in content if isinstance(block, TextContent))


async def test_the_server_offers_tools_that_read_and_one_that_proposes() -> None:
    async with Client(build_server(opener(Calls()))) as client:
        tools = (await client.list_tools()).tools

    assert [tool.name for tool in tools] == [
        "get_delivery",
        "get_order",
        "compare_delivery",
        "incidents_of",
        "served_units",
        "substitutions",
        "propose_claim",
    ]
    reading = [tool for tool in tools if tool.name != "propose_claim"]
    assert all(tool.annotations is not None and tool.annotations.read_only_hint for tool in reading)
    assert all("ctx" not in tool.input_schema["properties"] for tool in tools)


async def test_the_server_tells_the_client_what_it_is_for() -> None:
    async with Client(build_server(opener(Calls()))) as client:
        assert client.instructions == INSTRUCTIONS


async def test_a_call_runs_through_docket_s_runners() -> None:
    calls = Calls()

    async with Client(build_server(opener(calls))) as client:
        result = await client.call_tool("served_units", {"sku": "washer-8", "year": 2026})

    assert not result.is_error
    assert json.loads(text(result)) == {"tool": "served_units"}
    assert calls.calls == [("served_units", {"sku": "washer-8", "year": 2026})]


async def test_an_error_of_a_runner_is_an_error_result_the_model_can_read() -> None:
    async with Client(build_server(opener(Calls()))) as client:
        result = await client.call_tool("get_delivery", {"delivery_id": "ALB-9"})

    assert result.is_error
    assert "there is no delivery note ALB-9" in text(result)


async def test_arguments_that_do_not_fit_never_reach_the_runners() -> None:
    calls = Calls()

    async with Client(build_server(opener(calls))) as client:
        result = await client.call_tool("substitutions", {"year": "last"})

    assert result.is_error
    assert calls.calls == []


async def test_every_tool_reaches_its_runner() -> None:
    calls = Calls()
    arguments: dict[str, dict[str, object]] = {
        "get_delivery": {"delivery_id": "ALB-1"},
        "get_order": {"order_id": "PED-1"},
        "compare_delivery": {"delivery_id": "ALB-1"},
        "incidents_of": {"delivery_id": "ALB-1"},
        "served_units": {"sku": "washer-8", "year": 2026},
        "substitutions": {"year": 2026},
        "propose_claim": {"delivery_id": "ALB-1", "sku": "washer-8", "units": 12},
    }

    async with Client(build_server(opener(calls))) as client:
        for name, given in arguments.items():
            assert not (await client.call_tool(name, given)).is_error

    assert [name for name, _ in calls.calls] == list(arguments)


async def test_what_the_tools_need_is_opened_with_the_server_and_closed_after() -> None:
    events: list[str] = []

    async with Client(build_server(opener(Calls(), events))) as client:
        await client.list_tools()
        assert events == ["opened"]

    assert events == ["opened", "closed"]


async def test_proposing_says_it_writes_but_does_not_destroy() -> None:
    async with Client(build_server(opener(Calls()))) as client:
        [proposing] = [t for t in (await client.list_tools()).tools if t.name == "propose_claim"]

    assert proposing.annotations is not None
    assert proposing.annotations.read_only_hint is False
    assert proposing.annotations.destructive_hint is False
    assert proposing.annotations.idempotent_hint is True


async def test_nothing_that_approves_or_sends_is_offered() -> None:
    async with Client(build_server(opener(Calls()))) as client:
        names = {tool.name for tool in (await client.list_tools()).tools}

    assert not {name for name in names if "approve" in name or "send" in name}


async def test_a_claim_another_agent_proposes_waits_in_the_queue(tmp_path: Path) -> None:
    queue = ClaimQueue(tmp_path)
    run = queued(ClaimDesk(Records()), queue)

    fits = await run("propose_claim", {"delivery_id": "ALB-1", "sku": "washer-8", "units": 12})
    too_many = await run("propose_claim", {"delivery_id": "ALB-1", "sku": "washer-8", "units": 500})

    assert not fits.is_error
    assert too_many.is_error
    assert [proposal.claim.units for proposal in queue.proposals()] == [12]
    assert queue.approvals() == ()


@pytest.mark.integration
async def test_the_real_server_opens_postgres_and_proposes_into_the_queue(tmp_path: Path) -> None:
    async with await psycopg.AsyncConnection.connect(TEST_DATABASE, autocommit=True) as connection:
        await CatalogStore(connection).ensure_schema()
        store = HistoryStore(connection)
        await store.ensure_schema()
        await store.load(HISTORY)
    delivery = next(d for d in HISTORY.deliveries if d.lines != _ordered(d.order))
    settings = Settings(database_url=TEST_DATABASE)

    async with open_docket(settings, tmp_path)() as tools:
        seen = await tools.delivery("get_delivery", {"delivery_id": delivery.id})
        refused = await tools.claims(
            "propose_claim", {"delivery_id": delivery.id, "sku": "not-ordered", "units": 1}
        )

    assert json.loads(seen.content)["id"] == delivery.id
    assert refused.is_error
    assert ClaimQueue(tmp_path).proposals() == ()


def _ordered(order_id: str) -> tuple[object, ...]:
    return next(order.lines for order in HISTORY.orders if order.id == order_id)
