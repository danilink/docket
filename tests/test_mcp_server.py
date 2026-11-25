import json
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager

from mcp import Client
from mcp.types import TextContent

from docket.llm import ToolResult
from docket.mcp_server import INSTRUCTIONS, DocketTools, Opener, build_server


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
        yield DocketTools(delivery=calls.run, history=calls.run)
        if events is not None:
            events.append("closed")

    return opened


def text(result: object) -> str:
    content = getattr(result, "content", [])
    return "\n".join(block.text for block in content if isinstance(block, TextContent))


async def test_the_server_offers_only_tools_that_read() -> None:
    async with Client(build_server(opener(Calls()))) as client:
        tools = (await client.list_tools()).tools

    assert [tool.name for tool in tools] == [
        "get_delivery",
        "get_order",
        "compare_delivery",
        "incidents_of",
        "served_units",
        "substitutions",
    ]
    assert all(tool.annotations is not None and tool.annotations.read_only_hint for tool in tools)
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
