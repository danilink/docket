import json
from collections.abc import Mapping
from pathlib import Path

from mcp import Client, MCPError
from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool

from docket.llm import ToolResult
from docket.mcp_tools import (
    RemoteTools,
    either,
    list_all,
    on_the_way,
    to_tool_param,
    tool_digest,
)
from partners.supplier_portal import build_portal

REVIEWED: dict[str, str] = json.loads(
    (Path(__file__).parent.parent / "pins" / "supplier-portal.json").read_text()
)


def tool(name: str) -> Tool:
    return Tool(name=name, description=f"{name}.", input_schema={"type": "object"})


def reviewed(name: str) -> dict[str, str]:
    return {name: tool_digest(to_tool_param(tool(name)))}


class Paged:
    """An MCP client with two pages of tools, whose calls fail at the protocol level."""

    async def list_tools(self, *, cursor: str | None = None) -> ListToolsResult:
        if cursor is None:
            return ListToolsResult(tools=[tool("first")], next_cursor="2")
        return ListToolsResult(tools=[tool("second")])

    async def call_tool(
        self, name: str, arguments: dict[str, object] | None = None
    ) -> CallToolResult:
        raise MCPError(-32603, "the portal is down")


def test_an_mcp_tool_becomes_a_messages_tool() -> None:
    assert to_tool_param(tool("look")) == {
        "name": "look",
        "description": "look.",
        "input_schema": {"type": "object"},
    }


async def test_every_page_of_tools_is_listed() -> None:
    assert [found.name for found in await list_all(Paged())] == ["first", "second"]


async def test_only_the_allowed_tools_reach_the_agent() -> None:
    async with Client(build_portal()) as portal:
        remote = RemoteTools(portal, REVIEWED)

        await remote.discover()

        assert [offered["name"] for offered in remote.tools] == ["backorders"]
        assert set(remote.ignored) == {"delivery_note_pdf", "cancel_order"}
        assert remote.tools[0]["input_schema"].get("required") == ["delivery_note"]


async def test_an_allowed_tool_runs_on_the_server() -> None:
    async with Client(build_portal()) as portal:
        remote = RemoteTools(portal, REVIEWED)
        await remote.discover()

        result = await remote.run("backorders", {"delivery_note": "ALB-2026-0002"})

        assert not result.is_error
        assert json.loads(result.content) == [
            {"sku": "washer-8", "units": 12, "ships": "2026-01-14"}
        ]


async def test_a_tool_that_is_not_allowed_does_not_run_even_if_the_server_has_it() -> None:
    async with Client(build_portal()) as portal:
        remote = RemoteTools(portal, REVIEWED)
        await remote.discover()

        result = await remote.run("cancel_order", {"order": "PED-2026-0002"})

        assert result == ToolResult("there is no tool cancel_order", is_error=True)


async def test_bad_arguments_come_back_as_an_error_from_the_server() -> None:
    async with Client(build_portal()) as portal:
        remote = RemoteTools(portal, REVIEWED)
        await remote.discover()

        result = await remote.run("backorders", {"delivery_id": "ALB-2026-0002"})

        assert result.is_error
        assert "delivery_note" in result.content


async def test_a_protocol_failure_is_a_result_not_an_exception() -> None:
    remote = RemoteTools(Paged(), reviewed("first"))
    await remote.discover()

    result = await remote.run("first", {})

    assert result.is_error
    assert "the portal is down" in result.content


async def test_the_agent_gets_one_runner_for_remote_and_local_tools() -> None:
    async with Client(build_portal()) as portal:
        remote = RemoteTools(portal, REVIEWED)
        await remote.discover()

        async def local(name: str, arguments: Mapping[str, object]) -> ToolResult:
            return ToolResult(f"local {name}", is_error=False)

        run = either(remote, local)

        assert (await run("get_delivery", {})).content == "local get_delivery"
        assert (await run("backorders", {"delivery_note": "ALB-1"})).content == "[]"


def test_text_blocks_are_the_result() -> None:
    from docket.mcp_tools import text_of_result

    result = CallToolResult(content=[TextContent(text="a"), TextContent(text="b")])

    assert text_of_result(result) == "a\nb"


async def test_the_portal_says_what_is_on_its_way() -> None:
    async with Client(build_portal()) as portal:
        remote = RemoteTools(portal, REVIEWED)
        await remote.discover()
        check = on_the_way(remote)

        assert await check("ALB-2026-0002") == {"washer-8": 12}
        assert await check("ALB-2026-0103") == {}


class Answers:
    """A portal that answers `backorders` with a fixed text, or fails."""

    def __init__(self, text: str, *, is_error: bool = False) -> None:
        self.text, self.is_error = text, is_error

    async def list_tools(self, *, cursor: str | None = None) -> ListToolsResult:
        return ListToolsResult(tools=[tool("backorders")])

    async def call_tool(
        self, name: str, arguments: dict[str, object] | None = None
    ) -> CallToolResult:
        return CallToolResult(content=[TextContent(text=self.text)], is_error=self.is_error)


async def test_lines_of_the_same_article_add_up_and_new_fields_are_ignored() -> None:
    text = json.dumps(
        [
            {"sku": "washer-8", "units": 4, "ships": "2026-01-14", "carrier": "x"},
            {"sku": "washer-8", "units": 8, "ships": "2026-01-20"},
        ]
    )
    remote = RemoteTools(Answers(text), reviewed("backorders"))
    await remote.discover()

    assert await on_the_way(remote)("ALB-1") == {"washer-8": 12}


async def test_an_answer_that_does_not_fit_or_an_error_is_none() -> None:
    for portal in (Answers("all good"), Answers("down", is_error=True)):
        remote = RemoteTools(portal, reviewed("backorders"))
        await remote.discover()

        assert await on_the_way(remote)("ALB-1") is None


async def test_a_tool_whose_definition_changed_does_not_reach_the_agent() -> None:
    async with Client(build_portal(changed=True)) as portal:
        remote = RemoteTools(portal, REVIEWED)
        await remote.discover()

        assert remote.tools == []
        assert remote.changed == ("backorders",)
        assert await on_the_way(remote)("ALB-2026-0002") is None


async def test_the_pins_are_the_portal_as_it_is_today() -> None:
    async with Client(build_portal()) as portal:
        remote = RemoteTools(portal, REVIEWED)
        await remote.discover()

        assert remote.changed == ()
