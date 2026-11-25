"""Tools that live in another program, reached over MCP (lesson 9.3).

The tools of chapters 8 and 9 are Docket's own code. MCP is the protocol for the ones that are
not: a server says which tools it has (name, description, input schema) and runs them when
asked. Docket is the client. It translates what the server offers into the tools of the
Messages API, and sends the agent's calls back to the server.

What the server says is data, like everything the agent reads (lesson 3.5): the descriptions,
which the model reads as instructions about the tool, and the results. So the client decides,
not the server: only the tools on a closed list reach the agent, and nothing a remote tool
returns gets past the checks of lesson 9.2.
"""

import hashlib
import json
from collections.abc import Mapping
from datetime import date
from typing import Protocol

from anthropic.types import ToolParam
from mcp import MCPError
from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool
from pydantic import BaseModel, TypeAdapter, ValidationError

from docket.llm import ToolResult, ToolRunner
from docket.tools import OnTheWay


class McpClient(Protocol):
    """What Docket uses of an MCP client: `mcp.Client`, connected."""

    async def list_tools(self, *, cursor: str | None = None) -> ListToolsResult: ...

    async def call_tool(
        self, name: str, arguments: dict[str, object] | None = None
    ) -> CallToolResult: ...


def to_tool_param(tool: Tool) -> ToolParam:
    """An MCP tool as a tool of the Messages API: the same three things, by other names."""
    return {
        "name": tool.name,
        "description": tool.description or "",
        "input_schema": tool.input_schema,
    }


async def list_all(client: McpClient) -> list[Tool]:
    """Every tool the server offers, page by page."""
    tools: list[Tool] = []
    cursor: str | None = None
    while True:
        page = await client.list_tools(cursor=cursor)
        tools.extend(page.tools)
        cursor = page.next_cursor
        if cursor is None:
            return tools


def text_of_result(result: CallToolResult) -> str:
    """The text blocks of a tool result, joined."""
    return "\n".join(block.text for block in result.content if isinstance(block, TextContent))


def tool_digest(tool: ToolParam) -> str:
    """A fingerprint of a tool's definition: name, description and schema (lesson 9.3
    exercise). What a person reviewed is this, not just a name."""
    return hashlib.sha256(json.dumps(tool, sort_keys=True).encode()).hexdigest()[:16]


class RemoteTools:
    """The tools of one MCP server that the agent may use: the ones reviewed, as they were
    reviewed, and no more. `reviewed` maps each allowed name to the digest of its definition."""

    def __init__(self, client: McpClient, reviewed: Mapping[str, str]) -> None:
        self._client = client
        self._reviewed = dict(reviewed)
        self._offered: dict[str, ToolParam] = {}
        self._ignored: tuple[str, ...] = ()
        self._changed: tuple[str, ...] = ()

    @property
    def tools(self) -> list[ToolParam]:
        return list(self._offered.values())

    @property
    def ignored(self) -> tuple[str, ...]:
        """The tools the server offers that the agent does not get."""
        return self._ignored

    @property
    def changed(self) -> tuple[str, ...]:
        """Allowed tools whose definition is not the one reviewed: the agent does not get them."""
        return self._changed

    async def discover(self) -> None:
        """Asks the server for its tools and keeps the reviewed ones that did not change."""
        params = [to_tool_param(tool) for tool in await list_all(self._client)]
        allowed = [param for param in params if param["name"] in self._reviewed]
        self._offered = {
            param["name"]: param
            for param in allowed
            if tool_digest(param) == self._reviewed[param["name"]]
        }
        self._ignored = tuple(p["name"] for p in params if p["name"] not in self._reviewed)
        self._changed = tuple(p["name"] for p in allowed if p["name"] not in self._offered)

    async def run(self, name: str, arguments: Mapping[str, object]) -> ToolResult:
        """Runs an allowed tool on the server; a failure is a result marked as an error."""
        if name not in self._offered:
            return ToolResult(f"there is no tool {name}", is_error=True)
        try:
            result = await self._client.call_tool(name, dict(arguments))
        except MCPError as error:
            return ToolResult(f"the server failed: {error}", is_error=True)
        return ToolResult(text_of_result(result), is_error=result.is_error)


def either(remote: RemoteTools, local: ToolRunner) -> ToolRunner:
    """One runner for the agent: the remote tools by name, everything else locally."""

    async def run(name: str, arguments: Mapping[str, object]) -> ToolResult:
        if name in {tool["name"] for tool in remote.tools}:
            return await remote.run(name, arguments)
        return await local(name, arguments)

    return run


class Backorder(BaseModel, frozen=True, extra="ignore"):
    """A line of the portal's answer. `extra="ignore"`, unlike Docket's own models: the portal is
    another program, and a field it adds tomorrow should not stop the claims."""

    sku: str
    units: int
    ships: date


def on_the_way(remote: RemoteTools) -> OnTheWay:
    """What the suppliers' portal says is on its way, read by code for the claim checks. An error
    or an answer that does not fit is None: the claim is not made (fail closed)."""

    async def check(delivery_id: str) -> Mapping[str, int] | None:
        result = await remote.run("backorders", {"delivery_note": delivery_id})
        if result.is_error:
            return None
        try:
            lines = TypeAdapter(list[Backorder]).validate_json(result.content)
        except ValidationError:
            return None
        coming: dict[str, int] = {}
        for line in lines:
            coming[line.sku] = coming.get(line.sku, 0) + line.units
        return coming

    return check
