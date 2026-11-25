import json
from collections.abc import Mapping

import httpx2
from anthropic import AsyncAnthropic
from anthropic.types import ToolParam

from docket.llm import AgentRun, Step, ToolResult, run_agent

TOOLS: list[ToolParam] = [
    {
        "name": "look",
        "description": "Mira algo.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "report",
        "description": "Da el veredicto.",
        "input_schema": {"type": "object", "properties": {"kind": {"type": "string"}}},
    },
]


def scripted(*bodies: dict[str, object]) -> AsyncAnthropic:
    replies = iter(bodies)
    return AsyncAnthropic(
        base_url="http://model",
        api_key="test",
        max_retries=0,
        http_client=httpx2.AsyncClient(
            transport=httpx2.MockTransport(lambda request: httpx2.Response(200, json=next(replies)))
        ),
    )


def call(name: str, arguments: dict[str, object], id_: str = "t1") -> dict[str, object]:
    return reply([{"type": "tool_use", "id": id_, "name": name, "input": arguments}], "tool_use")


def reply(content: list[dict[str, object]], stop: str) -> dict[str, object]:
    return {
        "id": "msg",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": content,
        "stop_reason": stop,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


async def looked(name: str, arguments: Mapping[str, object]) -> ToolResult:
    return ToolResult(json.dumps({"seen": name}), is_error=False)


async def test_the_agent_acts_until_it_calls_the_finishing_tool() -> None:
    client = scripted(call("look", {}), call("report", {"kind": "shortage"}, "t2"))

    result = await run_agent(
        client, "m", system="s", tools=TOOLS, task="t", run=looked, finish="report"
    )

    assert result == AgentRun(
        final={"kind": "shortage"},
        text="",
        steps=(Step("look", {}, ToolResult('{"seen": "look"}', is_error=False)),),
    )


async def test_an_agent_that_answers_in_text_has_no_verdict() -> None:
    client = scripted(reply([{"type": "text", "text": "Creo que faltan tornillos."}], "end_turn"))

    result = await run_agent(
        client, "m", system="s", tools=TOOLS, task="t", run=looked, finish="report"
    )

    assert isinstance(result, AgentRun)
    assert (result.final, result.text) == (None, "Creo que faltan tornillos.")


async def test_an_agent_out_of_steps_stops_without_a_verdict() -> None:
    client = scripted(call("look", {}), call("look", {}, "t2"))

    result = await run_agent(
        client, "m", system="s", tools=TOOLS, task="t", run=looked, finish="report", max_steps=2
    )

    assert isinstance(result, AgentRun)
    assert result.final is None
    assert len(result.steps) == 2
