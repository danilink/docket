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


async def test_a_verdict_that_fails_its_check_goes_back_to_the_model() -> None:
    client = scripted(
        call("report", {"kind": "shortage", "units": "?"}),
        call("report", {"kind": "shortage", "units": 12}, "t2"),
    )

    def check(final: Mapping[str, object]) -> str | None:
        return None if isinstance(final.get("units"), int) else "units must be a number"

    result = await run_agent(
        client, "m", system="s", tools=TOOLS, task="t", run=looked, finish="report", check=check
    )

    assert isinstance(result, AgentRun)
    assert result.final == {"kind": "shortage", "units": 12}
    assert result.steps[0].result == ToolResult("units must be a number", is_error=True)


async def test_an_agent_that_answers_in_text_is_asked_once_for_its_verdict() -> None:
    sent: list[dict[str, object]] = []
    bodies = iter(
        [
            reply([{"type": "text", "text": "Todo coincide."}], "end_turn"),
            call("report", {"kind": "ok"}),
        ]
    )

    def answer(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        return httpx2.Response(200, json=next(bodies))

    client = AsyncAnthropic(
        base_url="http://model",
        api_key="test",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(answer)),
    )

    result = await run_agent(
        client, "m", system="s", tools=TOOLS, task="t", run=looked, finish="report", nudges=1
    )

    assert isinstance(result, AgentRun)
    assert result.final == {"kind": "ok"}
    messages = sent[1]["messages"]
    assert isinstance(messages, list)
    assert messages[-2:] == [
        {"role": "assistant", "content": "Todo coincide."},
        {"role": "user", "content": "Termina llamando a report con tu veredicto."},
    ]
