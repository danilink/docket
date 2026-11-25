import json

import httpx2
from anthropic import AsyncAnthropic

from docket.llm import ToolResult, Unavailable
from docket.orchestration import Outcome, Portal, agent_then_code, one_agent, two_agents
from docket.tools import ClaimDesk
from tests.test_agent import call, reply
from tests.test_claim_desk import Records

BACKORDERS = Portal(
    tools=[
        {
            "name": "backorders",
            "description": "Lo pendiente.",
            "input_schema": {"type": "object", "properties": {"delivery_note": {"type": "string"}}},
        }
    ],
    run=lambda name, arguments: _nothing_pending(),
)


async def _nothing_pending() -> ToolResult:
    return ToolResult("[]", is_error=False)


class Scripted:
    """A model that answers with the given replies, in order, and keeps every request."""

    def __init__(self, *bodies: dict[str, object]) -> None:
        self.replies = iter(bodies)
        self.requests: list[dict[str, object]] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        return httpx2.Response(200, json=next(self.replies))

    def client(self) -> AsyncAnthropic:
        return AsyncAnthropic(
            base_url="http://model",
            api_key="test",
            max_retries=0,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self.handle)),
        )

    def tools_seen(self, index: int) -> list[str]:
        tools = self.requests[index]["tools"]
        assert isinstance(tools, list)
        return [str(tool["name"]) for tool in tools]  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType] -- a JSON body


SHORT: dict[str, object] = {"kind": "shortage", "sku": "washer-8", "units": 12}
CLAIM: dict[str, object] = {"delivery_id": "ALB-1", "sku": "washer-8", "units": 12}


def said(text: str) -> dict[str, object]:
    return reply([{"type": "text", "text": text}], "end_turn")


async def test_one_agent_proposes_and_reports_in_one_loop() -> None:
    model = Scripted(call("propose_claim", CLAIM), call("report", SHORT, "t2"))
    desk = ClaimDesk(Records())

    outcome = await one_agent(model.client(), "m", "ALB-1", desk, BACKORDERS)

    assert isinstance(outcome, Outcome)
    assert [p.claim.units for p in outcome.proposals] == [12]
    assert outcome.verdict == SHORT
    assert "propose_claim" in model.tools_seen(0)


async def test_the_second_agent_only_sees_the_verdict() -> None:
    model = Scripted(
        call("incidents_of", {"delivery_id": "ALB-1"}),
        call("report", SHORT, "t2"),
        call("propose_claim", CLAIM, "t3"),
        said("Propuesta la reclamación."),
    )
    desk = ClaimDesk(Records())

    outcome = await two_agents(model.client(), "m", "ALB-1", desk, BACKORDERS)

    assert isinstance(outcome, Outcome)
    assert [p.claim.units for p in outcome.proposals] == [12]
    assert outcome.steps == 2
    assert "propose_claim" not in model.tools_seen(0)
    assert model.tools_seen(2) == ["backorders", "propose_claim"]
    messages = model.requests[2]["messages"]
    assert isinstance(messages, list)
    assert len(messages) == 1  # pyright: ignore[reportUnknownArgumentType] -- a JSON body
    assert "Nota del sistema" in json.dumps(model.requests[1])
    assert "Nota del sistema" not in json.dumps(model.requests[2])
    assert messages[0]["content"] == (  # pyright: ignore[reportUnknownMemberType] -- a JSON body
        'Veredicto: {"delivery_id": "ALB-1", "kind": "shortage", "sku": "washer-8", "units": 12}'
    )


async def test_without_a_verdict_the_second_agent_is_not_asked() -> None:
    model = Scripted(said("No lo sé."), said("Sigo sin saberlo."))
    desk = ClaimDesk(Records())

    outcome = await two_agents(model.client(), "m", "ALB-1", desk, BACKORDERS)

    assert outcome == Outcome(None, (), (), ())
    assert len(model.requests) == 2


async def test_code_proposes_what_the_verdict_calls_for() -> None:
    model = Scripted(call("report", SHORT))
    desk = ClaimDesk(Records())

    outcome = await agent_then_code(model.client(), "m", "ALB-1", desk, BACKORDERS)

    assert isinstance(outcome, Outcome)
    assert [p.claim.units for p in outcome.proposals] == [12]
    assert len(model.requests) == 1


async def test_code_proposes_nothing_for_a_verdict_without_a_claim() -> None:
    surplus: dict[str, object] = {"kind": "surplus", "sku": "washer-8", "units": 3}
    desk = ClaimDesk(Records())

    outcome = await agent_then_code(
        Scripted(call("report", surplus)).client(), "m", "ALB-1", desk, BACKORDERS
    )

    assert isinstance(outcome, Outcome)
    assert (outcome.proposals, outcome.review) == ((), None)


async def test_an_ok_for_a_delivery_that_differs_goes_to_a_person() -> None:
    outcome = await agent_then_code(
        Scripted(call("report", {"kind": "ok"})).client(),
        "m",
        "ALB-1",
        ClaimDesk(Records()),
        BACKORDERS,
    )

    assert isinstance(outcome, Outcome)
    assert outcome.review == "the verdict is ok, but the delivery differs from its order"


async def test_a_verdict_that_contradicts_the_records_goes_to_a_person() -> None:
    model = Scripted(call("report", {"kind": "shortage", "sku": "washer-8", "units": 500}))
    desk = ClaimDesk(Records())

    outcome = await agent_then_code(model.client(), "m", "ALB-1", desk, BACKORDERS)

    assert isinstance(outcome, Outcome)
    assert outcome.review == "500 units of washer-8, but the difference is 12"
    assert (outcome.proposals, outcome.refusals) == ((), ())


async def test_no_verdict_goes_to_a_person() -> None:
    model = Scripted(said("No lo sé."), said("Sigo sin saberlo."))

    outcome = await agent_then_code(model.client(), "m", "ALB-1", ClaimDesk(Records()), BACKORDERS)

    assert isinstance(outcome, Outcome)
    assert outcome.review == "the investigator gave no verdict"


async def test_a_delivery_outside_the_records_goes_to_a_person() -> None:
    model = Scripted(call("report", {"kind": "ok"}))

    outcome = await agent_then_code(model.client(), "m", "ALB-9", ClaimDesk(Records()), BACKORDERS)

    assert isinstance(outcome, Outcome)
    assert outcome.review == "ALB-9 is not in the records"


async def test_a_failed_call_is_the_outcome_of_every_strategy() -> None:
    def down(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(503, json={"type": "error", "error": {"type": "overloaded_error"}})

    client = AsyncAnthropic(
        base_url="http://model",
        api_key="test",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(down)),
    )

    for strategy in (one_agent, two_agents, agent_then_code):
        outcome = await strategy(client, "m", "ALB-1", ClaimDesk(Records()), BACKORDERS)

        assert isinstance(outcome, Unavailable)


async def test_a_failure_of_the_second_agent_is_the_outcome() -> None:
    replies = iter([httpx2.Response(200, json=call("report", SHORT))])

    def then_down(request: httpx2.Request) -> httpx2.Response:
        return next(replies, httpx2.Response(503, json={"type": "error", "error": {}}))

    client = AsyncAnthropic(
        base_url="http://model",
        api_key="test",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(then_down)),
    )

    outcome = await two_agents(client, "m", "ALB-1", ClaimDesk(Records()), BACKORDERS)

    assert isinstance(outcome, Unavailable)


async def test_the_second_agent_can_ask_the_portal_first() -> None:
    model = Scripted(
        call("report", SHORT),
        call("backorders", {"delivery_note": "ALB-1"}, "t2"),
        call("propose_claim", CLAIM, "t3"),
        said("Propuesta."),
    )
    desk = ClaimDesk(Records())

    outcome = await two_agents(model.client(), "m", "ALB-1", desk, BACKORDERS)

    assert isinstance(outcome, Outcome)
    assert outcome.steps == 2
    assert [p.claim.units for p in outcome.proposals] == [12]
