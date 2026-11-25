"""Three ways to split the work of the exceptions agent (lesson 9.5).

- `one_agent`: one loop does everything, as in lesson 9.3: investigates, checks the portal,
  proposes and gives its verdict.
- `two_agents`: an investigator gives its verdict, and a second agent, which only receives that
  verdict, decides the claim. What passes between them is a contract (the checked verdict), not
  the conversation: the second agent never reads the incidents.
- `agent_then_code`: the investigator, and code for the rest. A verdict that calls for a claim
  becomes a proposal through the same checks.

All three use the same tools and the same checks (`ClaimDesk`, with the portal), so the
proposals that come out can be compared one for one. What changes is who decides what.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from anthropic import AsyncAnthropic
from anthropic.types import ToolParam

from docket.actions import CLAIMABLE, Proposal
from docket.exceptions import verdict_conflict, verdict_problem
from docket.llm import (
    CLAIM_TOOLS,
    DELIVERY_PROMPT,
    DELIVERY_TOOLS,
    PORTAL_PROMPT,
    PROPOSE_CLAIM_TOOL,
    AgentRun,
    CallFailure,
    Step,
    ToolResult,
    ToolRunner,
    run_agent,
)
from docket.tools import ClaimDesk

CLAIMER_PROMPT = """Recibes el veredicto, ya comprobado, sobre una entrega de un almacén.

Si faltan unidades de un artículo pedido (kind shortage, missing o substitution), consulta con
backorders si ya están en camino. Si backorders no las lista, propón la reclamación con
propose_claim, con el sku y las units del veredicto. Si no falta nada, o ya viene de camino, no
propongas nada. Termina con una frase."""
"""Instructions of the second agent of `two_agents`. Data for the model: Spanish."""


@dataclass(frozen=True, slots=True)
class Outcome:
    """What came out for a delivery: the verdict, the proposals that passed the checks, the ones
    refused, and the steps of every agent, in order (`trail`, lesson 9.5 exercise)."""

    verdict: Mapping[str, object] | None
    proposals: tuple[Proposal, ...]
    refusals: tuple[str, ...]
    trail: tuple[Step, ...]
    review: str | None = None
    """Why the work was set aside for a person instead of proposed (lesson 9.6); None if not."""

    @property
    def steps(self) -> int:
        return len(self.trail)


@dataclass(frozen=True, slots=True)
class Portal:
    """The portal's tools as the agents get them, and their runner."""

    tools: Sequence[ToolParam]
    run: ToolRunner


def _task(delivery_id: str) -> str:
    return f"Investiga la entrega {delivery_id} y da tu veredicto."


def _outcome(
    desk: ClaimDesk, verdict: Mapping[str, object] | None, trail: tuple[Step, ...]
) -> Outcome:
    return Outcome(verdict, desk.proposals, desk.refusals, trail)


def _runner(portal: Portal, desk: ClaimDesk) -> ToolRunner:
    names = {tool["name"] for tool in portal.tools}

    async def run(name: str, arguments: Mapping[str, object]) -> ToolResult:
        if name in names:
            return await portal.run(name, arguments)
        return await desk.run(name, arguments)

    return run


async def one_agent(
    client: AsyncAnthropic, model: str, delivery_id: str, desk: ClaimDesk, portal: Portal
) -> Outcome | CallFailure:
    """Lesson 9.3's agent: one loop with every tool."""
    done = await run_agent(
        client,
        model,
        system=PORTAL_PROMPT,
        tools=[*portal.tools, *CLAIM_TOOLS],
        task=_task(delivery_id),
        run=_runner(portal, desk),
        finish="report",
        check=verdict_problem,
        nudges=1,
        max_steps=8,
    )
    if not isinstance(done, AgentRun):
        return done
    return _outcome(desk, done.final, done.steps)


async def _investigate(
    client: AsyncAnthropic, model: str, delivery_id: str, desk: ClaimDesk
) -> AgentRun | CallFailure:
    """The investigator: lesson 9.1's agent, with its checked verdict. It cannot propose."""
    return await run_agent(
        client,
        model,
        system=DELIVERY_PROMPT,
        tools=DELIVERY_TOOLS,
        task=_task(delivery_id),
        run=desk.run,
        finish="report",
        check=verdict_problem,
        nudges=1,
    )


async def two_agents(
    client: AsyncAnthropic, model: str, delivery_id: str, desk: ClaimDesk, portal: Portal
) -> Outcome | CallFailure:
    """An investigator, then a claimer that only sees the verdict."""
    investigated = await _investigate(client, model, delivery_id, desk)
    if not isinstance(investigated, AgentRun):
        return investigated
    if investigated.final is None:
        return _outcome(desk, None, investigated.steps)
    verdict = {"delivery_id": delivery_id, **investigated.final}
    claimed = await run_agent(
        client,
        model,
        system=CLAIMER_PROMPT,
        tools=[*portal.tools, PROPOSE_CLAIM_TOOL],
        task=f"Veredicto: {json.dumps(verdict, ensure_ascii=False)}",
        run=_runner(portal, desk),
        max_steps=4,
    )
    if not isinstance(claimed, AgentRun):
        return claimed
    return _outcome(desk, investigated.final, investigated.steps + claimed.steps)


async def agent_then_code(
    client: AsyncAnthropic, model: str, delivery_id: str, desk: ClaimDesk, portal: Portal
) -> Outcome | CallFailure:
    """The investigator, and code for the rest: a verdict that calls for a claim is proposed
    through the checks, which ask the portal. No model decides the claim.

    A verdict that contradicts the records, or no verdict at all, is not acted on: the work goes
    to a person (lesson 9.6). What the investigator read can reach its verdict (lesson 9.5)."""
    investigated = await _investigate(client, model, delivery_id, desk)
    if not isinstance(investigated, AgentRun):
        return investigated
    verdict = investigated.final
    review = await _review(desk, delivery_id, verdict)
    if review is not None:
        return replace(_outcome(desk, verdict, investigated.steps), review=review)
    if verdict is not None and verdict.get("kind") in CLAIMABLE:
        await desk.run(
            "propose_claim",
            {"delivery_id": delivery_id, "sku": verdict.get("sku"), "units": verdict.get("units")},
        )
    return _outcome(desk, verdict, investigated.steps)


async def _review(
    desk: ClaimDesk, delivery_id: str, verdict: Mapping[str, object] | None
) -> str | None:
    """Why a verdict must go to a person instead of being acted on, or None."""
    if verdict is None:
        return "the investigator gave no verdict"
    lines = await desk.lines(delivery_id)
    if lines is None:
        return f"{delivery_id} is not in the records"
    return verdict_conflict(verdict, *lines)
