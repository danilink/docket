"""The assistant over the purchase history: one question, routed, answered (lesson 8.6).

`ask` routes a question and takes its way: the incidents retrieved and answered with citations
(lesson 8.3), or the tools that compute the figures (lesson 8.4). The router and the two ways
come in as functions, so `ask` only decides; each way keeps its own checks.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from docket.llm import CallFailure, Rejected, ToolAnswer, Unavailable
from docket.rag import Answer
from docket.routing import Route


@dataclass(frozen=True, slots=True)
class AssistantReply:
    route: Route
    answer: Answer | ToolAnswer | CallFailure


async def ask(
    question: str,
    route: Callable[[str], Awaitable[Route | CallFailure]],
    by_incidents: Callable[[str], Awaitable[Answer | CallFailure]],
    by_figures: Callable[[str], Awaitable[ToolAnswer | CallFailure]],
) -> AssistantReply | CallFailure:
    """The question routed and answered by the way the router chose."""
    chosen = await route(question)
    match chosen:
        case "incidents":
            return AssistantReply(route=chosen, answer=await by_incidents(question))
        case "figures":
            return AssistantReply(route=chosen, answer=await by_figures(question))
        case Unavailable() | Rejected():
            return chosen
