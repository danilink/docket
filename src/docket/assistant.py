"""The assistant over the purchase history: one question, routed, answered (lesson 8.6).

`ask` routes a question and takes its way: the incidents retrieved and answered with citations
(lesson 8.3), or the tools that compute the figures (lesson 8.4). The router and the two ways
come in as functions, so `ask` only decides; each way keeps its own checks.
"""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass

from docket.history import Incident
from docket.llm import CallFailure, Rejected, ToolAnswer, Unavailable
from docket.rag import Answer, answer_problems, present
from docket.routing import Route
from docket.tools import figure_problems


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


def reply_text(
    reply: AssistantReply, incidents: Mapping[str, Incident], question: str
) -> tuple[str, tuple[str, ...]]:
    """What the person who asked reads, and the incidents it comes from (lesson 8.6 exercise).
    Each way keeps its checks: an answer from the incidents goes through `present` (lesson 8.3),
    and an answer with a figure no tool returned is not shown (lesson 8.4)."""
    match reply.answer:
        case Answer() as answer:
            problems = answer_problems(answer, incidents)
            sources = answer.citations if answer.found and not problems else ()
            return present(answer, problems), sources
        case ToolAnswer(text=text, results=results):
            problems = figure_problems(text, results, question)
            if problems:
                return (
                    "No puedo responder con seguridad con lo que he encontrado "
                    f"({'; '.join(problems)}).",
                    (),
                )
            return text, ()
        case Unavailable(reason=reason) | Rejected(reason=reason):
            return f"No he podido responder: {reason}.", ()


@dataclass(frozen=True, slots=True)
class HistoryReply:
    """What the assistant says to a question: the way it took, the text and its sources."""

    route: Route | None
    text: str
    sources: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class HistoryAssistant:
    """The assistant over the history, with its router, its two ways and the incidents."""

    route: Callable[[str], Awaitable[Route | CallFailure]]
    by_incidents: Callable[[str], Awaitable[Answer | CallFailure]]
    by_figures: Callable[[str], Awaitable[ToolAnswer | CallFailure]]
    incidents: Mapping[str, Incident]

    async def __call__(self, question: str) -> HistoryReply:
        reply = await ask(question, self.route, self.by_incidents, self.by_figures)
        if not isinstance(reply, AssistantReply):
            return HistoryReply(
                route=None, text=f"No he podido responder: {reply.reason}.", sources=()
            )
        text, sources = reply_text(reply, self.incidents, question)
        return HistoryReply(route=reply.route, text=text, sources=sources)


type HistoryAnswerer = Callable[[str], Awaitable[HistoryReply]]
"""Anything that answers a question about the history: `HistoryAssistant`, or a test's double."""
