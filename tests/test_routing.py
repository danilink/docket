from datetime import date
from pathlib import Path

from docket.assistant import AssistantReply, ask, reply_text
from docket.history import Incident
from docket.llm import ToolAnswer, Unavailable
from docket.rag import Answer
from docket.retrieval import parse_questions
from docket.routing import (
    Route,
    RouteExample,
    Router,
    build_router,
    parse_route_examples,
    route_of,
)
from docket.tools import parse_figure_questions
from tests.doubles import TableEmbedder

PALLET = Incident(
    id="INC-2",
    day=date(2026, 3, 1),
    supplier="SUP-1",
    order="PED-1",
    delivery="ALB-1",
    text="El palé llegó con el embalaje roto.",
)
EXAMPLES = [
    RouteExample(text="¿Nos llegó algo roto?", route="incidents"),
    RouteExample(text="¿Cuántos tacos nos sirvieron?", route="figures"),
]
TABLE = {
    "¿Nos llegó algo roto?": (1.0, 0.0),
    "¿Cuántos tacos nos sirvieron?": (0.0, 1.0),
    "¿Algún palé dañado?": (0.9, 0.1),
    "¿Cuántas bridas?": (0.2, 0.8),
}


async def test_a_question_takes_the_route_of_its_nearest_example() -> None:
    router = await build_router(EXAMPLES, TableEmbedder(TABLE))

    assert isinstance(router, Router)
    assert route_of(router, (0.9, 0.1)) == "incidents"
    assert route_of(router, (0.2, 0.8)) == "figures"


async def test_a_router_needs_its_examples_embedded() -> None:
    class Down:
        async def embed(self, texts: object) -> Unavailable:
            return Unavailable("connection: refused")

    assert await build_router(EXAMPLES, Down()) == Unavailable("connection: refused")


async def test_a_question_about_incidents_goes_the_incidents_way() -> None:
    async def by_incidents(question: str) -> Answer:
        return Answer(found=True, text="Hubo un palé roto.", citations=("INC-2",))

    async def by_figures(question: str) -> ToolAnswer:
        raise AssertionError("the figures way should not be taken")

    async def route(question: str) -> Route:
        return "incidents"

    reply = await ask("¿Algún palé dañado?", route, by_incidents, by_figures)

    assert reply == AssistantReply(
        route="incidents",
        answer=Answer(found=True, text="Hubo un palé roto.", citations=("INC-2",)),
    )


async def test_a_router_that_fails_gives_no_reply() -> None:
    async def route(question: str) -> Unavailable:
        return Unavailable("connection: refused")

    async def no_incidents(question: str) -> Answer:
        raise AssertionError("no way should be taken")

    async def no_figures(question: str) -> ToolAnswer:
        raise AssertionError("no way should be taken")

    reply = await ask("¿Algo?", route, no_incidents, no_figures)

    assert reply == Unavailable("connection: refused")


def test_the_routing_examples_are_apart_from_the_evaluation_questions() -> None:
    root = Path(__file__).parent.parent / "history"
    examples = parse_route_examples((root / "routes.jsonl").read_text(encoding="utf-8"))
    asked = {
        question.text
        for question in parse_questions((root / "questions.jsonl").read_text(encoding="utf-8"))
    } | {
        question.text
        for question in parse_figure_questions(
            (root / "figure_questions.jsonl").read_text(encoding="utf-8")
        )
    }

    assert {example.route for example in examples} == {"incidents", "figures"}
    assert asked.isdisjoint({example.text for example in examples})


def test_an_answer_from_the_incidents_is_shown_with_its_sources() -> None:
    reply = AssistantReply(
        route="incidents",
        answer=Answer(found=True, text="Hubo un palé roto.", citations=("INC-2",)),
    )

    assert reply_text(reply, {"INC-2": PALLET}, "¿Algún palé?") == (
        "Hubo un palé roto. Fuentes: INC-2.",
        ("INC-2",),
    )


def test_a_figure_with_no_backing_is_not_shown() -> None:
    reply = AssistantReply(
        route="figures", answer=ToolAnswer("Nos sirvieron 900.", ('{"total": 858}',))
    )

    text, sources = reply_text(reply, {}, "¿Cuántas?")

    assert text.startswith("No puedo responder con seguridad")
    assert sources == ()


def test_a_figure_backed_by_the_tools_is_shown() -> None:
    reply = AssistantReply(
        route="figures", answer=ToolAnswer("Nos sirvieron 858.", ('{"total": 858}',))
    )

    assert reply_text(reply, {}, "¿Cuántas?") == ("Nos sirvieron 858.", ())


def test_a_failed_way_says_it_could_not_answer() -> None:
    reply = AssistantReply(route="figures", answer=Unavailable("timeout"))

    assert reply_text(reply, {}, "¿Cuántas?") == ("No he podido responder: timeout.", ())
