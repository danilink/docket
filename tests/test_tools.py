import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import httpx2
from anthropic import AsyncAnthropic

from docket.documents import Sku
from docket.llm import ToolAnswer, ToolResult, answer_with_tools
from docket.matching import Matched, Unsure
from docket.tools import HistoryTools, figure_problems, parse_figure_questions
from tests.doubles import TableMatcher


@dataclass
class FixedHistory:
    units: Mapping[str, dict[str, int]]
    asked: list[tuple[str, int]] = field(default_factory=list[tuple[str, int]])

    async def served_units(self, sku: str, year: int) -> dict[str, int]:
        self.asked.append((sku, year))
        return dict(self.units.get(sku, {}))

    async def substitutions(self, year: int) -> dict[str, int]:
        return {"Suministros Atlántico": 1, "Ferretería Levante": 2}


HISTORY = FixedHistory({"washer-8": {"Tornillería Norte": 498, "Fijaciones del Sur": 360}})
MATCHER = TableMatcher(
    frozenset({"washer-8", "nut-m6"}),
    {
        "arandelas-planas-8mm": Matched(Sku("washer-8"), 0.8),
        "tuerca": Unsure(((Sku("nut-m6"), 0.7), (Sku("washer-8"), 0.69))),
    },
)
TOOLS = HistoryTools(HISTORY, MATCHER, frozenset({2026}))


async def test_the_units_come_from_the_history_with_their_total() -> None:
    result = await TOOLS.run("served_units", {"sku": "washer-8", "year": 2026})

    assert result == ToolResult(
        json.dumps(
            {
                "sku": "washer-8",
                "year": 2026,
                "units_by_supplier": {"Tornillería Norte": 498, "Fijaciones del Sur": 360},
                "total": 858,
            },
            ensure_ascii=False,
        ),
        is_error=False,
    )


async def test_a_sku_the_matcher_is_sure_of_is_resolved_and_said() -> None:
    result = await TOOLS.run("served_units", {"sku": "arandelas-planas-8mm", "year": 2026})

    assert not result.is_error
    assert json.loads(result.content)["sku"] == "washer-8"
    assert json.loads(result.content)["resolved_from"] == "arandelas-planas-8mm"


async def test_an_unsure_sku_is_an_error_with_the_candidates() -> None:
    result = await TOOLS.run("served_units", {"sku": "tuerca", "year": 2026})

    assert result == ToolResult("unknown SKU tuerca; candidates: nut-m6, washer-8", is_error=True)


async def test_a_year_outside_the_history_is_an_error() -> None:
    result = await TOOLS.run("served_units", {"sku": "washer-8", "year": 2024})

    assert result == ToolResult("the history only has the years 2026", is_error=True)


async def test_arguments_that_do_not_fit_are_an_error() -> None:
    result = await TOOLS.run("served_units", {"sku": "washer-8", "year": "este año"})

    assert result.is_error


async def test_a_tool_that_does_not_exist_is_an_error() -> None:
    result = await TOOLS.run("run_sql", {"query": "DROP TABLE orders"})

    assert result == ToolResult("there is no tool run_sql", is_error=True)


def test_a_figure_not_in_the_results_nor_the_question_is_a_problem() -> None:
    results = ['{"sku": "washer-8", "year": 2026, "total": 858}']

    assert figure_problems("Nos han servido 858 en 2026.", results, "¿Cuántas?") == ()
    assert figure_problems("Nos han servido 900.", results, "¿Cuántas?") == (
        "figure 900 is not in the tool results",
    )


def scripted(*bodies: dict[str, object]) -> tuple[AsyncAnthropic, list[dict[str, object]]]:
    sent: list[dict[str, object]] = []
    replies = iter(bodies)

    def answer(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        return httpx2.Response(200, json=next(replies))

    client = AsyncAnthropic(
        base_url="http://model",
        api_key="test",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(answer)),
    )
    return client, sent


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


async def test_the_model_asks_for_the_figure_and_answers_with_it() -> None:
    client, sent = scripted(
        reply(
            [
                {
                    "type": "tool_use",
                    "id": "t1",
                    "name": "served_units",
                    "input": {"sku": "washer-8", "year": 2026},
                }
            ],
            "tool_use",
        ),
        reply([{"type": "text", "text": "En total, 858 arandelas."}], "end_turn"),
    )

    answer = await answer_with_tools(
        client, "m", "¿Cuántas arandelas washer-8?", date(2026, 11, 24), TOOLS.run
    )

    assert isinstance(answer, ToolAnswer)
    assert answer.text == "En total, 858 arandelas."
    assert '"total": 858' in answer.results[0]
    assert sent[0]["messages"] == [
        {"role": "user", "content": "Hoy es 2026-11-24. ¿Cuántas arandelas washer-8?"}
    ]
    assert '"type": "tool_result"' in json.dumps(sent[1]["messages"])


async def test_a_model_that_never_stops_asking_gets_no_answer() -> None:
    call = reply(
        [
            {
                "type": "tool_use",
                "id": "t1",
                "name": "served_units",
                "input": {"sku": "washer-8", "year": 2026},
            }
        ],
        "tool_use",
    )
    client, _ = scripted(call, call)

    answer = await answer_with_tools(
        client, "m", "¿Cuántas?", date(2026, 11, 24), TOOLS.run, max_turns=2
    )

    assert not isinstance(answer, ToolAnswer)


def test_the_figure_questions_parse() -> None:
    root = Path(__file__).parent.parent / "history"

    questions = parse_figure_questions((root / "figure_questions.jsonl").read_text("utf-8"))

    assert len(questions) == 7 and all(question.expected > 0 for question in questions)


async def test_substitutions_are_counted_by_supplier_with_their_total() -> None:
    result = await TOOLS.run("substitutions", {"year": 2026})

    assert json.loads(result.content) == {
        "year": 2026,
        "deliveries_by_supplier": {"Suministros Atlántico": 1, "Ferretería Levante": 2},
        "total": 3,
    }
