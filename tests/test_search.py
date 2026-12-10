import asyncio
import json
from collections.abc import Sequence
from datetime import date

import httpx2

from docket.history import Incident
from docket.llm import CallFailure, Rejected, Step, ToolResult, Unavailable
from docket.ollama import OllamaRelevance, OllamaReranker
from docket.rag import Answer
from docket.retrieval import index_incidents
from docket.search import (
    SearchAnswer,
    SearchTools,
    answer_reranked,
    ids_seen,
    parse_ranking,
    parse_relevance,
    rerank_pointwise,
    rerank_schema,
    search_answer,
    word_hits,
)
from tests.doubles import MemoryIncidents, TableEmbedder
from tests.test_agent import call, scripted


def incident(id_: str, text: str) -> Incident:
    return Incident(
        id=id_, day=date(2026, 3, 1), supplier="SUP-1", order="PED-1", delivery="ALB-1", text=text
    )


PALLET = incident("INC-2026-001", "El palé llegó con el embalaje roto.")
NUTS = incident("INC-2026-002", "Llegaron tuercas M8 en lugar de las M6 pedidas.")
SHORT = incident("INC-2026-003", "Faltaron 12 unidades de arandela plana de 8 mm.")
BY_ID = {item.id: item for item in (PALLET, NUTS, SHORT)}
TABLE = {
    PALLET.text: (1.0, 0.0),
    NUTS.text: (0.0, 1.0),
    SHORT.text: (0.1, 0.9),
    "palé dañado": (0.9, 0.1),
}


def test_the_ranking_can_only_name_candidates() -> None:
    items = rerank_schema(["INC-2026-001", "INC-2026-002"])["properties"]

    assert items == {
        "relevant": {
            "type": "array",
            "items": {"type": "string", "enum": ["INC-2026-001", "INC-2026-002"]},
        }
    }


def test_the_ranking_keeps_the_order_each_id_once_and_at_most_keep() -> None:
    content = '{"relevant": ["B", "A", "B", "X", "C"]}'

    assert parse_ranking(content, ["A", "B", "C"], keep=2) == ["B", "A"]


def test_an_unreadable_ranking_is_rejected() -> None:
    assert isinstance(parse_ranking("not json", ["A"], keep=5), Rejected)
    assert isinstance(parse_ranking('{"relevant": "A"}', ["A"], keep=5), Rejected)


async def test_the_answer_is_built_from_what_the_reranker_kept() -> None:
    seen: list[Sequence[str]] = []

    async def rerank(question: str, candidates: Sequence[Incident]) -> list[str]:
        return [NUTS.id]

    async def answer(question: str, incidents: Sequence[Incident]) -> Answer:
        seen.append([item.id for item in incidents])
        return Answer(found=True, text="Tuercas cambiadas.", citations=(NUTS.id,))

    result = await answer_reranked("¿Tuercas?", [PALLET, NUTS], rerank, answer)

    assert result == Answer(found=True, text="Tuercas cambiadas.", citations=(NUTS.id,))
    assert seen == [[NUTS.id]]


async def test_when_the_reranker_keeps_nothing_no_model_answers() -> None:
    async def rerank(question: str, candidates: Sequence[Incident]) -> list[str]:
        return []

    async def answer(question: str, incidents: Sequence[Incident]) -> Answer:
        raise AssertionError("asked to answer from nothing")

    result = await answer_reranked("¿Pintura?", [PALLET], rerank, answer)

    assert result == Answer(found=False, text="", citations=())


async def test_the_reranker_sends_the_candidates_and_their_schema() -> None:
    bodies: list[dict[str, object]] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        content = '{"relevant": ["INC-2026-002"]}'
        return httpx2.Response(200, json={"message": {"content": content}, "done_reason": "stop"})

    client = httpx2.AsyncClient(base_url="http://ollama", transport=httpx2.MockTransport(reply))
    chosen = await OllamaReranker(client, "m")("¿Tuercas?", [PALLET, NUTS])

    assert chosen == ["INC-2026-002"]
    assert bodies[0]["format"] == rerank_schema(["INC-2026-001", "INC-2026-002"])


async def test_the_reranker_does_not_call_the_model_without_candidates() -> None:
    def reply(request: httpx2.Request) -> httpx2.Response:
        raise AssertionError("called without candidates")

    client = httpx2.AsyncClient(base_url="http://ollama", transport=httpx2.MockTransport(reply))

    assert await OllamaReranker(client, "m")("¿Tuercas?", []) == []


def test_word_hits_ignore_short_words_and_plurals() -> None:
    assert word_hits(["de", "tuercas"], [PALLET, NUTS, SHORT], limit=5) == [NUTS.id]


def test_the_ids_seen_come_only_from_searches_that_worked() -> None:
    steps = (
        Step("search_words", {}, ToolResult("INC-2026-001: ...", is_error=False)),
        Step("search_words", {}, ToolResult("INC-2026-002 does not exist", is_error=True)),
    )

    assert ids_seen(steps) == frozenset({"INC-2026-001"})


async def tools() -> SearchTools:
    embedder = TableEmbedder(TABLE)
    index = MemoryIncidents()
    await index_incidents(list(BY_ID.values()), embedder, index, model="m")
    return SearchTools(embedder, index, BY_ID, model="m", limit=1)


async def test_searching_by_meaning_lists_the_nearest_incidents_as_data() -> None:
    result = await (await tools()).run("search_meaning", {"query": "palé dañado"})

    assert not result.is_error
    assert result.content.startswith("<incidencias>")
    assert PALLET.id in result.content
    assert NUTS.id not in result.content


async def test_a_search_with_wrong_arguments_or_name_is_an_error() -> None:
    searches = await tools()

    assert (await searches.run("search_words", {"word": "tuerca"})).is_error
    assert (await searches.run("delete_incident", {})).is_error


async def test_a_search_that_finds_nothing_says_so() -> None:
    result = await (await tools()).run("search_words", {"words": ["pintura"]})

    assert result == ToolResult("ninguna incidencia", is_error=False)


async def test_an_answer_with_a_figure_no_incident_backs_goes_back_to_the_model() -> None:
    searches = await tools()
    final = {"found": True, "answer": "Faltaron 14.", "citations": [SHORT.id]}

    assert searches.check(final) == "figure 14 is not in the cited incidents"
    assert searches.check({**final, "answer": "Faltaron 12."}) is None


async def test_the_agent_searches_and_answers_with_what_it_saw() -> None:
    client = scripted(
        call("search_words", {"words": ["tuerca"]}),
        call("answer", {"found": True, "answer": "Sí, una vez.", "citations": [NUTS.id]}, "t2"),
    )

    result = await search_answer(client, "m", "¿Problemas con tuercas?", await tools())

    assert isinstance(result, SearchAnswer)
    assert result.answer == Answer(found=True, text="Sí, una vez.", citations=(NUTS.id,))
    assert result.problems == ()
    assert [step.name for step in result.steps] == ["search_words"]


async def test_a_citation_the_agent_never_saw_is_a_problem() -> None:
    client = scripted(
        call("answer", {"found": True, "answer": "Sí.", "citations": [PALLET.id]}),
    )

    result = await search_answer(client, "m", "¿Palés?", await tools())

    assert isinstance(result, SearchAnswer)
    assert result.problems == (f"citation {PALLET.id} was never shown",)


async def test_an_agent_that_never_answers_is_rejected() -> None:
    client = scripted(*(call("search_words", {"words": ["palé"]}, f"t{n}") for n in range(3)))

    result = await search_answer(client, "m", "¿Palés?", await tools(), max_steps=3)

    assert result == Rejected("no answer in 3 steps")


async def test_the_pointwise_reranker_keeps_the_relevant_in_the_first_order() -> None:
    asked: list[str] = []

    async def judge(question: str, item: Incident) -> bool:
        asked.append(item.id)
        return item.id != NUTS.id

    kept = await rerank_pointwise(
        "¿Algo?", [PALLET, NUTS, SHORT], judge, keep=5, concurrency=2, timeout=1
    )

    assert kept == [PALLET.id, SHORT.id]
    assert sorted(asked) == sorted(BY_ID)


async def test_the_pointwise_reranker_keeps_at_most_keep() -> None:
    async def judge(question: str, item: Incident) -> bool:
        return True

    kept = await rerank_pointwise(
        "¿Algo?", [PALLET, NUTS, SHORT], judge, keep=1, concurrency=3, timeout=1
    )

    assert kept == [PALLET.id]


async def test_one_failed_judgement_fails_the_ranking() -> None:
    async def judge(question: str, item: Incident) -> bool | CallFailure:
        return Unavailable("busy") if item.id == NUTS.id else True

    kept = await rerank_pointwise("¿Algo?", [PALLET, NUTS], judge, keep=5, concurrency=2, timeout=1)

    assert kept == Unavailable("busy")


async def test_a_judge_that_never_answers_runs_out_of_time() -> None:
    async def judge(question: str, item: Incident) -> bool:
        await asyncio.Event().wait()
        return True

    kept = await rerank_pointwise("¿Algo?", [PALLET], judge, keep=5, concurrency=1, timeout=0.01)

    assert kept == Unavailable("no ranking in 0.01 s")


def test_a_relevance_that_is_not_a_boolean_is_rejected() -> None:
    assert parse_relevance('{"relevant": true}') is True
    assert isinstance(parse_relevance('{"relevant": "yes"}'), Rejected)


async def test_the_relevance_judge_sends_one_incident_and_its_schema() -> None:
    bodies: list[dict[str, object]] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        content = '{"relevant": false}'
        return httpx2.Response(200, json={"message": {"content": content}, "done_reason": "stop"})

    client = httpx2.AsyncClient(base_url="http://ollama", transport=httpx2.MockTransport(reply))

    assert await OllamaRelevance(client, "m")("¿Tuercas?", PALLET) is False
    assert PALLET.id in json.dumps(bodies[0])
    assert NUTS.id not in json.dumps(bodies[0])
