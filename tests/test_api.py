import pytest
from httpx import AsyncClient

from docket.api.app import build_extractor
from docket.api.schemas import MatchedLine, to_matched_line
from docket.comparison import Match, NotOrdered, Result, Shortage, Surplus
from docket.documents import Sku
from docket.extraction import SimulatedExtractor
from docket.llm import LlmExtractor
from docket.settings import Settings
from tests.conftest import MakeClient
from tests.doubles import UnresponsiveExtractor

ORDER = {
    "reference": "ped-1042",
    "lines": [
        {"sku": "screw-m6", "quantity": 20},
        {"sku": "washer-8", "quantity": 50},
    ],
}
DELIVERY_NOTE = {
    "reference": "alb-7731",
    "lines": [
        {"sku": "screw-m6", "quantity": 20},
        {"sku": "washer-8", "quantity": 48},
    ],
}
DOCUMENT = '{"reference": "alb-1", "lines": [{"sku": "screw-m6", "quantity": 20}]}'


NUT = Sku("nut-m6")


@pytest.mark.parametrize(
    ("result", "kind", "units"),
    [
        pytest.param(Match(NUT), "match", 0, id="match"),
        pytest.param(Shortage(NUT, 2), "shortage", 2, id="shortage"),
        pytest.param(Surplus(NUT, 5), "surplus", 5, id="surplus"),
        pytest.param(NotOrdered(NUT, 30), "not_ordered", 30, id="not ordered"),
    ],
)
def test_each_result_has_its_public_form(result: Result, kind: str, units: int) -> None:
    assert to_matched_line(result) == MatchedLine.model_validate(
        {"sku": "nut-m6", "result": kind, "units": units}
    )


async def test_compare_returns_one_result_per_sku(client: AsyncClient) -> None:
    reply = await client.post("/comparisons", json={"order": ORDER, "delivery_note": DELIVERY_NOTE})

    assert reply.status_code == 200
    assert reply.json() == [
        {"sku": "screw-m6", "result": "match", "units": 0},
        {"sku": "washer-8", "result": "shortage", "units": 2},
    ]


async def test_an_invalid_delivery_note_is_a_422_that_says_where_the_failure_is(
    client: AsyncClient,
) -> None:
    delivery_note = {**DELIVERY_NOTE, "lines": [{"sku": "screw-m6", "quantity": "twenty"}]}

    reply = await client.post("/comparisons", json={"order": ORDER, "delivery_note": delivery_note})

    assert reply.status_code == 422
    (error,) = reply.json()["detail"]
    assert error["loc"] == ["body", "delivery_note", "lines", 0, "quantity"]


async def test_extract_separates_delivery_notes_from_failed_documents(
    client: AsyncClient,
) -> None:
    documents = [DOCUMENT, "this is not JSON", DOCUMENT]

    reply = await client.post("/delivery-notes/extraction", json={"documents": documents})

    assert reply.status_code == 200
    body = reply.json()
    assert [delivery_note["reference"] for delivery_note in body["delivery_notes"]] == [
        "ALB-1",
        "ALB-1",
    ]
    assert [failed["position"] for failed in body["failed"]] == [2]


async def test_if_the_extractor_does_not_answer_the_document_fails_but_the_request_does_not(
    make_client: MakeClient,
) -> None:
    client = make_client(UnresponsiveExtractor(failures=1))

    reply = await client.post("/delivery-notes/extraction", json={"documents": [DOCUMENT]})

    assert reply.status_code == 200
    body = reply.json()
    assert body["delivery_notes"] == []
    assert "no reply" in body["failed"][0]["errors"][0]


async def test_health_reports_the_version(client: AsyncClient) -> None:
    reply = await client.get("/health")

    assert reply.status_code == 200
    assert reply.json() == {"status": "ok", "version": "0.1.0"}


async def test_more_documents_than_allowed_is_a_422(client: AsyncClient) -> None:
    reply = await client.post("/delivery-notes/extraction", json={"documents": [DOCUMENT] * 4})

    assert reply.status_code == 422
    assert "At most 3 documents" in reply.json()["detail"]


def test_by_default_the_api_uses_the_simulated_extractor(settings: Settings) -> None:
    assert isinstance(build_extractor(settings), SimulatedExtractor)


def test_with_extractor_llm_the_api_uses_the_language_model(settings: Settings) -> None:
    extractor = build_extractor(settings.model_copy(update={"extractor": "llm"}))

    assert isinstance(extractor, LlmExtractor)
    assert extractor.client.max_retries == 0
