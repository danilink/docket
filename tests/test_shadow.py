from dataclasses import dataclass, field
from datetime import UTC, datetime

from httpx import ASGITransport, AsyncClient

from docket.api.app import create_app
from docket.check_log import ShadowRunner
from docket.comparison import Match, Surplus
from docket.documents import DeliveryNote, Sku
from docket.intake import Accepted, Refused, ToReview
from docket.metrics import Decision
from docket.monitoring import Change, CheckRecord, changes, summarize
from docket.settings import Settings
from docket.shadow import ShadowRecord, same_reading, shadow_record, shadow_report
from docket.versions import ExtractorVersion, extractor_version
from tests.doubles import FixedExtractor, ScriptedViewer

AT = datetime(2026, 11, 27, 9, 0, tzinfo=UTC)


def note(quantity: int, reference: str = "ALB-9") -> DeliveryNote:
    return DeliveryNote.model_validate(
        {"reference": reference, "lines": [{"sku": "bracket-l", "quantity": quantity}]}
    )


def test_the_version_changes_with_the_model_the_kind_or_any_part() -> None:
    tool = extractor_version("tool", "lfm3")

    assert tool.id == extractor_version("tool", "lfm3").id
    assert tool.id != extractor_version("tool", "other").id
    assert tool.id != extractor_version("finetuned", "lfm3").id
    assert tool.id != ExtractorVersion("tool", "lfm3", {**tool.parts, "prompt": "edited"}).id


def test_a_new_version_with_the_same_model_is_a_change() -> None:
    before = [CheckRecord(at=AT, model="lfm3", version="aaa", decision="accepted", seconds=5)]
    after = [CheckRecord(at=AT, model="lfm3", version="bbb", decision="accepted", seconds=5)]

    assert changes(summarize(before), summarize(after)) == (Change("version: aaa -> bbb"),)


def test_readings_are_the_same_whatever_the_order_of_their_lines() -> None:
    first = DeliveryNote.model_validate(
        {"reference": "ALB-1", "lines": [{"sku": "a", "quantity": 1}, {"sku": "b", "quantity": 2}]}
    )
    second = DeliveryNote.model_validate(
        {"reference": "ALB-1", "lines": [{"sku": "b", "quantity": 2}, {"sku": "a", "quantity": 1}]}
    )

    assert same_reading(Accepted(first, ()), ToReview(second, (), ("x",)))
    assert not same_reading(Accepted(note(2), ()), Accepted(note(8), ()))
    assert not same_reading(Accepted(note(2), ()), Accepted(note(2, "ALB-10"), ()))
    assert not same_reading(Refused(("a",)), Refused(("b",)))


def record(live: Decision, shadow: Decision, same: bool) -> ShadowRecord:
    return ShadowRecord(
        at=AT,
        live="aaa",
        shadow="bbb",
        live_decision=live,
        shadow_decision=shadow,
        same_reading=same,
        shadow_seconds=1.0,
    )


def test_the_report_finds_both_accepted_apart_and_what_the_shadow_would_accept() -> None:
    report = shadow_report(
        [
            record("accepted", "accepted", True),
            record("accepted", "accepted", False),
            record("to_review", "accepted", False),
            record("refused", "to_review", False),
        ]
    )

    assert report.notes == 4
    assert report.same_decision.hits == 2
    assert report.same_reading.hits == 1
    assert report.accepted_apart == 1
    assert report.would_accept == 1
    assert report.flips == {("refused", "to_review"): 1, ("to_review", "accepted"): 1}


def test_a_record_compares_decisions_and_readings() -> None:
    live = Accepted(note(2), (Match(Sku("bracket-l")),))
    shadow = Accepted(note(8), (Surplus(Sku("bracket-l"), 6),))

    compared = shadow_record(live, shadow, live_version="a", shadow_version="b", at=AT, seconds=1)

    assert (compared.live_decision, compared.shadow_decision) == ("accepted", "accepted")
    assert not compared.same_reading


@dataclass
class ListLog:
    records: list[ShadowRecord] = field(default_factory=list[ShadowRecord])

    async def append(self, record: ShadowRecord) -> None:
        self.records.append(record)


async def test_the_shadow_reads_after_the_reply_and_never_changes_it(settings: Settings) -> None:
    right = '{"reference": "ALB-9", "lines": [{"sku": "bracket-l", "quantity": 2}]}'
    wrong = '{"reference": "ALB-9", "lines": [{"sku": "bracket-l", "quantity": 8}]}'
    log = ListLog()
    shadow = ShadowRunner(
        FixedExtractor(wrong),
        extractor_version("finetuned", "candidate"),
        extractor_version("tool", "live"),
        log,
        lambda: 0.0,
        lambda: AT,
        timeout=1,
    )
    app = create_app(settings, FixedExtractor(right), viewer=ScriptedViewer([]), shadow=shadow)
    order = {"reference": "PED-1", "lines": [{"sku": "bracket-l", "quantity": 2}]}

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://docket") as client:
        reply = await client.post(
            "/delivery-notes/check", json={"document": "albarán alb-9", "order": order}
        )

    assert reply.json()["delivery_note"]["lines"][0]["quantity"] == 2
    (compared,) = log.records
    assert (compared.live_decision, compared.shadow_decision) == ("accepted", "accepted")
    assert not compared.same_reading
    assert compared.shadow == extractor_version("finetuned", "candidate").id


def test_without_a_shadow_model_there_is_no_shadow(settings: Settings) -> None:
    assert create_app(settings).state.shadow is None
