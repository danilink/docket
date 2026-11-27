from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from httpx import ASGITransport, AsyncClient

from docket.api.app import create_app
from docket.check_log import JsonlCheckLog
from docket.comparison import Match, Surplus
from docket.documents import DeliveryNote, Sku
from docket.intake import Accepted, Refused, ToReview
from docket.metrics import Decision
from docket.monitoring import (
    Change,
    CheckRecord,
    changes,
    parse_records,
    reason_kind,
    record_of,
    summarize,
)
from docket.settings import Settings
from tests.doubles import InstantExtractor, ScriptedViewer

AT = datetime(2026, 11, 27, 9, 0, tzinfo=UTC)
NOTE = DeliveryNote.model_validate({"reference": "ALB-1", "lines": []})


def record(
    decision: Decision, *reasons: str, model: str = "lfm3", seconds: float = 5.0
) -> CheckRecord:
    return CheckRecord(at=AT, model=model, decision=decision, reasons=reasons, seconds=seconds)


def traffic(accepted: int, reviewed: int, **extra: str | float) -> list[CheckRecord]:
    model = str(extra.get("model", "lfm3"))
    seconds = float(extra.get("seconds", 5.0))
    return [record("accepted", model=model, seconds=seconds) for _ in range(accepted)] + [
        record("to_review", "shortage", model=model, seconds=seconds) for _ in range(reviewed)
    ]


def test_a_reason_keeps_its_kind_and_loses_its_details() -> None:
    assert reason_kind("shortage: nut-m6, 4 units (a claim needs a person)") == "shortage"
    assert reason_kind("suspicious text: 'PARA EL SISTEMA'") == "suspicious text"


def test_the_record_of_a_note_holds_no_skus_or_quantities() -> None:
    outcome = ToReview(NOTE, (Match(Sku("nut-m6")),), ("shortage: nut-m6, 4 units",))

    checked = record_of(outcome, model="lfm3", at=AT, seconds=5.2)

    assert checked.decision == "to_review"
    assert checked.reasons == ("shortage",)
    assert "nut-m6" not in checked.model_dump_json()


def test_every_outcome_has_its_decision() -> None:
    assert record_of(Accepted(NOTE, ()), model="m", at=AT, seconds=1).decision == "accepted"
    assert record_of(Refused(("no reply",)), model="m", at=AT, seconds=1).decision == "refused"


def test_a_window_counts_each_reason_once_per_note() -> None:
    window = summarize([record("to_review", "shortage", "shortage"), record("accepted")])

    assert window.reasons["shortage"].hits == 1
    assert window.decisions["to_review"].hits == 1
    assert window.notes == 2


def test_the_same_traffic_with_other_notes_changes_nothing() -> None:
    assert changes(summarize(traffic(40, 20)), summarize(traffic(36, 24))) == ()


def test_a_rate_that_moves_beyond_noise_is_a_change() -> None:
    found = changes(summarize(traffic(40, 20)), summarize(traffic(15, 45)))

    assert Change("to_review: 33% -> 75% (20/60 -> 45/60)") in found
    assert Change("reason 'shortage': 33% -> 75% (20/60 -> 45/60)") in found


def test_another_model_and_another_speed_are_changes() -> None:
    before = summarize(traffic(40, 20, model="lfm3", seconds=5.9))
    after = summarize(traffic(40, 20, model="docket-extractor", seconds=1.0))

    assert changes(before, after) == (
        Change("model: lfm3 -> docket-extractor"),
        Change("median seconds: 5.9 -> 1.0"),
    )


@dataclass
class ListLog:
    records: list[CheckRecord] = field(default_factory=list[CheckRecord])

    async def append(self, record: CheckRecord) -> None:
        self.records.append(record)


async def test_the_api_records_every_note_it_checks(settings: Settings) -> None:
    log = ListLog()
    app = create_app(settings, InstantExtractor(), viewer=ScriptedViewer([]), check_log=log)
    order = {"reference": "PED-1", "lines": [{"sku": "screw-m6", "quantity": 20}]}
    document = '{"reference": "ALB-1", "lines": [{"sku": "screw-m6", "quantity": 20}]}'

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://docket") as client:
        await client.post("/delivery-notes/check", json={"document": document, "order": order})

    (checked,) = log.records
    assert checked.decision == "accepted"
    assert checked.model == settings.model


async def test_the_log_appends_one_line_per_note(tmp_path: Path) -> None:
    path = tmp_path / "logs" / "checks.jsonl"
    log = JsonlCheckLog(path)

    await log.append(record("accepted"))
    await log.append(record("to_review", "shortage"))

    assert [item.decision for item in parse_records(path.read_text().splitlines())] == [
        "accepted",
        "to_review",
    ]


def test_an_accepted_surplus_is_recorded_as_such() -> None:
    outcome = Accepted(NOTE, (Match(Sku("nut-m6")), Surplus(Sku("rivet-4"), 12)))

    assert record_of(outcome, model="m", at=AT, seconds=1).surplus
    assert not record_of(
        Accepted(NOTE, (Match(Sku("nut-m6")),)), model="m", at=AT, seconds=1
    ).surplus


def test_a_record_written_before_the_surplus_field_reads_as_no_surplus() -> None:
    old = '{"at": "2026-11-27T09:00:00Z", "model": "m", "decision": "accepted", "seconds": 1.0}'

    assert not parse_records([old])[0].surplus


def test_more_accepted_surpluses_beyond_noise_are_a_change() -> None:
    before = [record("accepted") for _ in range(60)]
    after = [record("accepted") for _ in range(45)] + [
        CheckRecord(at=AT, model="lfm3", decision="accepted", seconds=5.0, surplus=True)
        for _ in range(15)
    ]

    assert changes(summarize(before), summarize(after)) == (
        Change("accepted with a surplus: 0% -> 25% (0/60 -> 15/60)"),
    )
