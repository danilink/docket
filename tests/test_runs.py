from datetime import UTC, datetime

from docket.documents import DeliveryNote, Line, PurchaseOrder, Sku
from docket.golden import GoldenCase
from docket.metrics import CaseResult, Decision
from docket.runs import RunConfig, RunRecord, compare, results_of, text_digest, to_records

RIGHT = DeliveryNote(reference="ALB-1", lines=(Line(sku=Sku("nut-m6"), quantity=20),))
WRONG = DeliveryNote(reference="ALB-1", lines=(Line(sku=Sku("nut-m6"), quantity=2),))
ORDER = PurchaseOrder(reference="PED-1", lines=RIGHT.lines)
CONFIG = RunConfig(
    text_model="lfm3",
    vision_model="lfm3-vl",
    prompts={"tool": text_digest("Extraes los datos de albaranes.")},
    commit="abc1234",
    dirty=False,
    dataset="0123456789ab",
    kinds=("text",),
    repairs=1,
)


def result(case_id: str, decision: Decision, reading: DeliveryNote | None) -> CaseResult:
    return CaseResult(case_id, RIGHT, False, decision, reading, 1.5)


def test_a_run_survives_a_trip_through_json() -> None:
    run = RunRecord(
        run_id="20261122-120000-x",
        started_at=datetime(2026, 11, 22, 12, tzinfo=UTC),
        config=CONFIG,
        cases=to_records([result("a", "accepted", RIGHT), result("b", "refused", None)]),
    )

    assert RunRecord.model_validate_json(run.model_dump_json()) == run


def test_results_of_joins_the_run_with_the_dataset() -> None:
    case = GoldenCase(
        id="a", kind="text", file="a.txt", order=ORDER, expected=RIGHT, tags=("basic",)
    )
    run = RunRecord(
        run_id="r",
        started_at=datetime(2026, 11, 22, tzinfo=UTC),
        config=CONFIG,
        cases=to_records([result("a", "accepted", WRONG)]),
    )

    (joined,) = results_of(run, [case])

    assert (joined.expected, joined.reading, joined.tags) == (RIGHT, WRONG, ("basic",))


def test_compare_finds_fixed_broken_and_changed_cases() -> None:
    baseline = [
        result("fixed", "refused", None),
        result("broken", "accepted", RIGHT),
        result("same", "accepted", RIGHT),
        result("gone", "accepted", RIGHT),
    ]
    candidate = [
        result("fixed", "to_review", RIGHT),
        result("broken", "accepted", WRONG),
        result("same", "accepted", RIGHT),
    ]

    comparison = compare(baseline, candidate)

    assert comparison.fixed == ("fixed",)
    assert comparison.broken == ("broken",)
    assert comparison.decisions == (("fixed", "refused", "to_review"),)
    assert comparison.missing == ("gone",)


def test_a_prompt_digest_is_short_and_changes_with_the_text() -> None:
    assert len(text_digest("a")) == 12
    assert text_digest("a") != text_digest("b")
