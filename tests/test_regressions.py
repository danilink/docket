from docket.documents import DeliveryNote, Line, PurchaseOrder, Sku
from docket.golden import GoldenCase
from docket.metrics import CaseResult, Decision
from docket.regressions import (
    NoiseRecord,
    SeenRecord,
    Thresholds,
    gate,
    noise_problems,
    quick_subset,
    restrict,
    seen_right,
    unstable_cases,
)

RIGHT = DeliveryNote(reference="ALB-1", lines=(Line(sku=Sku("nut-m6"), quantity=20),))
WRONG = DeliveryNote(reference="ALB-1", lines=(Line(sku=Sku("nut-m6"), quantity=2),))


def result(
    case_id: str, reading: DeliveryNote | None, decision: Decision = "to_review"
) -> CaseResult:
    return CaseResult(case_id, RIGHT, False, decision, reading, 1.0)


def test_a_case_that_changes_between_runs_is_unstable() -> None:
    first = [result("steady", RIGHT), result("flaky", RIGHT), result("never", WRONG)]
    second = [result("steady", RIGHT), result("flaky", WRONG), result("never", WRONG)]

    assert unstable_cases([first, second]) == ("flaky",)


def test_the_same_results_pass() -> None:
    run = [result("a", RIGHT), result("b", WRONG)]

    assert gate(run, run, set()).passes


def test_breaking_a_stable_case_stops_the_change() -> None:
    verdict = gate([result("a", RIGHT)], [result("a", WRONG)], set())

    assert verdict.stops == ("broken: a",)


def test_breaking_an_unstable_case_is_only_a_note() -> None:
    verdict = gate([result("a", RIGHT)], [result("a", WRONG)], {"a"})

    assert (verdict.passes, verdict.notes) == (True, ("broken, but unstable: a",))


def test_a_threshold_lets_some_stable_cases_break() -> None:
    verdict = gate([result("a", RIGHT)], [result("a", WRONG)], set(), Thresholds(max_broken=1))

    assert verdict.passes


def test_a_new_silent_error_stops_the_change_even_in_an_unstable_case() -> None:
    baseline = [result("a", WRONG, "to_review")]
    candidate = [result("a", WRONG, "accepted")]

    assert gate(baseline, candidate, {"a"}).stops == ("new silent errors: a",)


def test_a_case_the_candidate_did_not_run_stops_the_change() -> None:
    verdict = gate([result("a", RIGHT), result("b", RIGHT)], [result("a", RIGHT)], set())

    assert verdict.stops == ("cases not run: b",)


def noise(dataset: str = "0123456789ab", runs: int = 3) -> NoiseRecord:
    return NoiseRecord(dataset=dataset, runs=tuple(f"r{i}" for i in range(runs)), unstable=())


def test_noise_measured_on_the_dataset_with_enough_runs_is_fine() -> None:
    assert noise_problems(noise(), "0123456789ab") == ()


def test_noise_measured_on_another_dataset_is_refused() -> None:
    assert noise_problems(noise("ffffffffffff"), "0123456789ab") == (
        "the noise was measured on another dataset: ffffffffffff, not 0123456789ab",
    )


def test_noise_measured_with_too_few_runs_is_refused() -> None:
    assert noise_problems(noise(runs=2), "0123456789ab") == (
        "the noise was measured with 2 runs; it takes at least 3",
    )


def case(case_id: str, *tags: str) -> GoldenCase:
    order = PurchaseOrder(reference="PED-1", lines=RIGHT.lines)
    return GoldenCase(
        id=case_id, kind="text", file=f"{case_id}.txt", order=order, expected=RIGHT, tags=tags
    )


def test_the_quick_subset_covers_every_tag_with_few_cases() -> None:
    cases = [
        case("a", "basic"),
        case("b", "business-rule"),
        case("c", "business-rule", "layout"),
        case("d", "layout"),
        case("e", "basic"),
    ]

    assert [chosen.id for chosen in quick_subset(cases)] == ["c", "a"]


def test_the_quick_subset_keeps_a_case_without_tags() -> None:
    assert [chosen.id for chosen in quick_subset([case("a"), case("b", "x")])] == ["b", "a"]


def test_restricting_a_run_keeps_only_the_cases_asked_for() -> None:
    run = [result("a", RIGHT), result("b", RIGHT), result("c", WRONG)]

    assert [kept.case_id for kept in restrict(run, {"a", "c"})] == ["a", "c"]


def test_a_seen_case_is_noted_only_when_the_candidate_reads_it_right() -> None:
    seen = SeenRecord(cases=("lowercase", "two-lots"), why="looked at in lesson 10.5")
    candidate = [result("boxes", RIGHT), result("lowercase", RIGHT), result("two-lots", WRONG)]

    assert seen_right(candidate, set(seen.cases)) == ("lowercase",)
    assert seen_right([], set(seen.cases)) == ()
