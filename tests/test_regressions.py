from docket.documents import DeliveryNote, Line, Sku
from docket.metrics import CaseResult, Decision
from docket.regressions import NoiseRecord, Thresholds, gate, noise_problems, unstable_cases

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
