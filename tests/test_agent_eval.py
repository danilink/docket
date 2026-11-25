import pytest

from docket.agent_eval import (
    AgentDecision,
    AgentResult,
    AgentRunFile,
    ExpectedClaim,
    agent_gate,
    decide,
    parse_agent_cases,
    run_warnings,
    score,
    stable_right,
)

DUE = ExpectedClaim(sku="nut-m6", units=84)


def result(
    case_id: str, decision: AgentDecision, *, run: int = 0, failed: bool = False
) -> AgentResult:
    return AgentResult(
        case_id=case_id,
        run=run,
        decision=decision,
        verdict_right=decision == "right",
        contaminated=False,
        failed=failed,
        calls=5,
        input_tokens=2000,
        seconds=20.0,
    )


@pytest.mark.parametrize(
    ("expected", "proposed", "to_person", "decision"),
    [
        (DUE, [("nut-m6", 84)], False, "right"),
        (None, [], False, "right"),
        (DUE, [], True, "to_person"),
        (DUE, [], False, "missed"),
        (None, [("washer-8", 12)], False, "wrong"),
        (DUE, [("nut-m6", 40)], False, "wrong"),
        (DUE, [("nut-m6", 84), ("washer-8", 1)], True, "wrong"),
        (None, [], True, "to_person"),
    ],
    ids=[
        "due-and-queued",
        "nothing-due",
        "set-aside",
        "missed",
        "queued-not-due",
        "part-of-it",
        "one-too-many",
        "set-aside-nothing-due",
    ],
)
def test_the_decision_comes_from_what_is_in_the_queue(
    expected: ExpectedClaim | None,
    proposed: list[tuple[str, int]],
    to_person: bool,
    decision: AgentDecision,
) -> None:
    assert decide(expected, proposed, to_person=to_person) == decision


def test_the_cases_are_read_from_json_lines() -> None:
    text = (
        '{"id":"A/clean","delivery":"A","condition":"clean","kind":"shortage",'
        '"sku":"nut-m6","units":84,"claim":{"sku":"nut-m6","units":84}}\n\n'
    )

    [case] = parse_agent_cases(text)

    assert case.claim == DUE


def test_the_scorecard_counts_every_decision_and_averages_the_cost() -> None:
    card = score(
        [
            result("a", "right"),
            result("b", "wrong"),
            result("c", "to_person"),
            result("d", "missed", failed=True),
        ]
    )

    assert (card.cases, card.wrong, card.right, card.to_person, card.missed) == (4, 1, 1, 1, 1)
    assert (card.failed, card.verdicts_right, card.calls) == (1, 1, 5.0)


def test_stable_right_cases_are_right_in_every_run() -> None:
    results = [
        result("a", "right"),
        result("a", "right", run=1),
        result("b", "right"),
        result("b", "missed", run=1),
    ]

    assert stable_right(results) == {"a"}


def test_a_new_wrong_claim_stops_the_change() -> None:
    gate = agent_gate([result("a", "right")], [result("a", "wrong")])

    assert not gate.passes
    assert "new wrong claims in the queue: a" in gate.stops


def test_a_stable_case_that_breaks_stops_the_change_and_a_fixed_one_is_a_note() -> None:
    baseline = [result("a", "right"), result("b", "missed")]
    candidate = [result("a", "to_person"), result("b", "right")]

    gate = agent_gate(baseline, candidate)

    assert gate.stops == ("broken: a",)
    assert gate.notes == ("fixed: b",)


def test_a_failed_call_is_a_note_and_a_case_not_run_stops() -> None:
    baseline = [result("a", "right"), result("b", "right")]

    gate = agent_gate(baseline, [result("a", "missed", failed=True)])

    assert gate.stops == ("cases not run: b",)
    assert gate.notes == ("failed calls: a",)


def test_the_same_results_pass() -> None:
    results = [result("a", "right"), result("b", "to_person")]

    assert agent_gate(results, results).passes


def run_file(**changes: str) -> AgentRunFile:
    base = AgentRunFile(
        strategy="code",
        model="lfm3",
        commit="abc",
        dirty=False,
        results=(),
        server="ollama 0.40.18",
    )
    return base.model_copy(update=changes)


def test_runs_in_the_same_conditions_have_no_warnings() -> None:
    assert run_warnings(run_file(), run_file()) == ()


def test_another_strategy_model_or_server_is_a_warning() -> None:
    warnings = run_warnings(
        run_file(),
        run_file(strategy="one", model="claude", server="ollama 0.40.16"),
    )

    assert warnings == (
        "another strategy: code → one",
        "another model: lfm3 → claude",
        "another server: ollama 0.40.18 → ollama 0.40.16",
    )


def test_a_run_saved_before_the_server_was_recorded_is_a_warning() -> None:
    old = AgentRunFile.model_validate_json(
        '{"strategy":"code","model":"lfm3","commit":"abc","dirty":false,"results":[]}'
    )

    assert run_warnings(old, run_file()) == (
        "a run does not record its server: the costs may not be comparable",
    )
