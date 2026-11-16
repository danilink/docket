import json
from decimal import Decimal

from docket.night import PieceRun, SessionSummary, count_blocked, morning_report, summarize_session

RESULT = json.dumps(
    {
        "type": "result",
        "subtype": "success",
        "num_turns": 12,
        "duration_ms": 61_500,
        "total_cost_usd": 0.4123,
    }
)


def test_a_session_is_summarized_from_its_result_event() -> None:
    trace = ["Warning: no stdin data received", '{"type": "system", "subtype": "init"}', RESULT]

    assert summarize_session(trace) == SessionSummary("success", 12, 61.5, Decimal("0.4123"))


def test_a_session_that_died_without_a_result_says_so() -> None:
    assert summarize_session(['{"type": "assistant"}']).outcome == "no result"


def test_only_refused_calls_count_as_blocked() -> None:
    audit = [
        json.dumps({"tool": "Bash", "blocked": None}),
        json.dumps({"tool": "Bash", "blocked": "This command is not allowed."}),
        "",
    ]

    assert count_blocked(audit) == 1


def run(piece: str, *, green: bool) -> PieceRun:
    session = SessionSummary("success", 10, 60.0, Decimal("0.50"))
    return PieceRun(piece, session, ("165 passed",), green, blocked_calls=0)


def test_the_report_says_when_every_piece_is_done() -> None:
    report = morning_report("reconciliation", [run("1", green=True)], ["1"])

    assert "All 1 pieces done and committed." in report


def test_the_report_says_where_the_run_stopped() -> None:
    runs = [run("1", green=True), run("2", green=False)]

    report = morning_report("reconciliation", runs, ["1", "2", "3"])

    assert "Stopped. Done: 1. Not done: 2, 3." in report
    assert "## Piece 2: NOT committed: the gate is red" in report
    assert "Total: 20 turns, 1.00 $." in report
