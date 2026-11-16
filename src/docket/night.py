"""What an unattended run of a plan did, read from its sessions: the pure part of the driver.

`scripts/run_plan.py` launches one Claude Code session per piece of a plan and runs the quality
gate after each one. This module turns what it collected into values and into the morning report.
It does no I/O: it receives the lines of a `stream-json` trace and returns text.
"""

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True, slots=True)
class SessionSummary:
    """The result event of a session, or what is known when there is none."""

    outcome: str
    """`success`, `error_max_turns`, … or `no result` if the session died without one."""
    turns: int
    seconds: float
    cost: Decimal


@dataclass(frozen=True, slots=True)
class PieceRun:
    """One piece of the plan: its session, the gate after it and whether it was committed."""

    piece: str
    session: SessionSummary
    gate: tuple[str, ...]
    """The last line of each check, in order."""
    green: bool
    blocked_calls: int
    """Tool calls the guard hook refused during the session."""


def summarize_session(trace: Iterable[str]) -> SessionSummary:
    """The summary of a `stream-json` trace: its result event, or `no result`."""
    for line in trace:
        if not line.startswith("{"):
            continue
        event = json.loads(line)
        if event.get("type") == "result":
            return SessionSummary(
                outcome=str(event.get("subtype", "unknown")),
                turns=int(event.get("num_turns", 0)),
                seconds=float(event.get("duration_ms", 0)) / 1000,
                cost=Decimal(str(event.get("total_cost_usd", 0))),
            )
    return SessionSummary(outcome="no result", turns=0, seconds=0.0, cost=Decimal("0"))


def count_blocked(audit: Iterable[str]) -> int:
    """Entries of the guard's audit log where a call was refused."""
    return sum(1 for line in audit if line.strip() and json.loads(line).get("blocked"))


def morning_report(plan: str, runs: Sequence[PieceRun], pieces: Sequence[str]) -> str:
    """The Markdown report left for the human: what got done, what stopped and why."""
    done = [run.piece for run in runs if run.green]
    lines = [f"# Unattended run of `{plan}`", ""]
    if len(done) == len(pieces):
        lines.append(
            f"All {len(pieces)} pieces done and committed. Review the branch before merging."
        )
    else:
        pending = [piece for piece in pieces if piece not in done]
        lines.append(
            f"Stopped. Done: {', '.join(done) or 'none'}. "
            f"Not done: {', '.join(pending)}. Nothing after the first red piece was attempted."
        )
    total = sum((run.session.cost for run in runs), Decimal("0"))
    lines += ["", f"Total: {sum(run.session.turns for run in runs)} turns, {total:.2f} $.", ""]
    for run in runs:
        verdict = "committed" if run.green else "NOT committed: the gate is red"
        lines += [
            f"## Piece {run.piece}: {verdict}",
            "",
            f"- Session: {run.session.outcome}, {run.session.turns} turns, "
            f"{run.session.seconds:.0f} s, {run.session.cost:.2f} $",
            f"- Calls blocked by the guard: {run.blocked_calls}",
            *[f"- Gate: {line}" for line in run.gate],
            "",
        ]
    return "\n".join(lines)
